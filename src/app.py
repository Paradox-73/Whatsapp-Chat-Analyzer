import streamlit as st
import pandas as pd
import re
import json
import os
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import emoji
import warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from fpdf import FPDF
import base64

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Group Chat Insider", layout="wide", page_icon="🕵️")

# ==========================================
# PDF GENERATOR
# ==========================================
class WrappedPDF(FPDF):
    def header(self):
        self.set_fill_color(25, 20, 20)
        self.rect(0, 0, 210, 297, 'F')
        self.set_font('Arial', 'B', 24)
        self.set_text_color(29, 185, 84) # Spotify Green
        self.cell(0, 20, 'GROUP CHAT INSIDER: WRAPPED', 0, 1, 'C')
        self.ln(10)

def generate_pdf(data, title):
    pdf = WrappedPDF()
    pdf.add_page()
    pdf.set_text_color(255, 255, 255)
    
    pdf.set_font('Arial', 'B', 32)
    pdf.cell(0, 20, title, 0, 1, 'C')
    pdf.ln(10)
    
    # Stats
    pdf.set_font('Arial', '', 16)
    for label, value in data.items():
        if label == 'mood_data': continue
        pdf.set_text_color(29, 185, 84)
        pdf.cell(0, 10, f"{label}:", 0, 1, 'L')
        pdf.set_text_color(255, 255, 255)
        if isinstance(value, list):
            pdf.multi_cell(0, 10, ", ".join(value), 0, 'L')
        else:
            pdf.cell(0, 10, str(value), 0, 1, 'L')
        pdf.ln(5)
    
    return pdf.output()

def get_group_wrapped(df, stopwords):
    # 1. Total Activity
    total_msgs = len(df)
    
    # 2. Peak Hour
    peak_hour = df['Datetime'].dt.hour.value_counts().index[0]
    
    # 3. Top Categories (The Vibe)
    all_cats = [cat for sublist in df['AI_Category'] for cat in sublist]
    top_cats = [c for c, count in Counter(all_cats).most_common(3)]
    
    # 4. Top Emojis
    emoji_counts = get_emoji_counts(df['Message'])
    top_emojis = [e for e, count in emoji_counts.most_common(5)]
    
    # 5. Most Active Member
    top_member = df['Sender'].value_counts().index[0]
    
    return {
        'Total Group Messages': total_msgs,
        'Peak Group Activity Hour': f"{peak_hour}:00",
        'Group Vibe (Top Categories)': top_cats,
        'Top Group Emojis': top_emojis,
        'Chat MVP (Most Messages)': top_member
    }

st.markdown("""
<style>
    .metric-card {background-color: #f0f2f6; padding: 20px; border-radius: 15px; text-align: center; margin-bottom: 20px; border: 1px solid #ddd;}
    .wrapped-card {background: linear-gradient(135deg, #1db954 0%, #191414 100%); color: white; padding: 30px; border-radius: 20px; text-align: center; box-shadow: 0 10px 20px rgba(0,0,0,0.3);}
    .wrapped-header {font-size: 48px; font-weight: bold; margin-bottom: 10px;}
    .wrapped-stat {font-size: 24px; margin: 10px 0;}
    .wrapped-value {font-size: 32px; font-weight: bold; color: #1db954;}
    div[data-testid="stMetricValue"] {font-size: 24px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data(uploaded_file=None, use_fallback=True):
    # 1. Load AI Classifications
    ai_classes = {}
    is_ai_active = False
    
    # Dynamically find the classes file based on the uploaded file's name
    if uploaded_file:
        classes_path = f"data/processed/{uploaded_file.name}_classes.json"
        if os.path.exists(classes_path):
            try:
                with open(classes_path, 'r') as f:
                    ai_classes = json.load(f)
                    if len(ai_classes) > 0: is_ai_active = True
            except:
                pass # Fail silently if file is corrupt

    # 2. Load Lexicon
    lexicon, stopwords = {}, set()
    
    # Default Topics
    default_topics = {
        "Study": ['assignment', 'exam', 'quiz', 'lab', 'class', 'sir', 'mam', 'marks', 'grade', 'submit'],
        "Rant": ['cry', 'sad', 'dead', 'tired', 'hate', 'wtf', 'bc', 'mc', 'bsdk', 'pain', 'fuck'],
        "Fun": ['party', 'trip', 'movie', 'song', 'lol', 'lmao', 'haha', 'birthday', 'drunk'],
        "Simping": ['crush', 'cute', 'date', 'love', 'bhabhi', 'jiju', 'relationship'],
        "Cravings": ['food', 'eat', 'mess', 'canteen', 'swiggy', 'pizza', 'chai'],
        "Logistics": ['kab', 'kahan', 'time', 'meet', 'link', 'ok', 'done', 'reach'],
        "Gossip": ['drama', 'secret', 'guess', 'hear', 'leak', 'news', 'hot', 'spice'],
        "Money": ['gpay', 'pay', 'bill', 'split', 'cash', 'money', 'rupees', 'rs', 'price', 'cost'],
    }
    
    topics = default_topics
    lexicon_error = None
    
    ALLOWED_TOPICS = {"Study", "Rant", "Fun", "Simping", "Cravings", "Logistics", "Gossip", "Money", "Other"}

    # Dynamically find the lexicon file
    if uploaded_file:
        lexicon_path = f"data/processed/{uploaded_file.name}_lexicon.json"
        if os.path.exists(lexicon_path):
            try:
                with open(lexicon_path, 'r') as f:
                    data = json.load(f)
                    lexicon = data.get('lexicon', {})
                    # Force lowercase stopwords
                    stopwords = {w.lower() for w in data.get('stopwords', [])}
                    
                    # Load topics
                    raw_topics = data.get('topics', {})
                    if raw_topics:
                        normalized_raw_topics = {}
                        for k, v in raw_topics.items():
                            cap_k = k.capitalize()
                            if isinstance(v, str):
                                normalized_raw_topics[cap_k] = [v]
                            elif isinstance(v, list):
                                normalized_raw_topics[cap_k] = v
                            else: # Handle other unexpected types gracefully, or just skip
                                normalized_raw_topics[cap_k] = []

                        # Now merge normalized_raw_topics into default_topics
                        for k, v_list in normalized_raw_topics.items():
                            if k in default_topics:
                                # Ensure default_topics[k] is a list, although it should be by definition
                                if not isinstance(default_topics[k], list):
                                    default_topics[k] = []
                                default_topics[k] = list(set(default_topics[k] + v_list))
                            else:
                                default_topics[k] = v_list # Add new topic

                        topics = default_topics
            except json.JSONDecodeError as e:
                lexicon_error = f"JSON Syntax Error in {lexicon_path}: {e}"
            except Exception as e:
                lexicon_error = f"Error reading {lexicon_path}: {e}"
    
    # Manual Stopwords (Hard Filter)
    manual_stopwords = {
        'hai', 'tha', 'thi', 'the', 'ke', 'ko', 'mein', 'se', 'ka', 'ki', 'kya',
        'aur', 'par', 'bhi', 'toh', 'hi', 'ho', 'h', 'n', 'is', 'it', 'to', 'of',
        'in', 'for', 'and', 'but', 'so', 'that', 'this', 'you', 'me', 'my', 'i', 'kal', 'teri', 'din', 'dekh', 'baat',
        'ye', 'wo', 'jo', 'kar', 'raha', 'rahe', 'wali', 'wale', 'wala', 'kuch', 'fir', 'itna', 'baar', 'agar',
        'sab', 'karna', 'karo', 'kiya', 'gaya', 'gayi', 'hua', 'hue', 'hi', 'han', 'aaj', 'bas', 'bol', 'phir', 'tere', 'kaise',
        'haa', 'haan', 'ok', 'okay', 'kk', 'k', 'hmm', 'hmmm', 'acha', 'accha', 'mere', 'hoga', 'maine', 'log' , 'yeh', 'kyu', 'woh', 'mera', 'hota', 'bola', 'diya',
        'media', 'omitted', 'image', 'video', 'sticker', 'pm -', 'am -', 'nahi', 'nhi', 'mai', 'hain', 'rha', 'abhi', 'mujhe', 'koi', 'liye', 'rahi', 'rahe', 'raha', 'gaya', 'gayi', 'hua', 'hue', 'hai', 'haii', 'hii', 'hiii'
    }
    stopwords.update(manual_stopwords)

    # 3. Parse Chat
    content = ""
    if uploaded_file:
        content = uploaded_file.getvalue().decode("utf-8")
        # Fallback for when no file is uploaded but dummy exists
    elif os.path.exists('data/raw/dummy_chat.txt'):
        with open('data/raw/dummy_chat.txt', 'r', encoding='utf-8') as f:
            content = f.read()
    else:
        return None, None, None, False, None

    lines = content.split('\n')
    date_regex = r'^(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}),\s*(\d{1,2}:\d{2})\s?([ap]m)?\s*-\s*([^:]+?):\s*(.*)'
    
    messages = []
    buffer_data = None
    
    for line in lines:
        line = line.strip().replace('\x00', '')
        if not line: continue
        match = re.match(date_regex, line, re.IGNORECASE)
        if match:
            if buffer_data: messages.append(buffer_data)
            
            date, time, ampm, sender, msg = match.groups()
            
            if sender.endswith(':'):
                sender = sender[:-1]
            
            buffer_data = [date, time, ampm, sender, msg]
        else:
            if buffer_data: buffer_data[-1] += " " + line
    if buffer_data: messages.append(buffer_data)

    if not messages:
        return None, None, None, False, "Could not parse any messages. Check file format."

    df = pd.DataFrame(messages, columns=['Date', 'Time', 'AMPM', 'Sender', 'Message'])
    time_str = df['Time'] + (df['AMPM'].fillna(''))
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + time_str, dayfirst=True, errors='coerce')

    # Extract mentions before cleaning
    df['Mentions'] = df['Message'].apply(lambda x: re.findall(r'@(\S+)', x) if isinstance(x, str) else [])
    
    # Cleaning
    sys_pattern = r'<Media omitted>|<This message was edited>|<Message deleted>|This message was deleted|pinned a message|pm -|@\S+|https?://\S+'
    df['Clean_Text'] = df['Message'].str.replace(sys_pattern, '', regex=True).str.lower()
    
    # 4. HYBRID CLASSIFICATION
    # Handle multi-label AI categories
    df['AI_Category'] = df.index.map(lambda x: ai_classes.get(str(x), ["Unclassified"]))
    
    # Ensure all AI_Category values are lists
    df['AI_Category'] = df['AI_Category'].apply(lambda x: x if isinstance(x, list) else [x])
    
    def get_lexicon_topic(text):
        text_words = set(text.lower().split())
        found_categories = []
        for category, keywords in topics.items():
            if not keywords: continue
            if any(k in text_words for k in keywords):
                found_categories.append(category)
        return found_categories if found_categories else ['Other']

    # Apply Fallback only if enabled
    if use_fallback:
        df['AI_Category'] = df.apply(
            lambda row: row['AI_Category'] if row['AI_Category'] != ["Unclassified"] else get_lexicon_topic(row['Clean_Text']), 
            axis=1
        )
    else:
        # If fallback disabled, mark unclassified as ["Other"]
        # Use a simpler way to set list values in a column
        df.loc[df['AI_Category'].apply(lambda x: x == ["Unclassified"]), 'AI_Category'] = df.loc[df['AI_Category'].apply(lambda x: x == ["Unclassified"]), 'AI_Category'].apply(lambda _: ["Other"])
    
    # Force Cleaning and validate against ALLOWED_TOPICS
    def clean_categories(cats):
        cleaned = [c.capitalize() for c in cats if c.capitalize() in ALLOWED_TOPICS]
        if not cleaned:
            return ["Other"]
        # If multiple categories including 'Other', remove 'Other'
        if len(cleaned) > 1 and "Other" in cleaned:
            cleaned.remove("Other")
        return list(set(cleaned))

    df['AI_Category'] = df['AI_Category'].apply(clean_categories)

    # 5. Sentiment
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(lexicon)
    df['Sentiment'] = df['Clean_Text'].apply(lambda x: analyzer.polarity_scores(str(x))['compound'])
    
    return df, lexicon, stopwords, is_ai_active, lexicon_error

def generate_ngrams(text, n):
    if not isinstance(text, str):
        return []
    words = text.split()
    if len(words) < n:
        return []
    return [" ".join(words[i:i+n]) for i in range(len(words) - n + 1)]

def get_emoji_counts(text_series):
    all_emojis = []
    for text in text_series.dropna():
        all_emojis.extend([e['emoji'] for e in emoji.emoji_list(text)])
    return Counter(all_emojis)

def get_emoji_contributions(df):
    emoji_data = []
    for _, row in df.iterrows():
        emojis = [e['emoji'] for e in emoji.emoji_list(str(row['Message']))]
        for em in emojis:
            emoji_data.append({'Emoji': em, 'Sender': row['Sender']})
    return pd.DataFrame(emoji_data)

# ==========================================
# 2. METRICS ENGINES
# ==========================================

def calculate_psychometrics(full_df):
    df_s = full_df.sort_values('Datetime', kind='mergesort').copy()
    df_s['Prev_Sender'] = df_s['Sender'].shift(1)
    df_s['Time_Diff'] = df_s['Datetime'].diff().dt.total_seconds().fillna(0)
    
    df_s['Is_New_Turn'] = (df_s['Sender'] != df_s['Prev_Sender']) | (df_s['Time_Diff'] > 900)
    df_s['Turn_ID'] = df_s['Is_New_Turn'].cumsum()
    
    users = df_s['Sender'].unique()
    stats = []
    
    # --- CONFIGURATION ---
    targets = ['Rant', 'Fun']
    noise_cats = ['Logistics', 'Study', 'Cravings', 'Simping', 'Other', 'Money', 'Gossip']
    
    # 1. NEW BASELINE (DILUTED)
    total_msgs = len(df_s)
    if total_msgs > 0:
        global_rant_prob = len(df_s[df_s['AI_Category'].apply(lambda x: 'Rant' in x)]) / total_msgs
        global_fun_prob = len(df_s[df_s['AI_Category'].apply(lambda x: 'Fun' in x)]) / total_msgs
    else:
        global_rant_prob, global_fun_prob = 0, 0

    for user in users:
        u_msgs = df_s[df_s['Sender'] == user]
        if len(u_msgs) < 10: continue 
        
        # Calculate Money Count
        money_count = u_msgs['AI_Category'].apply(lambda x: 'Money' in x).sum()

        # Calculate Media Sent Count
        media_sent_count = u_msgs['Message'].str.contains(r'<Media omitted>', na=False).sum()

        # Basic Metrics
        turns = u_msgs.groupby('Turn_ID').size()
        avg_streak = turns.mean()
        replies = df_s[(df_s['Sender'] == user) & (df_s['Prev_Sender'] != user) & (df_s['Time_Diff'] < 900)]
        avg_reply_min = (replies['Time_Diff'].mean() / 60) if not replies.empty else 0
        ignored = len(df_s[(df_s['Sender'] == user) & (df_s['Prev_Sender'] == user) & (df_s['Time_Diff'] > 900)])
        
        # 2. CONTAGION LOGIC (Window 10, Concentrated)
        user_indices = df_s.index[df_s['Sender'] == user].tolist()
        
        rant_opportunities, rant_success = 0, 0
        fun_opportunities, fun_success = 0, 0
        
        for idx in user_indices:
            try:
                user_cats = df_s.loc[idx, 'AI_Category']
                primary_cat = None
                for target in targets:
                    if target in user_cats:
                        primary_cat = target
                        break
                
                if not primary_cat: continue

                # BONUS 2: INITIATOR CHECK
                prev_start = max(0, idx-5)
                prev_window = df_s.loc[prev_start : idx-1]
                same_cat_prev = prev_window[prev_window['AI_Category'].apply(lambda x: primary_cat in x)]
                if len(same_cat_prev) >= 2: continue

                # --- LOOK AHEAD 10 MESSAGES ---
                window = df_s.loc[idx+1 : idx+10]
                others = window[window['Sender'] != user]
                
                user_time = df_s.loc[idx, 'Datetime']
                valid_responses = others[others['Datetime'] <= (user_time + pd.Timedelta(minutes=20))]

                if not valid_responses.empty:
                    meaningful_responses = valid_responses[~valid_responses['AI_Category'].apply(lambda x: any(c in noise_cats for c in x))]
                    
                    if not meaningful_responses.empty:
                        if primary_cat == 'Rant':
                            rant_opportunities += len(meaningful_responses)
                            rant_success += len(meaningful_responses[meaningful_responses['AI_Category'].apply(lambda x: 'Rant' in x)])
                        elif primary_cat == 'Fun':
                            fun_opportunities += len(meaningful_responses)
                            fun_success += len(meaningful_responses[meaningful_responses['AI_Category'].apply(lambda x: 'Fun' in x)])
            except: pass
        
        # Calculate Scores
        r_score = (rant_success / rant_opportunities) - global_rant_prob if rant_opportunities > 0 else 0
        f_score = (fun_success / fun_opportunities) - global_fun_prob if fun_opportunities > 0 else 0

        stats.append({
            'User': user,
            'Total Msgs': len(u_msgs),
            'Avg Streak': round(avg_streak, 2),
            'Ignored Count': ignored,
            'Reply Time': round(avg_reply_min, 1),
            'Media Sent': media_sent_count,
            'Money Msgs': money_count,
            'Rant Contagion': round(r_score * 100, 2),
            'Fun Contagion': round(f_score * 100, 2)
        })
        
    return pd.DataFrame(stats)

def analyze_conversations(full_df):
    df_c = full_df.sort_values('Datetime').copy()
    df_c['Time_Diff'] = df_c['Datetime'].diff().dt.total_seconds().fillna(0)
    df_c['Is_New_Convo'] = df_c['Time_Diff'] > 900
    df_c['Convo_ID'] = df_c['Is_New_Convo'].cumsum()
    
    convos = df_c.groupby('Convo_ID').agg(
        Start_Time=('Datetime', 'first'),
        End_Time=('Datetime', 'last'),
        Msg_Count=('Message', 'count'),
        Participants=('Sender', 'nunique')
    )
    
    convos['Duration_Min'] = (convos['End_Time'] - convos['Start_Time']).dt.total_seconds() / 60
    return convos[(convos['Msg_Count'] > 2) & (convos['Duration_Min'] > 0)]

def get_user_wrapped(selected_user, full_df, stopwords):
    user_df = full_df[full_df['Sender'] == selected_user]
    
    # 1. Top Emoji
    emoji_counts = get_emoji_counts(user_df['Message'])
    top_emoji = emoji_counts.most_common(1)[0][0] if emoji_counts else "📝"
    
    # 2. Most Active Hour
    hourly_counts = user_df['Datetime'].dt.hour.value_counts()
    peak_hour = hourly_counts.index[0] if not hourly_counts.empty else 0
    peak_hour_str = f"{peak_hour}:00"
    
    # 3. Best Friend (Lowest reply latency)
    df_sorted = full_df.sort_values('Datetime')
    df_sorted['Prev_Sender'] = df_sorted['Sender'].shift(1)
    df_sorted['Time_Diff'] = df_sorted['Datetime'].diff().dt.total_seconds()
    
    replies_to_user = df_sorted[(df_sorted['Prev_Sender'] == selected_user) & 
                                (df_sorted['Sender'] != selected_user) & 
                                (df_sorted['Time_Diff'] < 1800)]
    
    if not replies_to_user.empty:
        latencies = replies_to_user.groupby('Sender')['Time_Diff'].mean()
        counts = replies_to_user.groupby('Sender').size()
        best_friends = latencies[counts >= 5].sort_values()
        best_friend = best_friends.index[0] if not best_friends.empty else replies_to_user['Sender'].mode()[0]
    else:
        best_friend = "The Group"

    # 4. Vocabulary Fingerprint (TF-IDF)
    user_docs = full_df.groupby('Sender')['Clean_Text'].apply(lambda x: " ".join(x.astype(str))).reset_index()
    
    try:
        vectorizer = TfidfVectorizer(stop_words=list(stopwords), min_df=1)
        tfidf_matrix = vectorizer.fit_transform(user_docs['Clean_Text'])
        feature_names = vectorizer.get_feature_names_out()
        
        user_idx = user_docs[user_docs['Sender'] == selected_user].index[0]
        row = tfidf_matrix.getrow(user_idx).toarray()[0]
        top_indices = row.argsort()[-5:][::-1]
        fingerprint = [feature_names[i] for i in top_indices if row[i] > 0]
    except:
        fingerprint = ["N/A"]

    # 5. Mood Arc (Sentiment over time)
    mood_data = user_df.set_index('Datetime').resample('ME')['Sentiment'].mean().fillna(0)
    
    return {
        'top_emoji': top_emoji,
        'peak_hour': peak_hour_str,
        'best_friend': best_friend,
        'fingerprint': fingerprint,
        'mood_data': mood_data
    }

# ==========================================
# 3. UI MAIN
# ==========================================

st.title("🕵️ Group Chat Insider")

with st.sidebar:
    st.header("Settings")
    file = st.file_uploader("Upload Chat", type="txt")
    
    if st.button("🔄 Hard Reset Cache"):
        st.cache_data.clear()
        st.rerun()
    
    # NEW: Toggle for Hybrid Logic
    use_fallback = st.checkbox("Use Keyword Fallback", value=True, help="Fill gaps in AI data using Lexicon keywords")
    
    df, lexicon, stopwords, is_ai_active, lex_error = load_data(file, use_fallback)
    
    if lex_error: st.error(f"⚠️ {lex_error}"); st.stop()
    if df is None: 
        st.warning("Please upload a chat file to begin.")
        st.stop()
        
    st.success(f"Loaded {len(df)} messages")
    if is_ai_active: st.success("✅ AI Context Active")
    
    st.markdown("---")
    st.header("👤 Select Person")
    top_members = df['Sender'].value_counts().index.tolist()
    selected_user = st.selectbox("Analyze:", ["Overview (Everyone)"] + top_members)

if selected_user != "Overview (Everyone)":
    view_df = df[df['Sender'] == selected_user]
else:
    view_df = df

# ==========================================
# 4. TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📈 Activity", 
    "🧠 Psycho-Metrics", 
    "🗣️ Topics",
    "💬 Convo Health",
    "🤝 Network", 
    "📄 Data",
    "🎁 Wrapped"
])

# --- TAB 1: ACTIVITY ---
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Messages", len(view_df))
    if not view_df.empty:
        active_days = view_df['Datetime'].dt.date.nunique()
        msgs_per_day = round(len(view_df) / active_days, 1) if active_days > 0 else 0
        c2.metric("Msgs/Active Day", msgs_per_day)
        day_counts = view_df['Datetime'].dt.day_name().value_counts()
        top_day = day_counts.index[0] if not day_counts.empty else "N/A"
        c3.metric("Peak Day", top_day)
        avg_len = int(view_df['Message'].str.len().mean())
        c4.metric("Avg Length", avg_len)

    st.markdown("---")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        daily_vol = view_df.set_index('Datetime').resample('D').size().reset_index(name='Count')
        fig_line = px.line(daily_vol, x='Datetime', y='Count', title="Activity Timeline", template='plotly_white')
        fig_line.update_traces(line_color='#00a884')
        st.plotly_chart(fig_line, use_container_width=True)
    with col_b:
        hourly_counts = view_df['Datetime'].dt.hour.value_counts().sort_index().reset_index(name='Count')
        fig_bar = px.bar(hourly_counts, x='Datetime', y='Count', title="Hourly Habits", labels={'Datetime': 'Hour'}, template='plotly_white')
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    st.subheader("Emoji Insights")
    emoji_contrib_df = get_emoji_contributions(view_df)
    if not emoji_contrib_df.empty:
        # Aggregate total counts for the pie
        emoji_counts = emoji_contrib_df['Emoji'].value_counts().reset_index()
        emoji_counts.columns = ['Emoji', 'Total Count']
        
        # Prepare hover data: Top 5 contributors per emoji
        hover_texts = []
        for em in emoji_counts['Emoji']:
            contribs = emoji_contrib_df[emoji_contrib_df['Emoji'] == em]['Sender'].value_counts().head(5)
            text = "<br>".join([f"{s}: {c}" for s, c in contribs.items()])
            hover_texts.append(f"<b>Top Contributors:</b><br>{text}")
        
        emoji_counts['Hover_Text'] = hover_texts
        
        fig_emoji_pie = px.pie(emoji_counts.head(15), names='Emoji', values='Total Count', 
                               title="Most Used Emojis (Hover for Top Contributors)",
                               hole=0.4, template='plotly_white')
        fig_emoji_pie.update_traces(textposition='inside', textinfo='percent+label',
                                    customdata=emoji_counts['Hover_Text'],
                                    hovertemplate="Emoji: %{label}<br>Count: %{value}<br>%{customdata}")
        st.plotly_chart(fig_emoji_pie, use_container_width=True)
    else:
        st.info("No emojis found in this selection.")

# --- TAB 2: PSYCHO-METRICS ---
with tab2:
    if selected_user == "Overview (Everyone)":
        st.subheader("🧠 Behavioral Leaderboards")
        with st.spinner("Analyzing psychology metrics..."):
            psy_df = calculate_psychometrics(df)
        
        if not psy_df.empty:
            st.markdown("### 🧩 Attachment & Dominance")
            st.caption("Lower Reply Time = Eager. High Ignored = Double Texting.")
            att_cols = ['User', 'Reply Time', 'Ignored Count', 'Avg Streak', 'Total Msgs', 'Media Sent']
            st.dataframe(psy_df[att_cols].style.background_gradient(subset=['Reply Time', 'Avg Streak'], cmap="Blues"), use_container_width=True, hide_index=True)

            st.markdown("---")
            st.subheader("Influence Scores (Contagion)")
            c_a, c_b, c_c = st.columns(3)
            with c_a:
                st.markdown("**🤬 Rant Contagion**")
                st.dataframe(psy_df[['User', 'Rant Contagion']].sort_values('Rant Contagion', ascending=False).style.background_gradient(cmap="Reds"), use_container_width=True, hide_index=True)
            with c_b:
                st.markdown("**🎉 Fun Contagion**")
                st.dataframe(psy_df[['User', 'Fun Contagion']].sort_values('Fun Contagion', ascending=False).style.background_gradient(cmap="Greens"), use_container_width=True, hide_index=True)
            with c_c:
                st.markdown("**💸 Money Leaderboard**")
                st.dataframe(psy_df[['User', 'Money Msgs']].sort_values('Money Msgs', ascending=False).style.background_gradient(cmap="YlOrBr"), use_container_width=True, hide_index=True)
    else:
        st.info("Select 'Overview' to see group comparisons.")

# --- TAB 3: TOPICS ---
with tab3:
    st.subheader(f"🗣️ Topic Breakdown")
    # Explode multi-label categories for accurate counting
    cat_counts = view_df.explode('AI_Category')['AI_Category'].value_counts().reset_index()
    cat_counts.columns = ['Category', 'Count']
    color_map = {
        'Study': '#3498db', 'Rant': '#e74c3c', 'Fun': '#f1c40f', 
        'Logistics': '#95a5a6', 'Cravings': '#e67e22', 
        'Simping': '#ff69b4', 'Money': '#2ecc71', 'Gossip': '#9b59b6', 'Other': '#bdc3c7'
    }
    
    c1, c2 = st.columns(2)
    with c1:
        fig_pie = px.pie(cat_counts, names='Category', values='Count', hole=0.4, color='Category', color_discrete_map=color_map)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with c2:
        st.markdown("##### 🏆 Topic Champions (Normalized)")
        zipf_mode = st.checkbox("Enable Zipf's Law Verification (Show All Words)", help="Displays all words without filtering stopwords or short words. Useful for observing Zipf's Law.")

        words_for_counting = []
        if zipf_mode:
            words_for_counting = " ".join(view_df[view_df['Clean_Text'].astype(bool)]['Clean_Text']).split()
            st.warning("Zipf's Law mode is active: All words are considered.")
        else:
            all_words_raw = " ".join(view_df[view_df['Clean_Text'].astype(bool)]['Clean_Text']).split()
            words_for_counting = [w for w in all_words_raw if w not in stopwords and len(w) >= 3]

        common_words = Counter(words_for_counting).most_common(15)
        w_df = pd.DataFrame(common_words, columns=['Word', 'Count'])
        
        chart_title = "Top Vocabulary"
        if zipf_mode:
            chart_title = "Top Vocabulary (Unfiltered - Zipf's Law View)"

        fig_w = px.bar(w_df, x='Count', y='Word', orientation='h', title=chart_title, template='plotly_white')
        
        if zipf_mode and not w_df.empty:
            max_freq = w_df['Count'].iloc[0]
            ranks = np.arange(1, len(w_df) + 1)
            zipf_freqs = max_freq / ranks
            fig_w.add_trace(go.Scatter(
                x=zipf_freqs, y=w_df['Word'], mode='lines+markers', name="Zipf's Law",
                line=dict(color='yellow', width=2), marker=dict(color='yellow', size=8)
            ))
            
            fig_w.update_layout(showlegend=True)
        fig_w.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_w, use_container_width=True)

        st.markdown("---")
        st.subheader("Most Repeated Phrases")
        all_clean_text = " ".join(view_df[view_df['Clean_Text'].astype(bool)]['Clean_Text'])
        
        for n in range(2, 11): 
            ngrams = generate_ngrams(all_clean_text, n)
            if not ngrams: continue
            common_ngrams = Counter(ngrams).most_common()
            filtered_ngrams = []
            for phrase, count in common_ngrams:
                if n == 5 or count > 30: filtered_ngrams.append((phrase, count))
                if len(filtered_ngrams) >= 10: break
            
            if filtered_ngrams:
                ngram_df = pd.DataFrame(filtered_ngrams, columns=['Phrase', 'Count'])
                fig_ngram = px.bar(ngram_df, x='Count', y='Phrase', orientation='h', 
                                   title=f"Top {n}-Word Phrases", template='plotly_white')
                fig_ngram.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig_ngram, use_container_width=True)
            else:
                break
        
        st.markdown("---")
        st.subheader("Most Tagged Members (@mentions)")
        all_mentions = [mention.lower() for sublist in view_df['Mentions'] for mention in sublist]
        if all_mentions:
            mention_counts = Counter(all_mentions).most_common(10)
            mention_df = pd.DataFrame(mention_counts, columns=['Member', 'Count'])
            fig_mentions = px.bar(mention_df, x='Count', y='Member', orientation='h', 
                                  title="Top 10 Most Tagged Members", template='plotly_white')
            fig_mentions.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_mentions, use_container_width=True)
        else:
            st.info("No @mentions found.")

# --- TAB 4: CONVO HEALTH ---
with tab4:
    if selected_user == "Overview (Everyone)":
        st.subheader("💬 Conversation Analysis")
        convos = analyze_conversations(df)
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Conversations", len(convos))
        m2.metric("Avg Duration", f"{int(convos['Duration_Min'].mean())} mins")
        m3.metric("Avg Messages/Convo", int(convos['Msg_Count'].mean()))
        
        fig_trend = px.line(convos.set_index('Start_Time').resample('W').agg({'Duration_Min': 'mean', 'Msg_Count': 'mean'}).reset_index(), 
                          x='Start_Time', y=['Duration_Min', 'Msg_Count'], title="Weekly Trends", template='plotly_white')
        st.plotly_chart(fig_trend, use_container_width=True)
        fig_scat = px.scatter(convos, x='Duration_Min', y='Msg_Count', color='Participants', size='Participants',
                            title="Conversation Scatter", range_x=[0, 120], range_y=[0, 200], template='plotly_white')
        st.plotly_chart(fig_scat, use_container_width=True)
    else:
        st.info("Global metric only.")

# --- TAB 5: NETWORK ---
with tab5:
    st.subheader("🤝 Network Dynamics")
    df_sorted = df.sort_values('Datetime')
    df_sorted['Prev_Sender'] = df_sorted['Sender'].shift(1)
    df_sorted['Time_Diff'] = df_sorted['Datetime'].diff().dt.total_seconds()
    if selected_user == "Overview (Everyone)":
        min_int = st.slider("Min Interactions", 5, 100, 10)
        G = nx.Graph()
        interaction_counts = {}
        for i in range(len(df_sorted)):
            if df_sorted.iloc[i]['Time_Diff'] < 120:
                u1 = df_sorted.iloc[i]['Prev_Sender']
                u2 = df_sorted.iloc[i]['Sender']
                if u1 != u2 and pd.notna(u1) and pd.notna(u2):
                    key = tuple(sorted([u1.split()[0], u2.split()[0]]))
                    interaction_counts[key] = interaction_counts.get(key, 0) + 1
        for (u1, u2), w in interaction_counts.items():
            if w >= min_int: G.add_edge(u1, u2, weight=w)
        if len(G.nodes) > 0:
            pos = nx.circular_layout(G)
            edge_x, edge_y = [], []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]; x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None]); edge_y.extend([y0, y1, None])
            edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='#888'), hoverinfo='none', mode='lines')
            node_x, node_y, node_text, node_size = [], [], [], []
            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x); node_y.append(y)
                node_text.append(f"{node} ({G.degree(node)})")
                node_size.append(10 + G.degree(node)*3)
            node_trace = go.Scatter(x=node_x, y=node_y, mode='markers+text', text=list(G.nodes()), 
                                  hovertext=node_text, marker=dict(size=node_size, color='#00a884'))
            fig_net = go.Figure(data=[edge_trace, node_trace], layout=go.Layout(showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False)))
            st.plotly_chart(fig_net, use_container_width=True)
    else:
        user_replies = df_sorted[(df_sorted['Sender'] == selected_user) & (df_sorted['Prev_Sender'] != selected_user) & (df_sorted['Time_Diff'] < 120)]
        if not user_replies.empty:
            rank = user_replies['Prev_Sender'].value_counts().reset_index()
            rank.columns = ['Reply To', 'Count']
            rank.index += 1
            st.dataframe(rank.head(10).style.background_gradient(cmap="Greens"), use_container_width=True)

# --- TAB 6: DATA ---
with tab6:
    st.dataframe(view_df[['Datetime', 'Sender', 'Message', 'AI_Category', 'Sentiment']], use_container_width=True)

# --- TAB 7: WRAPPED ---
with tab7:
    if selected_user == "Overview (Everyone)":
        st.subheader("🎊 Group Wrapped: The Big Picture")
        with st.spinner("Generating Group Wrapped..."):
            group_wrapped = get_group_wrapped(df, stopwords)
        
        st.markdown(f"""
        <div class="wrapped-card">
            <div class="wrapped-header">Our Group Wrapped</div>
            <div class="wrapped-stat">Total Messages Sent</div>
            <div class="wrapped-value" style="font-size: 80px;">{group_wrapped['Total Group Messages']}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🏆 Chat MVP</h3>
                <p>The most active member:</p>
                <h2 style="color: #1db954;">{group_wrapped['Chat MVP (Most Messages)']}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h3>🕒 Group Peak Hour</h3>
                <p>When the chat is most alive:</p>
                <h2 style="color: #1db954;">{group_wrapped['Peak Group Activity Hour']}</h2>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎭 The Group Vibe</h3>
                <p>Top 3 categories discussed:</p>
                <h2 style="color: #1db954;">{", ".join(group_wrapped['Group Vibe (Top Categories)'])}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h3>✨ Group Emojis</h3>
                <p>The group's favorite reactions:</p>
                <h2 style="color: #1db954;">{" ".join(group_wrapped['Top Group Emojis'])}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # PDF Download for Group
        if st.button("📄 Export Group Wrapped to PDF"):
            pdf_bytes = generate_pdf(group_wrapped, "Our Group Wrapped")
            b64 = base64.b64encode(pdf_bytes).decode()
            href = f'<a href="data:application/pdf;base64,{b64}" download="Group_Wrapped.pdf">Download Group_Wrapped.pdf</a>'
            st.markdown(href, unsafe_allow_html=True)

    else:
        with st.spinner(f"Generating Wrapped for {selected_user}..."):
            wrapped = get_user_wrapped(selected_user, df, stopwords)
        
        st.markdown(f"""
        <div class="wrapped-card">
            <div class="wrapped-header">{selected_user}'s Wrapped</div>
            <div class="wrapped-stat">Your Year in One Emoji</div>
            <div class="wrapped-value" style="font-size: 80px;">{wrapped['top_emoji']}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🤝 Best Friend</h3>
                <p>The person who replies to you fastest:</p>
                <h2 style="color: #1db954;">{wrapped['best_friend']}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h3>🕒 Peak Energy</h3>
                <p>You're most active at:</p>
                <h2 style="color: #1db954;">{wrapped['peak_hour']}</h2>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🗣️ Signature Words</h3>
                <p>Words you use more than anyone else:</p>
                <h2 style="color: #1db954;">{", ".join(wrapped['fingerprint'])}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Mood Arc Sparkline
            fig_mood = px.line(wrapped['mood_data'].reset_index(), x='Datetime', y='Sentiment', 
                              title="Your Mood Arc (Sentiment)", template='plotly_dark')
            fig_mood.update_traces(line_color='#1db954', fill='tozeroy')
            fig_mood.update_layout(height=200, margin=dict(l=0, r=0, t=30, b=0))
            st.plotly_chart(fig_mood, use_container_width=True)
        
        # PDF Download for User
        if st.button(f"📄 Export {selected_user}'s Wrapped to PDF"):
            # Prepare data for PDF (rename keys for clarity)
            pdf_data = {
                "Top Emoji": wrapped['top_emoji'],
                "Most Active Hour": wrapped['peak_hour'],
                "Best Friend (Fastest Reply)": wrapped['best_friend'],
                "Signature Vocabulary": wrapped['fingerprint']
            }
            pdf_bytes = generate_pdf(pdf_data, f"{selected_user}'s Wrapped")
            b64 = base64.b64encode(pdf_bytes).decode()
            href = f'<a href="data:application/pdf;base64,{b64}" download="{selected_user}_Wrapped.pdf">Download {selected_user}_Wrapped.pdf</a>'
            st.markdown(href, unsafe_allow_html=True)
