import ollama
import pandas as pd
import json
import time
import os
import re
from dotenv import load_dotenv
import sys
import argparse
import numpy as np
from sentence_transformers import SentenceTransformer

# Load environment variables from .env file
load_dotenv()

# ==========================================
# CONFIGURATION
# ==========================================
# Default model updated for 4GB VRAM (RTX 3050)
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

# BATCH SETTINGS
BATCH_SIZE_LIMIT = 100
CHAR_LIMIT_PER_BATCH = 25000

# ==========================================
# HYBRID PIPELINE COMPONENTS
# ==========================================

def quick_classify(msg):
    """Stage 1: Rule-based fast pass (Regex)"""
    m = str(msg).lower().strip()
    
    # Money: regex catches ₹, rs, gpay, numbers + paisa/rupee
    if re.search(r'(₹|rs\.?\s*\d|gpay|paytm|bill|split|paisa|pese|rupees|rupee|udhaar|cash|splitkaro)', m):
        return ['Money']
    
    # Logistics: time/location patterns
    if re.search(r'\b(kab|kahan|kidhar|when|where|reach|aa raha|aaja|link|location|address|map|wait|rasta|ponch|location)\b', m):
        return ['Logistics']
    
    # Fun: laughter patterns, party words
    if re.search(r'(lmao|lol|haha|lol+|🤣|😂|party|bhai funny|mast|joke|comedy|dance|daroo|beer)', m):
        return ['Fun']
    
    # Pure ack: ok, kk, hmm, done
    if m in {'ok', 'okay', 'kk', 'k', 'hmm', 'done', 'cool', 'haan', 'haa', 'theek', 'thik', 'nice', 'wow'}:
        return ['Logistics']  # treat as ack/logistics
    
    # Study
    if re.search(r'\b(assignment|exam|quiz|lab|class|sir|mam|marks|grade|submit|test|lecture|attendance|holiday|viva|practical)\b', m):
        return ['Study']

    return None

# Pre-load embedding model for Stage 2
print("Loading Embedding Model (paraphrase-multilingual-MiniLM-L12-v2)...")
embed_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

prototypes = {
    'Logistics': [
        "kal kitne baje milna hai",
        "kahan aaja raha hai bhai",
        "location share kar de",
        "wait kar raha hu yaha",
        "link bhej de meeting ka",
        "kab nikal raha tu ghar se",
        "reach ho gaya kya",
        "5 min mein aa raha",
        "ok done milte hain",
        "bata kab free hai",
    ],
    'Study': [
        "yaar assignment kab submit hai",
        "exam mein dikkat hui kal",
        "sir ne kya bola class mein",
        "lab report kisne banayi yaar",
        "ye code chal nahi raha bc",
        "attendance kitni hai meri",
        "viva mein kya pucha sir ne",
        "kal ka lecture miss ho gaya",
    ],
    'Rant': [
        "yaar bohot tired hu aaj",
        "fuck this i hate this shit",
        "bc mood off ho gaya",
        "kuch samajh nahi aa raha life mein",
        "ro ke so jaunga sach mein",
        "life jhand hai yaar",
        "dimag kharab ho raha hai",
        "kyun hota hai mere sath hi",
    ],
    'Fun': [
        "chal movie dekhte hain weekend",
        "party kab kar rahe ho bhai",
        "valo khelne aa raha kya",
        "bohot funny tha wo scene",
        "trip plan karein goa ka",
        "concert ke tickets le liye",
    ],
    'Simping': [
        "uski smile dekhi yaar maine",
        "shaadi karega usse pakka",
        "bohot cute hai wo ladki",
        "dil aa gaya bhai uspe",
        "crush hai mera usp ar",
    ],
    'Cravings': [
        "swiggy karein kuch order",
        "maggie banade bhai jaldi",
        "momos khane chalein hostel ke",
        "biryani ka mann hai bohot",
        "chai aur sutta chahiye abhi",
    ],
    'Gossip': [
        "wo dono ka kuch chal raha tha pata chala",
        "uska breakup ho gaya bhai suna",
        "tujhe pata wo wala scene",
        "saale ne ye kar diya yaar",
        "drama ho gaya hostel mein",
    ],
    'Money': [
        "paisa de de bhai mera",
        "split karde bill ka",
        "gpay karde jaldi se",
        "kitne hue total amount",
        "udhar hai mera tujh pe",
    ],
    'Other': [
        "ok",
        "haan",
        "hi",
        "hello",
        "hmm",
        "kk done",
        "theek hai",
        "matlab",
        "kya",
        "kyu",
    ],
}

# Pre-compute prototype embeddings
print("Pre-computing category prototypes...")
proto_embs = {cat: embed_model.encode(msgs).mean(axis=0) for cat, msgs in prototypes.items()}

def embed_classify(msg, top_threshold=0.50, margin=0.08):
    """Returns category with confidence + margin checks."""
    m = str(msg).strip()
    
    # Length gate: short messages can't be reliably classified
    word_count = len(m.split())
    if word_count < 2:
        return ['Other']
    
    e = embed_model.encode(m)
    scores = {
        cat: float(np.dot(e, p) / (np.linalg.norm(e) * np.linalg.norm(p)))
        for cat, p in proto_embs.items()
    }
    
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    top_cat, top_score = ranked[0]
    second_cat, second_score = ranked[1]
    
    # Not confident enough
    if top_score < top_threshold:
        return None  # send to LLM
    
    # Top wins clearly: single label
    if (top_score - second_score) > margin:
        return [top_cat] if top_cat != 'Other' else ['Other']
    
    # Close race: legitimate multi-label
    if second_score >= top_threshold:
        labels = [top_cat, second_cat]
        labels = [l for l in labels if l != 'Other']
        return labels if labels else ['Other']
    
    return [top_cat]

# ==========================================
# PARSING
# ==========================================
def parse_chat(filepath):
    print(f"Reading {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Improved regex to handle various WhatsApp formats
    date_regex = r'^(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}),\s*(\d{1,2}:\d{2})\s?([ap]m)?\s*-\s*(.*?):\s*(.*)'
    messages = []
    buffer_data = None

    for line in lines:
        line = line.strip().replace('\x00', '')
        if not line: continue
        match = re.match(date_regex, line, re.IGNORECASE)
        if match:
            if buffer_data: messages.append(buffer_data)
            date, time_str, ampm, sender, msg = match.groups()
            ampm = ampm if ampm else ""
            buffer_data = [date, time_str, ampm, sender, msg] 
        else:
            if buffer_data: 
                if buffer_data[-1]: buffer_data[-1] += " " + line
                else: buffer_data[-1] = line
    if buffer_data: messages.append(buffer_data)

    return pd.DataFrame(messages, columns=['Date', 'Time', 'AMPM', 'Sender', 'Message'])

# ==========================================
# FILE GENERATOR
# ==========================================
def generate_vibe_file(df, results, filepath):
    file_basename = os.path.basename(filepath)
    vibe_file = os.path.join("data/processed", f"{file_basename}_vibes.txt")
    print(f"\nGenerating {vibe_file}...")
    with open(vibe_file, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            vibe = results.get(str(idx), ["Unclassified"])
            # Join list of vibes into a string
            vibe_str = ", ".join(vibe) if isinstance(vibe, list) else str(vibe)
            line = f"{row['Date']}, {row['Time']}{row['AMPM']} - {row['Sender']}: [{vibe_str}] {row['Message'][:50]}...\n"
            f.write(line)
    print(f"✅ Saved vibe log to {vibe_file}")

def save_results(output_file, results):
    """Saves results with keys sorted numerically."""
    sorted_results = {str(k): results[str(k)] for k in sorted(map(int, results.keys()))}
    with open(output_file, 'w') as f:
        json.dump(sorted_results, f, indent=4)

# ==========================================
# CLASSIFICATION ENGINE
# ==========================================
def classify_chat_history(filepath, model_name=DEFAULT_MODEL):
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return

    file_basename = os.path.basename(filepath)
    output_file = os.path.join("data/processed", f"{file_basename}_classes.json")

    df = parse_chat(filepath)
    total_msgs = len(df)
    print(f"Loaded {total_msgs} messages.")

    results = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                results = json.load(f)
            print(f"Loaded database: {len(results)} classified so far.")
        except json.JSONDecodeError:
            print("Checkpoint file corrupted. Starting fresh.")
        except Exception as e:
            print(f"Error loading checkpoint file: {e}. Starting fresh.")
    
    missing_indices = [i for i in range(total_msgs) if str(i) not in results]
    
    if not missing_indices:
        print("🎉 All messages classified!")
        generate_vibe_file(df, results, filepath)
        return

    # --- STAGE 1 & 2: FAST PROCESSING ---
    print(f"Running Hybrid Pipeline (Stage 1 & 2) on {len(missing_indices)} messages...")
    
    system_patterns = [
        r"<Media omitted>", 
        r"This message was deleted", 
        r"You deleted this message",
        r"This message was edited",
        r"pinned a message"
    ]

    llm_queue = [] # Indices that need LLM attention
    unique_messages = {} # content -> list of indices

    for idx in missing_indices:
        content = df.iloc[idx]['Message']
        if not isinstance(content, str) or not content.strip():
            results[str(idx)] = ["Other"]
            continue

        content_clean = content.strip()
        
        # System messages
        is_system = False
        for pat in system_patterns:
            if re.search(pat, content_clean, re.IGNORECASE):
                results[str(idx)] = ["Other"]
                is_system = True
                break
        if is_system: continue

        # Stage 1: Quick Classify
        quick_res = quick_classify(content_clean)
        if quick_res:
            results[str(idx)] = quick_res
            continue

        # Stage 2: Embedding Classify
        embed_res = embed_classify(content_clean)
        if embed_res:
            results[str(idx)] = embed_res
            continue
        
        # If both fail, send to LLM Queue (with deduping)
        content_key = content_clean.lower()
        if content_key not in unique_messages:
            unique_messages[content_key] = []
        unique_messages[content_key].append(idx)

    save_results(output_file, results)
    print(f"Hybrid stages complete. {len(results)} total classified.")
    
    # --- STAGE 3: LLM FOR AMBIGUOUS MESSAGES ---
    unique_content_list = list(unique_messages.keys())
    total_unique = len(unique_content_list)
    
    if total_unique == 0:
        print("🎉 Pipeline finished without LLM!")
        generate_vibe_file(df, results, filepath)
        return

    print(f"Stage 3: {total_unique} ambiguous messages sent to {model_name}...")
    
    current_ptr = 0
    batch_num = 0
    est_total_batches = (total_unique // BATCH_SIZE_LIMIT) + 1

    while current_ptr < total_unique:
        batch_num += 1
        batch_content_keys = []
        batch_text = ""
        current_char_count = 0
        
        while len(batch_content_keys) < BATCH_SIZE_LIMIT and current_ptr < total_unique:
            content_key = unique_content_list[current_ptr]
            rep_idx = unique_messages[content_key][0]
            
            # Context window: pass previous 2 messages if available
            context_text = ""
            if rep_idx >= 2:
                for i in range(max(0, rep_idx-2), rep_idx):
                    prev_msg = df.iloc[i]['Message']
                    prev_sender = df.iloc[i]['Sender']
                    context_text += f"(Context) {prev_sender}: {prev_msg[:50]}\n"

            msg_line = f"{context_text}{rep_idx}: {content_key[:500]}\n"
            msg_len = len(msg_line)
            
            if current_char_count + msg_len > CHAR_LIMIT_PER_BATCH and len(batch_content_keys) > 0:
                break
                
            batch_text += msg_line
            batch_content_keys.append(content_key)
            current_char_count += msg_len
            current_ptr += 1

        system_prompt = """
        You classify Hinglish college chat messages into categories.
        Categories: Study, Rant, Fun, Simping, Cravings, Logistics, Gossip, Money, Other

        Use "Other" for:
        - Pure greetings: "hi", "hello", "bye"
        - Single words with no topic: "kyu", "kya", "group"
        - Pure acknowledgments standing alone: "ok", "hmm", "nice"
        - Random reactions: "yayyy", "oof", "broo"

        Use the category that BEST fits. Multi-label only when genuinely both apply.

        Examples:
        "Kyu" → ["Other"]
        "Hi" → ["Other"]
        "Group" → ["Other"]
        "Yayyyy" → ["Other"]
        "yaar exam ki tension hai" → ["Study", "Rant"]
        "kal mall chalein?" → ["Logistics", "Fun"]
        "bhook lagi hai swiggy karein" → ["Cravings", "Logistics"]
        "ok aa raha 10 min mein" → ["Logistics"]

        Output JSON: {"ID": ["Category"]}
        """

        success = False
        attempts = 0
        while not success and attempts < 2:
            try:
                response = ollama.chat(model=model_name, messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': f"Classify these:\n{batch_text}"},
                ], format='json')
                
                new_data = json.loads(response['message']['content'])
                for content_key in batch_content_keys:
                    rep_idx = unique_messages[content_key][0]
                    classification = new_data.get(str(rep_idx), ["Other"])
                    if isinstance(classification, str): classification = [classification]
                    for idx in unique_messages[content_key]:
                        results[str(idx)] = classification
                
                save_results(output_file, results)
                print(f"Batch {batch_num}/{est_total_batches} ✅")
                success = True
            except:
                attempts += 1
                time.sleep(1)

        if not success: print(f"Batch {batch_num} ❌")

    print("\nProcessing complete.")
    generate_vibe_file(df, results, filepath)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify WhatsApp chat messages.")
    parser.add_argument("filepath", type=str)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    args = parser.parse_args()
    classify_chat_history(args.filepath, args.model)
