import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
import pandas as pd
import json
import time
import re
import os
from dotenv import load_dotenv
from collections import Counter
import argparse

# Load environment variables from .env file
load_dotenv()

# ==========================================
# CONFIGURATION
# ==========================================
API_KEY = os.getenv("GOOGLE_API_KEY")
WORD_LIMIT = 5000 

# RATE LIMITS (9 RPM)
REQUESTS_PER_MIN = 9
TARGET_CYCLE_TIME = 60.0 / REQUESTS_PER_MIN

# ==========================================
# 1. LOCAL PROCESSING
# ==========================================
def parse_and_count_words(filepath):
    print(f"Reading {filepath}...")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print("File not found.")
        exit()

    clean_words = []
    ignore_phrases = [
        "<media omitted>", "this message was deleted", "this message was edited", 
        "image omitted", "video omitted", "sticker omitted", "gif omitted"
    ]

    for line in lines:
        line = line.lower().strip()
        for phrase in ignore_phrases:
            line = line.replace(phrase, "")
        line = re.sub(r'^\d{1,2}[/-]\d{1,2}[/-]\d{2,4},?\s*\d{1,2}:\d{2}\s*[ap]m\s*-\s*.*?:', '', line)
        words = re.findall(r'\b\w+\b', line)
        words = [w for w in words if len(w) > 2 and not w.isdigit()]
        clean_words.extend(words)

    counter = Counter(clean_words)
    top_words = {w for w, c in counter.most_common(WORD_LIMIT)}
    return top_words

# ==========================================
# 2. ITERATIVE UPDATE LOGIC
# ==========================================
def update_lexicon(filepath):
    if not API_KEY:
        print("Error: GOOGLE_API_KEY not found in .env file.")
        return

    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return
        
    output_file = f"{filepath}_lexicon.json"

    # Load Existing
    existing_data = {"lexicon": {}, "stopwords": [], "topics": {}}
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                existing_data = json.load(f)
            print(f"Loaded existing lexicon: {output_file}")
        except:
            pass

    # Find New Words
    known_words = set(existing_data['lexicon'].keys()) | set(existing_data['stopwords'])
    current_top_words = parse_and_count_words(filepath)
    new_words = list(current_top_words - known_words)
    
    if not new_words:
        print("No new words to classify!")
        return

    print(f"Found {len(new_words)} new words. Sending to Gemini...")

    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')
    
    # 8000 words ~ 20k-24k tokens (including overhead)
    BATCH_SIZE = 1000 
    
    for i in range(0, len(new_words), BATCH_SIZE):
        batch_start_time = time.time()
        
        batch = new_words[i:i+BATCH_SIZE]
        print(f"Processing batch {i//BATCH_SIZE + 1} ({len(batch)} words)...", end=" ", flush=True)
        
        prompt = f"""
        Classify these Hinglish/English words from a college group chat.
        Words: {", ".join(batch)}

        Return JSON with:
        1. "stopwords": List of filler words (hai, mein, the, and, ok, etc).
        2. "lexicon": Dictionary of meaningful words with sentiment (-1.0 to 1.0).
        3. "topics": Dictionary mapping words to these SPECIFIC categories:
            - "Study": (exam, marks, sir, lab, assignment, class, deadline, code, laptop, bug, wifi, server)
            - "Rant": (cry, sad, hate, bc, mc, pain, tired, fuck, hell, bot, noob, trash, clown, chup, nikal, fake)
            - "Fun": (party, movie, song, lol, haha, dance, vibe, game, valo, cod)
            - "Simping": (crush, cute, date, love, bhabhi, relationship)
            - "Cravings": (food, eat, mess, canteen, swiggy, pizza, chai)
            - "Logistics": (kab, kahan, time, meet, link, ok, done, reach)
        
        Do not create new categories. If a word fits none, do not add it to topics.
        """

        try:
            response = model.generate_content(
                prompt,
                generation_config={"response_mime_type": "application/json"},
                safety_settings={category: HarmBlockThreshold.BLOCK_NONE for category in [
                    HarmCategory.HARM_CATEGORY_HARASSMENT,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT
                ]}
            )
            
            new_data = json.loads(response.text)
            
            existing_data['lexicon'].update(new_data.get('lexicon', {}))
            existing_data['stopwords'] = list(set(existing_data['stopwords'] + new_data.get('stopwords', [])))
            
            # Merge Topics
            for topic, words in new_data.get('topics', {}).items():
                topic = topic.capitalize()
                if topic in existing_data['topics']:
                    existing_data['topics'][topic] = list(set(existing_data['topics'][topic] + words))
                else:
                    existing_data['topics'][topic] = words

            print(f"✅ Success! (+{len(new_data.get('lexicon', {}))} words)")

        except json.JSONDecodeError:
            print("❌ Batch failed: JSON Parsing Error (likely truncation)")
            # Debug: Print the end of the response to see where it cut off
            if response and response.text:
                print(f"   Tail of response: ...{response.text[-100:]}")
        except Exception as e:
            print(f"❌ Batch failed: {e}")
        
        # SMART SLEEP
        elapsed = time.time() - batch_start_time
        sleep_time = max(0, TARGET_CYCLE_TIME - elapsed)
        if sleep_time > 0:
            time.sleep(sleep_time)

    with open(output_file, 'w') as f:
        json.dump(existing_data, f, indent=4)
        
    print("\nLexicon Updated Successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a sentiment lexicon from a WhatsApp chat file.")
    parser.add_argument("filepath", type=str, help="The path to the WhatsApp chat .txt file.")
    args = parser.parse_args()
    
    update_lexicon(args.filepath)