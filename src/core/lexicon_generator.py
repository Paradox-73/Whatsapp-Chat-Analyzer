import ollama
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
# Default model, can be overridden by env or args
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

WORD_LIMIT = 5000 

# BATCH SETTINGS
# Reduced for local models
# 1000 words list + prompt might be large, but usually fits 8k context. 
# Reducing to 300 to be safe and get better quality.
BATCH_SIZE = 300 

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
def update_lexicon(filepath, model_name=DEFAULT_MODEL):
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return
        
    file_basename = os.path.basename(filepath)
    output_file = os.path.join("data/processed", f"{file_basename}_lexicon.json")

    # Load Existing
    existing_data = {"lexicon": {}, "stopwords": [], "topics": {}}
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                existing_data = json.load(f)
            print(f"Loaded existing lexicon: {output_file}")
        except json.JSONDecodeError:
            print(f"Error: Existing lexicon file '{output_file}' is not a valid JSON. Initializing with empty data.")
        except Exception as e:
            print(f"Error loading existing lexicon file '{output_file}': {e}. Initializing with empty data.")

    # Find New Words
    known_words = set(existing_data['lexicon'].keys()) | set(existing_data['stopwords'])
    current_top_words = parse_and_count_words(filepath)
    new_words_list = list(current_top_words - known_words)
    
    if not new_words_list:
        print("No new words to classify!")
        return

    total_batches = (len(new_words_list) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"Found {len(new_words_list)} new words. Using Ollama model: {model_name}...")

    for i in range(0, len(new_words_list), BATCH_SIZE):
        batch_num = i // BATCH_SIZE + 1
        batch = new_words_list[i:i+BATCH_SIZE]
        print(f"Batch {batch_num} of {total_batches} ({len(batch)} words)...", end=" ", flush=True)
        
        system_prompt = """
        You are an AI assistant specialized in linguistics and sentiment analysis for Hinglish/English chat data.
        Return raw JSON only.
        """
        
        user_prompt = f"""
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
            - "Gossip": (drama, secret, guess, hear, leak, news, hot, spice)
            - "Money": (gpay, pay, bill, split, cash, money, rupees, rs, price, cost)
        
        Do not create new categories. If a word fits none, do not add it to topics.
        """

        try:
            response = ollama.chat(model=model_name, messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
            ], format='json')
            
            content = response['message']['content']
            new_data = json.loads(content)
            
            existing_data['lexicon'].update(new_data.get('lexicon', {}))
            existing_data['stopwords'] = list(set(existing_data['stopwords'] + new_data.get('stopwords', [])))
            
            # Merge Topics
            for topic, words in new_data.get('topics', {}).items():
                topic = topic.capitalize()
                # Ensure words from new_data is a list
                if isinstance(words, str):
                    words = [words]
                elif not isinstance(words, list): # Handle other unexpected types gracefully
                    words = []

                if topic in existing_data['topics']:
                    # Ensure existing topic value is a list before concatenation
                    if isinstance(existing_data['topics'][topic], str):
                        existing_data['topics'][topic] = [existing_data['topics'][topic]]
                    existing_data['topics'][topic] = list(set(existing_data['topics'][topic] + words))
                else:
                    existing_data['topics'][topic] = words

            print(f"✅ Success! (+{len(new_data.get('lexicon', {}))} words)")

        except json.JSONDecodeError:
            print("❌ Batch failed: JSON Parsing Error")
        except Exception as e:
            print(f"❌ Batch failed: {e}")
            time.sleep(1)

    # Sort lexicographically for better organization
    existing_data['lexicon'] = dict(sorted(existing_data['lexicon'].items()))
    existing_data['stopwords'].sort()
    existing_data['topics'] = dict(sorted(existing_data['topics'].items()))
    for topic in existing_data['topics']:
        existing_data['topics'][topic].sort()

    with open(output_file, 'w') as f:
        json.dump(existing_data, f, indent=4)
        
    print("\nLexicon Updated Successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a sentiment lexicon from a WhatsApp chat file using local Ollama.")
    parser.add_argument("filepath", type=str, help="The path to the WhatsApp chat .txt file.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Ollama model name (default: llama3)")
    args = parser.parse_args()
    
    update_lexicon(args.filepath, args.model)
