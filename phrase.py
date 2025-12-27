import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
import pandas as pd
import json
import time
import os
import re
from dotenv import load_dotenv
import sys
import argparse

# Load environment variables from .env file
load_dotenv()

# ==========================================
# CONFIGURATION
# ==========================================
API_KEY = os.getenv("GOOGLE_API_KEY")

# RATE LIMITS (Optimized for 9 RPM / 250k TPM)
REQUESTS_PER_MIN = 9
# 60s / 9 reqs = 6.66s per cycle. 
# We sleep (6.66 - api_time) to stay exactly at limit.
TARGET_CYCLE_TIME = 60.0 / REQUESTS_PER_MIN 

# BATCH SETTINGS
# Increased to ensure we hit the char limit first
BATCH_SIZE_LIMIT = 1000      
# 25k tokens * 4 chars/token = 100k chars. 
# We use 95k to leave room for the system prompt.
CHAR_LIMIT_PER_BATCH = 95000 

# ==========================================
# PARSING
# ==========================================
def parse_chat(filepath):
    print(f"Reading {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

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
            if buffer_data: buffer_data[-1] += " " + line
    if buffer_data: messages.append(buffer_data)

    return pd.DataFrame(messages, columns=['Date', 'Time', 'AMPM', 'Sender', 'Message'])

# ==========================================
# FILE GENERATOR
# ==========================================
def generate_vibe_file(df, results, filepath):
    vibe_file = f"{filepath}_vibes.txt"
    print(f"\nGenerating {vibe_file}...")
    with open(vibe_file, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            vibe = results.get(str(idx), "Unclassified")
            line = f"{row['Date']}, {row['Time']}{row['AMPM']} - {row['Sender']}: [{vibe}] {row['Message'][:50]}...\n"
            f.write(line)
    print(f"✅ Saved vibe log to {vibe_file}")

# ==========================================
# CLASSIFICATION ENGINE
# ==========================================
def classify_chat_history(filepath):
    if not API_KEY:
        print("Error: GOOGLE_API_KEY not found in .env file.")
        return
    
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return

    output_file = f"{filepath}_classes.json"

    df = parse_chat(filepath)
    total_msgs = len(df)
    print(f"Loaded {total_msgs} messages.")

    results = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                results = json.load(f)
            print(f"Loaded database: {len(results)} classified so far.")
        except:
            print("Checkpoint file corrupted. Starting fresh.")

    missing_indices = [i for i in range(total_msgs) if str(i) not in results]
    
    if not missing_indices:
        print("🎉 All messages classified!")
        generate_vibe_file(df, results, filepath)
        return

    print(f"\nStatus: {len(missing_indices)} messages remaining.")
    
    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')
    
    safety_settings = {category: HarmBlockThreshold.BLOCK_NONE for category in [
        HarmCategory.HARM_CATEGORY_HARASSMENT,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT
    ]}

    print(f"Starting processing... Press Ctrl+C to stop safely.\n")

    current_idx_ptr = 0
    
    while current_idx_ptr < len(missing_indices):
        batch_start_time = time.time()
        
        # --- MAXIMIZED DYNAMIC BATCHING ---
        batch_ids = []
        batch_text = ""
        current_char_count = 0
        
        while len(batch_ids) < BATCH_SIZE_LIMIT and current_idx_ptr < len(missing_indices):
            idx = missing_indices[current_idx_ptr]
            row = df.iloc[idx]
            
            # Truncate single outlier messages that exceed the ENTIRE limit alone
            # But keep them large enough (10k chars) to be useful
            content = row['Message'][:10000] 
            
            msg_line = f"{idx}: {row['Sender']}: {content}\n"
            msg_len = len(msg_line)
            
            # Stop if adding this message would cross the 95k char limit
            if current_char_count + msg_len > CHAR_LIMIT_PER_BATCH:
                if len(batch_ids) == 0: 
                    # If a SINGLE message is > 95k chars (rare), send it alone (truncated above)
                    pass 
                else:
                    break 
            
            batch_text += msg_line
            batch_ids.append(idx)
            current_char_count += msg_len
            current_idx_ptr += 1

        print(f"Processing Batch ({len(batch_ids)} msgs, {current_char_count} chars)...", end=" ", flush=True)

        prompt = f"""
        Classify these WhatsApp messages into exactly ONE category per message.
        
        Categories:
        1. "Study": Academic talk, exams, assignments, marks, classes, labs, teachers, Tech talk, coding, bugs, laptops, servers.
        2. "Rant": Complaining, crying, anger, sadness, cursing, frustration.
        3. "Fun": Jokes, memes, laughter (lol/haha), parties, movies, hanging out, games (Valorant/COD).
        4. "Simping": Relationships, crushes, dating, cute stuff, couples.
        5. "Cravings": Food, hunger, ordering (Swiggy/Zomato), mess, chai/coffee.
        6. "Logistics": Planning, meeting times, locations, links, "ok/done", replies.
        7. "Other": Greetings, media omitted, unintelligible. Try to keep this minimum and as last resort.

        Return ONLY valid JSON mapping ID to Category.
        Example: {{"45": "Study", "46": "Rant"}}

        Messages:
        {batch_text}
        """

        success = False
        attempts = 0
        max_attempts = 3
        
        while not success and attempts < max_attempts:
            try:
                response = model.generate_content(
                    prompt,
                    generation_config={"response_mime_type": "application/json"},
                    safety_settings=safety_settings
                )
                
                new_data = json.loads(response.text)
                results.update(new_data)
                with open(output_file, 'w') as f:
                    json.dump(results, f)
                
                print(f"✅")
                success = True

            except Exception as e:
                attempts += 1
                wait_time = attempts * 5
                print(f"⚠️ Error: {e}. Retry in {wait_time}s...", end=" ")
                time.sleep(wait_time)

        if not success:
            print(f"❌ Batch FAILED after {max_attempts} attempts. Skipping.")

        # SMART RATE LIMITING
        # We deduct the time spent waiting for the API from the cycle time
        elapsed = time.time() - batch_start_time
        sleep_time = max(0, TARGET_CYCLE_TIME - elapsed)
        
        if sleep_time > 0:
            time.sleep(sleep_time)

    print("\nBatch processing finished.")
    generate_vibe_file(df, results, filepath)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify WhatsApp chat messages using a GenAI model.")
    parser.add_argument("filepath", type=str, help="The path to the WhatsApp chat .txt file.")
    args = parser.parse_args()
    
    classify_chat_history(args.filepath)