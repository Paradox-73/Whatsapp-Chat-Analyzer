import ollama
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
# Default model, can be overridden by env or args
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# BATCH SETTINGS
# Reduced for local models which typically have smaller context windows (e.g., 4k-8k tokens)
# 8k tokens ~ 32k chars. Keeping it safe with ~12k chars for input to allow for system prompt + response.
BATCH_SIZE_LIMIT = 50      
CHAR_LIMIT_PER_BATCH = 12000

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
    file_basename = os.path.basename(filepath)
    vibe_file = os.path.join("data/processed", f"{file_basename}_vibes.txt")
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
            print("Checkpoint file corrupted (JSONDecodeError). Starting fresh.")
        except Exception as e:
            print(f"Error loading checkpoint file: {e}. Starting fresh.")
    missing_indices = [i for i in range(total_msgs) if str(i) not in results]
    
    if not missing_indices:
        print("🎉 All messages classified!")
        generate_vibe_file(df, results, filepath)
        return

    print(f"\nStatus: {len(missing_indices)} messages remaining.")
    print(f"Using Ollama model: {model_name}")
    print(f"Starting processing... Press Ctrl+C to stop safely.\n")

    current_idx_ptr = 0
    
    # Pre-compiled regex for system messages
    system_patterns = [
        r"<Media omitted>", 
        r"This message was deleted", 
        r"You deleted this message",
        r"This message was edited"
    ]
    
    while current_idx_ptr < len(missing_indices):
        
        # --- MAXIMIZED DYNAMIC BATCHING ---
        batch_ids = []
        batch_text = ""
        current_char_count = 0
        
        # Temporary storage for auto-classified messages (skip AI)
        auto_classified = {}

        while len(batch_ids) < BATCH_SIZE_LIMIT and current_idx_ptr < len(missing_indices):
            idx = missing_indices[current_idx_ptr]
            row = df.iloc[idx]
            content = row['Message']
            
            # --- AUTO-CLASSIFICATION FILTER ---
            # Check if message is just a system/media message
            is_system = False
            if isinstance(content, str):
                for pat in system_patterns:
                    if re.search(pat, content, re.IGNORECASE):
                        is_system = True
                        break
            
            if is_system:
                auto_classified[str(idx)] = "Other"
                current_idx_ptr += 1
                continue
            # ----------------------------------
            
            # Truncate single outlier messages
            content_trunc = str(content)[:2000] 
            
            msg_line = f"{idx}: {row['Sender']}: {content_trunc}\n"
            msg_len = len(msg_line)
            
            # Stop if adding this message would cross the limit
            if current_char_count + msg_len > CHAR_LIMIT_PER_BATCH:
                if len(batch_ids) == 0: 
                    pass 
                else:
                    break 
            
            batch_text += msg_line
            batch_ids.append(idx)
            current_char_count += msg_len
            current_idx_ptr += 1

        # If we have auto-classified items, save them immediately
        if auto_classified:
            results.update(auto_classified)
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=4)
            print(f"⏩ Auto-classified {len(auto_classified)} system messages.")

        # If no messages for AI (all were auto-classified), continue to next loop
        if not batch_ids:
            continue

        print(f"Processing Batch ({len(batch_ids)} msgs, {current_char_count} chars)...", end=" ", flush=True)

        system_prompt = """
        You are a data processing engine. You must output ONLY valid JSON.
        No introductions. No explanations. No markdown formatting.
        
        Task: Classify WhatsApp messages into exactly ONE category per message.
        
        Categories:
        1. "Study": Academic, exams, assignments, labs, code, bugs, tech.
        2. "Rant": Complaining, anger, sadness, cursing, frustration.
        3. "Fun": Jokes, memes, laughter, parties, movies, games.
        4. "Simping": Relationships, crushes, dating, cute stuff.
        5. "Cravings": Food, hunger, ordering, mess, chai/coffee.
        6. "Logistics": Planning, meeting times, locations, links, "ok/done".
        7. "Other": Greetings, media omitted, unintelligible.
        
        Input Format: "ID: Sender: Message"
        Output Format: JSON mapping ID to Category.
        Example: {"45": "Study", "46": "Rant"}
        """

        user_prompt = f"""
        Classify these messages:
        {batch_text}
        """

        success = False
        attempts = 0
        max_attempts = 3
        
        while not success and attempts < max_attempts:
            try:
                response = ollama.chat(model=model_name, messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt},
                ], format='json')
                
                content = response['message']['content']
                
                # --- RESPONSE CLEANING ---
                # Remove markdown code blocks if present
                content = re.sub(r'```json\s*', '', content)
                content = re.sub(r'```', '', content)
                content = content.strip()
                # -------------------------

                new_data = json.loads(content)
                
                # Basic validation: ensure keys match batch_ids
                valid_data = {}
                for msg_id in batch_ids:
                    s_id = str(msg_id)
                    if s_id in new_data:
                        valid_data[s_id] = new_data[s_id]
                
                if not valid_data:
                    raise ValueError("No valid IDs returned in JSON")

                results.update(valid_data)
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=4)
                
                print(f"✅")
                success = True

            except Exception as e:
                attempts += 1
                print(f"⚠️ Error: {e}. Retry...", end=" ")
                time.sleep(1)

        if not success:
            print(f"❌ Batch FAILED after {max_attempts} attempts. Skipping.")

    print("\nBatch processing finished.")
    generate_vibe_file(df, results, filepath)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify WhatsApp chat messages using a local Ollama model.")
    parser.add_argument("filepath", type=str, help="The path to the WhatsApp chat .txt file.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Ollama model name (default: llama3)")
    args = parser.parse_args()
    
    classify_chat_history(args.filepath, args.model)
