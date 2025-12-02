import pandas as pd
import json
import os
import sys
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import (
    generate_response, get_data_path, get_output_path,
)
from prompts.quality_prompts import DIALOGUE_QUALITY_PROMPT

# Configuration
MIN_USER_TURNS = int(os.getenv("MIN_USER_TURNS", 3))
MAX_INVALID_RATIO = float(os.getenv("MAX_INVALID_RATIO", 0.5))
LONG_DIALOGUE_TOKEN_THRESHOLD = int(os.getenv("LONG_DIALOGUE_TOKEN_THRESHOLD", 1000))
# Parse comma-separated lists
_invalid_kw_str = os.getenv("INVALID_KEYWORDS", "语音信箱,转接中,无人接听,空号,请在哔声后留言")
INVALID_KEYWORDS = [x.strip() for x in _invalid_kw_str.split(",") if x.strip()]
_filler_str = os.getenv("FILLER_WORDS", "嗯,啊,哦,好,好的,对,是")
FILLER_WORDS = [x.strip() for x in _filler_str.split(",") if x.strip()]
# discriminator model
SMALL_MODEL_API_KEY = os.getenv("SMALL_MODEL_API_KEY", "sk-7CSWe-Fy2uQkk4M0jilFdQ")
SMALL_MODEL_API_BASE = os.getenv("SMALL_MODEL_API_BASE", "http://deepseek.llm.ctripcorp.com")
SMALL_MODEL_NAME = os.getenv("SMALL_MODEL_NAME", "qwen2.5-7b-instruct")
# Input/Output Paths
INPUT_PATH = get_data_path(os.getenv("RAW_DATA_PATH", "dataset/src_data.csv"))
OUTPUT_PATH = get_output_path(os.getenv("PROCESSED_DATA_PATH", "dataset/filtered.csv"))

def parse_dialogue(full_dialogue):
    turns = []
    if not isinstance(full_dialogue, str):
        return []
    lines = full_dialogue.split('\n')
    for line in lines:
        if ':' in line:
            parts = line.split(':', 1)
            if len(parts) == 2:
                speaker, content = parts
                turns.append({"speaker": speaker.strip(), "content": content.strip()})
    return turns

def check_hard_rules(turns):
    """Return (Passed, Reason)"""
    user_turns = [t['content'] for t in turns if t['speaker'] == '用户']
    
    # 1. User Turn Count
    if len(user_turns) < MIN_USER_TURNS:
        return False, "Too few user turns"
    
    # 2. Keyword Check (Machine/Voicemail)
    full_text = "\n".join([t['content'] for t in turns])
    for kw in INVALID_KEYWORDS:
        if kw in full_text:
            return False, f"Contains keyword: {kw}"
            
    # 3. Invalid Ratio (Filler words)
    filler_count = 0
    for ut in user_turns:
        if ut in FILLER_WORDS or len(ut) < 2:
            filler_count += 1
    
    if len(user_turns) > 0 and (filler_count / len(user_turns) > MAX_INVALID_RATIO):
        return False, "High filler ratio"
        
    return True, "Passed"

def check_model_quality(dialogue_text):
    """Call small model to assess quality."""
    # Simple token estimation (char / 1.5)
    if len(dialogue_text) / 1.5 > LONG_DIALOGUE_TOKEN_THRESHOLD:
        return True, "Long dialogue bypassed"
        
    prompt = DIALOGUE_QUALITY_PROMPT.format(dialogue_text=dialogue_text)
    try:
        response = generate_response(
            prompt, 
            model=SMALL_MODEL_NAME,
            api_key=SMALL_MODEL_API_KEY,
            base_url=SMALL_MODEL_API_BASE,
            temperature=0.0
        )
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
            
        res_json = json.loads(response)
        return res_json.get('is_valid', False), res_json.get('reason', 'Model rejected')
    except Exception as e:
        print(f"Model check error: {e}")
        return True, "Model check failed (Default Keep)"

def main():
    print(f"Loading raw data from {INPUT_PATH}...")
    if not os.path.exists(INPUT_PATH):
        print("Input file not found.")
        return
        
    df = pd.read_csv(INPUT_PATH)
    df = df[df['due_date'] > '2025-07-16']
    print(f"Loaded {len(df)} records.")
    
    # Batch configuration
    BATCH_SIZE = 100
    buffer = []
    first_batch = True
    total_kept = 0
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    
    # Clear existing file if we are starting fresh
    if os.path.exists(OUTPUT_PATH):
        # os.remove(OUTPUT_PATH)
        pass
    
    print(f"Starting filtering... Output will be streamed to {OUTPUT_PATH}")
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        dialogue = row.get('full_dialogue', '')
        turns = parse_dialogue(dialogue)
        
        # 1. Hard Rules
        passed, reason = check_hard_rules(turns)
        if not passed:
            continue
            
        # 2. Model Check
        passed, reason = check_model_quality(dialogue)
        if not passed:
            continue
            
        buffer.append(row)
        
        # Flush buffer if full
        if len(buffer) >= BATCH_SIZE:
            batch_df = pd.DataFrame(buffer)
            mode = 'w' if first_batch else 'a'
            header = first_batch
            batch_df.to_csv(OUTPUT_PATH, mode=mode, header=header, index=False)
            
            total_kept += len(buffer)
            buffer = []
            first_batch = False
            
    # Flush remaining records
    if buffer:
        batch_df = pd.DataFrame(buffer)
        mode = 'w' if first_batch else 'a'
        header = first_batch
        batch_df.to_csv(OUTPUT_PATH, mode=mode, header=header, index=False)
        total_kept += len(buffer)
        
    print(f"Filtering complete. Kept {total_kept} / {len(df)} records.")
    print(f"Saved cleaned data to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
