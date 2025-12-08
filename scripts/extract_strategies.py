import pandas as pd
import json
import os
import sys
from tqdm import tqdm

# Add parent directory to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import generate_response, get_data_path, get_output_path
from prompts.strategy_prompts import STRATEGY_DETECTION_PROMPT, STRATEGY_EXTRACTION_PROMPT

# Configuration
DATA_PATH = get_data_path(os.getenv("PROCESSED_DATA_PATH", "postloandialogueseriesmodeling/dataset/src_data.csv"))
OUTPUT_PATH = get_output_path("extracted_strategies_parquet2.jsonl")
TEST_SAMPLE_SIZE = 94048 # User requested a few cases for testing

def parse_json_response(response):
    try:
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
        return json.loads(response)
    except Exception as e:
        return None

def main():
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    
    # Filter for longer dialogues to increase chance of finding strategies
    # Assuming 'me_answer_sentences_cnt' indicates agent activity
    long_dialogues = df[df['me_answer_sentences_cnt'] > 5]
    print(f"Found {len(long_dialogues)} long dialogues. Sampling {TEST_SAMPLE_SIZE} for testing...")
    
    samples = long_dialogues.sample(TEST_SAMPLE_SIZE, random_state=42)
    
    print(f"Found {len(long_dialogues)} long dialogues. Sampling {TEST_SAMPLE_SIZE} for testing...")
    
    samples = long_dialogues.sample(TEST_SAMPLE_SIZE, random_state=42)
    
    # Load Memory Snapshots
    MEMORY_PATH = get_output_path("memory_snapshots.jsonl")
    memory_index = {}
    if os.path.exists(MEMORY_PATH):
        print(f"Loading memory snapshots from {MEMORY_PATH}...")
        with open(MEMORY_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    snap = json.loads(line)
                    # We only care about the Turn 0 memory (Initial State)
                    if snap.get('turn_index') == 0:
                        key = (str(snap.get('case_no')), str(snap.get('record_no')))
                        memory_index[key] = snap.get('memory_state')
                except:
                    pass
        print(f"Loaded {len(memory_index)} initial memory states.")
    else:
        print("Warning: Memory snapshots not found. Strategies will be extracted without profile context.")

    # Open file for streaming write (JSONL format, append mode)
    with open(OUTPUT_PATH, 'a', encoding='utf-8') as f:
        for idx, row in tqdm(samples.iterrows(), total=TEST_SAMPLE_SIZE):
            dialogue = row['full_dialogue']
            case_no = str(row['case_no'])
            record_no = str(row.get('record_no', '')) # Ensure record_no exists in src_data
            
            # Get User Profile
            user_profile = memory_index.get((case_no, record_no), "Unknown Profile")
            
            # Stage 1: Detection
            detect_prompt = STRATEGY_DETECTION_PROMPT.format(dialogue=dialogue)
            detect_res_str = generate_response(detect_prompt, temperature=0.0)
            detect_res = parse_json_response(detect_res_str)
            
            if not detect_res or not detect_res.get('has_highlight'):
                print(f"Case {case_no}: No highlight detected.")
                continue
                
            print(f"Case {case_no}: Highlight DETECTED! Extracting...")
            
            # Stage 2: Extraction
            extract_prompt = STRATEGY_EXTRACTION_PROMPT.format(
                dialogue=dialogue,
                user_profile=json.dumps(user_profile, ensure_ascii=False, indent=2)
            )
            extract_res_str = generate_response(extract_prompt, temperature=0.0)
            strategy_list = parse_json_response(extract_res_str)
            
            if strategy_list and isinstance(strategy_list, list):
                print(f"--- Extracted {len(strategy_list)} tactics ---")
                for strategy_item in strategy_list:
                    strategy_item['source_case'] = case_no
                    strategy_item['original_dialogue_snippet'] = dialogue[:200] + "..."
                    
                    # Write immediately
                    f.write(json.dumps(strategy_item, ensure_ascii=False) + '\n')
                f.flush()
            else:
                print(f"Case {case_no}: Extraction failed or invalid format.")

    print(f"\nDone! Saved strategies to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
