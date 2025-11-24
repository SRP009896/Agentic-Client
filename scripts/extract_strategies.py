import pandas as pd
import json
import os
import sys
from tqdm import tqdm

# Add parent directory to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import generate_response, get_raw_data_path, get_output_path
from prompts.strategy_prompts import STRATEGY_DETECTION_PROMPT, STRATEGY_EXTRACTION_PROMPT

# Configuration
DATA_PATH = get_raw_data_path()
OUTPUT_PATH = get_output_path("extracted_strategies_test.json")
TEST_SAMPLE_SIZE = 5 # User requested a few cases for testing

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
    
    extracted_strategies = []
    
    for idx, row in tqdm(samples.iterrows(), total=TEST_SAMPLE_SIZE):
        dialogue = row['full_dialogue']
        case_no = row['case_no']
        
        # Stage 1: Detection
        detect_prompt = STRATEGY_DETECTION_PROMPT.format(dialogue=dialogue)
        detect_res_str = generate_response(detect_prompt, temperature=0.0)
        detect_res = parse_json_response(detect_res_str)
        
        if not detect_res or not detect_res.get('has_highlight'):
            print(f"Case {case_no}: No highlight detected. Reason: {detect_res.get('reason') if detect_res else 'Parse Error'}")
            continue
            
        print(f"Case {case_no}: Highlight DETECTED! Extracting...")
        
        # Stage 2: Extraction
        extract_prompt = STRATEGY_EXTRACTION_PROMPT.format(dialogue=dialogue)
        extract_res_str = generate_response(extract_prompt, temperature=0.0)
        strategy_data = parse_json_response(extract_res_str)
        
        if strategy_data:
            strategy_data['source_case'] = case_no
            strategy_data['original_dialogue_snippet'] = dialogue[:200] + "..." # Preview
            extracted_strategies.append(strategy_data)
        else:
            print(f"Case {case_no}: Extraction failed.")

    print(f"\nSuccessfully extracted {len(extracted_strategies)} strategies.")
    
    # Save results
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(extracted_strategies, f, ensure_ascii=False, indent=2)
        
    print(f"Saved to {OUTPUT_PATH}")
    
    # Print preview
    for s in extracted_strategies:
        print(f"\n--- Strategy: {s.get('name')} ---")
        print(f"Intent: {s.get('intent')}")
        print(f"Description: {s.get('description')}")

if __name__ == "__main__":
    main()
