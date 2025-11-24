import json
import os
import sys
from tqdm import tqdm

# Add parent directory to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import generate_response, get_output_path
from prompts.evaluation_prompts import EVALUATION_PROMPT

# Configuration
INPUT_PATH = get_output_path("generated_trajectories.jsonl")
OUTPUT_PATH = get_output_path("filtered_trajectories.jsonl")
MIN_SCORE = 4  # Keep trajectories with score >= 4 (out of 5)

def evaluate_trajectory(record):
    """
    Call LLM to evaluate a single trajectory record.
    """
    prompt = EVALUATION_PROMPT.format(
        context=record['context'],
        user_input=record['user_input'],
        agent_reply=record['agent_reply'],
        trajectory=record['trajectory']
    )
    
    try:
        response = generate_response(prompt, temperature=0.0) # Use deterministic output for eval
        # Clean up code blocks if present
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
            
        eval_result = json.loads(response)
        return eval_result
    except Exception as e:
        print(f"Error evaluating record: {e}")
        return None

def main():
    print(f"Loading trajectories from {INPUT_PATH}...")
    if not os.path.exists(INPUT_PATH):
        print(f"Error: Input file {INPUT_PATH} not found.")
        return

    records = []
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    
    print(f"Loaded {len(records)} trajectories. Starting evaluation...")
    
    filtered_records = []
    
    for record in tqdm(records):
        eval_result = evaluate_trajectory(record)
        
        if eval_result:
            record['evaluation'] = eval_result
            final_score = eval_result.get('final_score', 0)
            
            if final_score >= MIN_SCORE:
                filtered_records.append(record)
            else:
                pass
                
    print(f"Evaluation complete.")
    print(f"Original count: {len(records)}")
    print(f"Filtered count: {len(filtered_records)} (Score >= {MIN_SCORE})")
    
    print(f"Saving filtered trajectories to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for record in filtered_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            
    print("Done!")

if __name__ == "__main__":
    main()
