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

    print(f"Processing trajectories from {INPUT_PATH}...")
    
    # Open input and output files
    # We read line by line to avoid loading everything into memory
    with open(INPUT_PATH, 'r', encoding='utf-8') as fin, \
         open(OUTPUT_PATH, 'w', encoding='utf-8') as fout:
        
        total_lines = sum(1 for _ in open(INPUT_PATH, 'r', encoding='utf-8'))
        fin.seek(0) # Reset pointer
        
        processed_count = 0
        kept_count = 0
        
        for line in tqdm(fin, total=total_lines):
            if not line.strip():
                continue
                
            record = json.loads(line)
            eval_result = evaluate_trajectory(record)
            
            if eval_result:
                record['evaluation'] = eval_result
                final_score = eval_result.get('final_score', 0)
                
                if final_score >= MIN_SCORE:
                    fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                    fout.flush()
                    kept_count += 1
            
            processed_count += 1
                
    print(f"Evaluation complete.")
    print(f"Processed count: {processed_count}")
    print(f"Filtered count: {kept_count} (Score >= {MIN_SCORE})")
    print(f"Saved filtered trajectories to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
