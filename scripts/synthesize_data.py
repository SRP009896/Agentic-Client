import pandas as pd
import json
import os
import sys
from tqdm import tqdm

# Add parent directory to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import generate_response
from prompts.synthesis_prompts import PROMPT_TEMPLATE

# Configuration
# Adjust path to point to the correct location relative to post_training/scripts/
DATA_PATH = "postloandialogueseriesmodeling/dataset/src_data.csv"
OUTPUT_PATH = "post_training/generated_trajectories.jsonl"
MAX_SAMPLES = 10  # Start with a small batch for testing

def parse_dialogue(full_dialogue):
    """
    Parse "Speaker: Content" format into a list of turns.
    """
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

def process_case(case_row):
    """
    Process a single case to generate trajectories.
    """
    full_dialogue = case_row.get('full_dialogue', '')
    turns = parse_dialogue(full_dialogue)
    
    trajectories = []
    context = []
    
    for i in range(len(turns)):
        turn = turns[i]
        speaker = turn['speaker']
        content = turn['content']
        
        # We look for User -> Collector transitions
        if speaker == "用户" and i + 1 < len(turns):
            next_turn = turns[i+1]
            if next_turn['speaker'] == "催收坐席":
                # Found a pair: User Input -> Agent Reply
                user_input = content
                agent_reply = next_turn['content']
                
                # Build prompt
                context_turns = context[-5:]
                context_str = "\n".join([f"{t['speaker']}: {t['content']}" for t in context_turns])
                
                prompt = PROMPT_TEMPLATE.format(
                    context=context_str,
                    user_input=user_input,
                    agent_reply=agent_reply
                )
                
                # Generate trajectory
                try:
                    response = generate_response(prompt)
                    
                    if response and "<observation>" in response:
                        trajectories.append({
                            "case_no": case_row.get('case_no', 'unknown'),
                            "turn_index": i,
                            "context": context_str,
                            "user_input": user_input,
                            "agent_reply": agent_reply,
                            "trajectory": response
                        })
                except Exception as e:
                    print(f"Error generating: {e}")
        
        context.append(turn)
        
    return trajectories

def main():
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        abs_path = os.path.abspath(DATA_PATH)
        if not os.path.exists(abs_path):
             print(f"Error: Data file not found at {DATA_PATH} or {abs_path}")
             return

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} records.")
    
    all_trajectories = []
    
    print(f"Processing first {MAX_SAMPLES} cases...")
    for idx, row in tqdm(df.head(MAX_SAMPLES).iterrows(), total=MAX_SAMPLES):
        trajectories = process_case(row)
        all_trajectories.extend(trajectories)
        
    print(f"Saving {len(all_trajectories)} trajectories to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for t in all_trajectories:
            f.write(json.dumps(t, ensure_ascii=False) + '\n')
            
    print("Done!")

if __name__ == "__main__":
    main()
