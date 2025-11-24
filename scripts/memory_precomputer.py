import pandas as pd
import json
import os
import sys
from tqdm import tqdm

# Add parent directory to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import generate_response, get_raw_data_path, get_output_path
from prompts.memory_prompts import MEMORY_CONSTRUCTION_PROMPT

# Configuration
DATA_PATH = get_raw_data_path()
OUTPUT_PATH = get_output_path("memory_snapshots.jsonl")
MAX_SAMPLES = 50 # Limit for testing, LLM is slower

class UserMemory:
    def __init__(self, row_data, dialogue_text):
        self.raw_data = row_data
        self.dialogue_text = dialogue_text
        self.memory_state = self._generate_memory_with_llm()

    def _generate_memory_with_llm(self):
        # Prepare Metadata String
        metadata_str = "\n".join([f"{k}: {v}" for k, v in self.raw_data.items() if pd.notna(v)])
        
        # Prepare Context (First few lines to identify user)
        if isinstance(self.dialogue_text, str):
            context_lines = self.dialogue_text.split('\n')[:5]
            context_str = "\n".join(context_lines)
        else:
            context_str = ""
        
        prompt = MEMORY_CONSTRUCTION_PROMPT.format(
            metadata=metadata_str,
            context=context_str
        )
        
        try:
            response = generate_response(prompt, temperature=0.0)
            # Clean up potential markdown
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            
            return json.loads(response)
        except Exception as e:
            print(f"Error generating memory for case {self.raw_data.get('case_no')}: {e}")
            # Fallback to simple structure if LLM fails
            return {
                "profile": {"name": "Unknown", "risk_level": "Unknown"},
                "debt": {"total_due": self.raw_data.get('new_coll_prcp_amt', 0)},
                "history": []
            }

    def to_dict(self):
        return self.memory_state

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

def main():
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} records. Starting LLM-based pre-computation (Max {MAX_SAMPLES})...")
    
    snapshots = []
    
    for idx, row in tqdm(df.head(MAX_SAMPLES).iterrows(), total=MAX_SAMPLES):
        full_dialogue = row.get('full_dialogue', '')
        turns = parse_dialogue(full_dialogue)
        
        # 1. Generate Initial Memory using LLM
        # This represents the state BEFORE the conversation starts
        memory = UserMemory(row, full_dialogue)
        
        # 2. Generate Snapshots for each Agent Turn
        context_buffer = []
        for i, turn in enumerate(turns):
            speaker = turn['speaker']
            content = turn['content']
            
            if speaker == "催收坐席":
                snapshot = {
                    "case_no": row.get('case_no'),
                    "turn_index": i,
                    "memory_state": memory.to_dict(), # Currently static for the session
                    "context_log": list(context_buffer)
                }
                snapshots.append(snapshot)
            
            # Future: Implement turn-by-turn memory update here
            # memory.update(content) 
            
            context_buffer.append(turn)
    
    print(f"Generated {len(snapshots)} snapshots.")
    print(f"Saving to {OUTPUT_PATH}...")
    
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for s in snapshots:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')
            
    print("Done!")

if __name__ == "__main__":
    main()
