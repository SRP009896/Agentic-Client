import pandas as pd
import json
import os
import sys
from tqdm import tqdm

# Add parent directory to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import generate_response, get_data_path, get_output_path
from prompts.memory_prompts import MEMORY_CONSTRUCTION_PROMPT

# Configuration
DATA_PATH = get_data_path(os.getenv("PROCESSED_DATA_PATH", "postloandialogueseriesmodeling/dataset/src_data.csv"))
OUTPUT_PATH = get_output_path("memory_snapshots_parquet2.jsonl")
MAX_SAMPLES = -1 # Limit for testing, LLM is slower

class UserMemory:
    def __init__(self, row_data, dialogue_text):
        self.raw_data = row_data
        self.dialogue_text = dialogue_text
        self.memory_state = self._generate_memory_with_llm()

    def _generate_memory_with_llm(self):
        # Prepare Metadata String
        metadata_str = "\n".join([f"{k}: {v}" for k, v in self.raw_data.items() if pd.notna(v) and k != 'full_dialogue'])
        
        # Prepare Context (History of previous dialogues)
        if isinstance(self.dialogue_text, str):
            context_str = self.dialogue_text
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
            return [
                ["用户", "姓名", "未知"],
                ["用户", "风险等级", "未知"],
                ["用户", "当前欠款", str(self.raw_data.get('new_coll_prcp_amt', 0))]
            ]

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
    
    # Ensure call_start_time is datetime
    if 'call_start_time' in df.columns:
        df['call_start_time'] = pd.to_datetime(df['call_start_time'])
        # Sort by case_no and time
        df = df.sort_values(['case_no', 'call_start_time'])
    else:
        print("Warning: 'call_start_time' not found. Sorting by 'case_no' only (Order might be wrong).")
        df = df.sort_values(['case_no'])

    print(f"Loaded {len(df)} records. Grouping by case_no...")
    
    # Group by case_no
    grouped = df.groupby('case_no')
    
    # Open file for streaming write (append mode)
    # We process group by group
    
    processed_count = 0
    
    with open(OUTPUT_PATH, 'a', encoding='utf-8') as f:
        for case_no, group in tqdm(grouped):
            if MAX_SAMPLES > 0 and processed_count >= MAX_SAMPLES:
                break
                
            # History buffer for this case
            # We store the full text of previous dialogues
            history_dialogues = []
            
            # Iterate through each dialogue in the case (Chronological Order)
            for idx, row in group.iterrows():
                full_dialogue = row.get('full_dialogue', '')
                turns = parse_dialogue(full_dialogue)
                
                # --- CRITICAL FIX: Use History Context ---
                # The input to memory generation is the PAST history
                # We concatenate the last 3 dialogues to avoid context overflow
                # (User requested long context, but let's keep it safe for now, can increase K)
                K = 5
                
                # Format history with Date Headers
                history_text_parts = []
                for h_item in history_dialogues[-K:]:
                    h_date = h_item.get('date', 'Unknown Date')
                    h_content = h_item.get('content', '')
                    history_text_parts.append(f"=== Session ({h_date}) ===\n{h_content}")
                
                history_text = "\n\n".join(history_text_parts)
                
                # Generate Memory based on HISTORY + METADATA
                memory = UserMemory(row, history_text)
                
                # Generate Snapshots for each Agent Turn in the CURRENT dialogue
                context_buffer = []
                for i, turn in enumerate(turns):
                    speaker = turn['speaker']
                    
                    if speaker == "坐席":
                        snapshot = {
                            "case_no": str(case_no),
                            "record_no": str(row.get('record_no')),
                            "turn_index": i,
                            "memory_state": memory.to_dict(), # This memory is based on history
                            "context_log": list(context_buffer) # This is the current conversation so far
                        }
                        f.write(json.dumps(snapshot, ensure_ascii=False) + '\n')
                
                    context_buffer.append(turn)
                
                # After processing this dialogue, add it to history for the NEXT dialogue
                # Store as dict with metadata
                history_dialogues.append({
                    "date": str(row.get('call_start_time', 'Unknown')),
                    "content": full_dialogue
                })
                f.flush()
            
            processed_count += 1
    
    print(f"Done! Saved snapshots to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
