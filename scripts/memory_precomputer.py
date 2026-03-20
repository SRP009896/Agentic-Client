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
MAX_SAMPLES = int(os.getenv("MAX_SAMPLES", -1)) # Limit for testing, LLM is slower

class UserMemory:
    def __init__(self, row_data, previous_memory, current_dialogue):
        self.raw_data = row_data
        self.previous_memory = previous_memory
        self.current_dialogue = current_dialogue
        self.memory_state = self._generate_memory_with_llm()

    def _generate_memory_with_llm(self):
        # Prepare Metadata String
        metadata_str = "\\n".join([f"{k}: {v}" for k, v in self.raw_data.items() if pd.notna(v) and k != 'full_dialogue'])
        
        # Prepare Previous Memory
        prev_mem_str = "None"
        if self.previous_memory:
            prev_mem_str = json.dumps(self.previous_memory, ensure_ascii=False, indent=2)
            
        # Current Dialogue Session
        curr_dialogue_str = self.current_dialogue if isinstance(self.current_dialogue, str) else ""
        
        prompt = MEMORY_CONSTRUCTION_PROMPT.format(
            metadata=metadata_str,
            previous_memory=prev_mem_str,
            current_dialogue=curr_dialogue_str
        )
        
        try:
            response = generate_response(prompt, temperature=0.0)
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            
            parsed = json.loads(response)
            
            # Ensure proper structure
            return {
                "factual": parsed.get("factual", []),
                "episodic": parsed.get("episodic", []),
                "working": parsed.get("working", [])
            }
        except Exception as e:
            print(f"Error generating memory for case {self.raw_data.get('case_no')}: {e}")
            # Fallback structure
            if self.previous_memory:
                return self.previous_memory
            else:
                return {
                    "factual": [f"用户 当前欠款余额 {self.raw_data.get('new_coll_prcp_amt', '0')}"],
                    "episodic": ["记忆提取失败，使用兜底状态"],
                    "working": ["记忆提取失败，工作记忆未知"]
                }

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
                
            # Ongoing core memory state for this specific user/case
            current_memory_state = None
            
            # Iterate through each dialogue in the case (Chronological Order)
            for idx, row in group.iterrows():
                full_dialogue = row.get('full_dialogue', '')
                turns = parse_dialogue(full_dialogue)
                
                # --- NEW LOGIC: Evolution ---
                # The input to memory generation is the PREVIOUS state + CURRENT dialog
                call_date = row.get('call_start_time', 'Unknown Date')
                
                # Format current session
                current_session_text = f"=== Session ({call_date}) ===\\n{full_dialogue}"
                
                # Generate new Memory Snapshot
                memory_obj = UserMemory(row, current_memory_state, current_session_text)
                new_memory_state = memory_obj.memory_state
                
                # Generate Snapshots for each Agent Turn in the CURRENT dialogue
                # Note: They will all share the *updated* memory state.
                # In strict RL rollout, memory updates per *turn*, but for SFT 
                # offline data, updating per *session* is acceptable (and much faster).
                context_buffer = []
                for i, turn in enumerate(turns):
                    speaker = turn['speaker']
                    
                    if speaker == "坐席":
                        snapshot = {
                            "case_no": str(case_no),
                            "record_no": str(row.get('record_no')),
                            "turn_index": i,
                            "memory_state": new_memory_state, # Use the freshly updated 3-part memory
                            "context_log": list(context_buffer) # This is the current conversation so far
                        }
                        f.write(json.dumps(snapshot, ensure_ascii=False) + '\\n')
                
                    context_buffer.append(turn)
                
                # Roll memory forward to the next session
                current_memory_state = new_memory_state
                f.flush()
            
            processed_count += 1

    
    print(f"Done! Saved snapshots to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
