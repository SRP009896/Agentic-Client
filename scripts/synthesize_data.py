import pandas as pd
import json
import os
import sys
from tqdm import tqdm

# Add parent directory to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import random
from utils import generate_response, get_data_path, get_output_path
from prompts.synthesis_prompts import PROMPT_PERFECT, PROMPT_NOISY, PROMPT_FAILED
from prompts.quality_prompts import TURN_QUALITY_PROMPT

# SMALL_MODEL_API_KEY, SMALL_MODEL_API_BASE, SMALL_MODEL_NAME
SMALL_MODEL_API_KEY = os.getenv("SMALL_MODEL_API_KEY", "sk-7CSWe-Fy2uQkk4M0jilFdQ")
SMALL_MODEL_API_BASE = os.getenv("SMALL_MODEL_API_BASE", "http://deepseek.llm.ctripcorp.com")
SMALL_MODEL_NAME = os.getenv("SMALL_MODEL_NAME", "qwen2.5-7b-instruct")

# Configuration
DATA_PATH = get_data_path(os.getenv("PROCESSED_DATA_PATH", "postloandialogueseriesmodeling/dataset/src_data.csv"))
OUTPUT_PATH = get_output_path("generated_trajectories.jsonl")
MAX_SAMPLES = -1  # Start with a small batch for testing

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

def check_turn_quality(context_str, agent_reply):
    """Gatekeeper: Check if this turn is worth synthesizing."""
    prompt = TURN_QUALITY_PROMPT.format(context_str=context_str, agent_reply=agent_reply)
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
        return res_json.get('keep', False)
    except Exception:
        return True # Default keep on error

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
            if next_turn['speaker'] == "坐席":
                # Found a pair: User Input -> Agent Reply
                user_input = content
                agent_reply = next_turn['content']
                
                # Build context string``
                context_turns = context[-5:]
                context_str = "\n".join([f"{t['speaker']}: {t['content']}" for t in context_turns])
                
                # --- Gatekeeper Check ---
                if check_turn_quality(context_str, agent_reply):
                    # Randomly select prompt strategy
                    rand_val = random.random()
                    if rand_val < 0.7:
                        mode = 'perfect'
                        selected_prompt_template = PROMPT_PERFECT
                    elif rand_val < 0.9:
                        mode = 'noisy'
                        selected_prompt_template = PROMPT_NOISY
                    else:
                        mode = 'failed'
                        selected_prompt_template = PROMPT_FAILED

                    # Build prompt for Teacher Model
                    prompt = selected_prompt_template.format(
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
                                "trajectory": response,
                                "mode": mode
                            })
                    except Exception as e:
                        print(f"Error generating: {e}")
                else:
                    # print(f"Skipped low quality turn: {agent_reply[:20]}...")
                    pass
        
        context.append(turn)
        
    return trajectories

def main():
    print(f"Loading data from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} records.")
    
    print(f"Processing first {MAX_SAMPLES} cases...")
    
    # Open file for streaming write (append mode)
    with open(OUTPUT_PATH, 'a', encoding='utf-8') as f:
        for idx, row in tqdm(df.head(MAX_SAMPLES).iterrows(), total=MAX_SAMPLES):
            trajectories = process_case(row)
            for t in trajectories:
                f.write(json.dumps(t, ensure_ascii=False) + '\n')
                f.flush() # Ensure it's written to disk
        
    print(f"Done! Saved trajectories to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
