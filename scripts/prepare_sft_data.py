import json
import os
import sys

# Configuration
INPUT_PATH = "../filtered_trajectories.jsonl"
OUTPUT_PATH = "../sft_train_data.json"

SYSTEM_PROMPT = """你是一位专业的催收专家。你的任务是分析对话上下文，使用可用工具观察必要信息，制定策略决策，然后生成合适的回复。
你必须在最终回复之前，以 XML 格式输出你的内部思考过程和工具调用。
格式要求：
<observation>
  <thought>...</thought>
  <call_tool name="...">...</call_tool>
  <tool_output>...</tool_output>
</observation>
<decision>
  <thought>...</thought>
  <strategy>...</strategy>
  <intent>...</intent>
</decision>
<utterance>
...
</utterance>"""

def convert_to_sharegpt(record):
    """
    Convert a single trajectory record to ShareGPT format.
    """
    # Construct the user message
    # We combine Context and User Input to form the prompt
    user_content = f"Context:\n{record['context']}\n\nUser Input:\n{record['user_input']}"
    
    # The assistant message is the full trajectory
    assistant_content = record['trajectory']
    
    return {
        "conversations": [
            {
                "from": "system",
                "value": SYSTEM_PROMPT
            },
            {
                "from": "user",
                "value": user_content
            },
            {
                "from": "assistant",
                "value": assistant_content
            }
        ]
    }

def main():
    print(f"Loading filtered trajectories from {INPUT_PATH}...")
    if not os.path.exists(INPUT_PATH):
        print(f"Error: Input file {INPUT_PATH} not found.")
        return

    records = []
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    
    print(f"Loaded {len(records)} records. Converting to ShareGPT format...")
    
    sft_data = []
    for record in records:
        sft_data.append(convert_to_sharegpt(record))
        
    print(f"Converted {len(sft_data)} samples.")
    
    print(f"Saving to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(sft_data, f, ensure_ascii=False, indent=2)
            
    print("Done! This file is ready for LLaMA-Factory training.")

if __name__ == "__main__":
    main()
