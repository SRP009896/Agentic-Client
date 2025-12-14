import json
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils import get_output_path

# Configuration
INPUT_PATH = get_output_path("generated_trajectories.jsonl")
OUTPUT_PATH = get_output_path("sft_train_data.json")

TOOL_DEFINITIONS = """
Available Tools:
1. lookup_profile(query: str): 检索用户的个人知识图谱 (PKG)。支持查询静态属性、行为模式及历史交互事件。
2. check_policy(query: str): 查询催收策略。输入应为描述当前情况和需求的自然语言句子 (e.g. "用户失业，寻求共情施压话术")。该查询通常在复杂情况或中高冲突场景、高风险场景下触发使用。
"""

SYSTEM_PROMPT = f"""你是一位专业的催收专家。你的任务是分析对话上下文，使用可用工具观察必要信息，制定策略决策，然后生成合适的回复。
{TOOL_DEFINITIONS}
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

import re

def split_trajectory(trajectory):
    """
    Split trajectory into parts:
    1. Pre-tool (Thought + Call Tool)
    2. Tool Output
    3. Post-tool (Decision + Utterance)
    
    Returns: (pre_tool, tool_output, post_tool) or None if no tool call.
    """
    # Regex to capture the tool call block and the tool output block
    # We look for the boundary between </call_tool> and <tool_output>
    # Note: There might be whitespace/newlines between them
    pattern = r"(.*?</call_tool>)\s*(<tool_output>.*?</tool_output>)(.*)"
    match = re.search(pattern, trajectory, re.DOTALL)
    
    if match:
        return match.group(1).strip(), match.group(2).strip(), match.group(3).strip()
    return None

def convert_to_sharegpt(record):
    """
    Convert a single trajectory record to ShareGPT format (Multi-turn).
    """
    context = record['context']
    user_input = record['user_input']
    trajectory = record['trajectory']

    # 临时：删除掉数据合成中的一些小问题
    # 匹配删除 <!-- 模拟工具返回结果：核心信息 + 噪声信息 --> 的部分
    pattern = '<!-- 模拟工具返回结果：核心信息 + 噪声信息 -->'
<<<<<<< HEAD
    trajectory = re.sub(pattern, '', trajectory)
    
=======
    trajectory = trajectory.replace(pattern, '')
    
    if pattern in trajectory:
        pass
>>>>>>> acbea8890c403492f8dec0826155d4af2378ec30
    
    # Initial User Message
    user_content = f"Context:\n{context}\n\nUser Input:\n{user_input}"
    
    # Try to split
    split_parts = split_trajectory(trajectory)
    
    conversations = [
        {
            "from": "user",
            "value": user_content
        }
    ]
    
    if split_parts:
        pre_tool, tool_output, post_tool = split_parts
        
        # Turn 1: Assistant calls tool
        conversations.append({
            "from": "assistant",
            "value": pre_tool
        })
        
        # Turn 2: Tool returns output (Simulated as User)
        conversations.append({
            "from": "tool",
            "value": tool_output
        })
        
        # Turn 2: Assistant makes decision
        conversations.append({
            "from": "assistant",
            "value": post_tool
        })
    else:
        # No tool call, single turn
        conversations.append({
            "from": "assistant",
            "value": trajectory
        })
        
    return {
        "system": SYSTEM_PROMPT,
        "conversations": conversations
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
            
    print("Done! This file is ready for SWIFT training.")

if __name__ == "__main__":
    main()
