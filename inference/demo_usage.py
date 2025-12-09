import sys
import os
import json

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from inference.agent_tools import AgentTools
from utils import get_output_path

def main():
    # 1. Load Real Data
    # Load one case's memory from snapshots
    memory_path = get_output_path("memory_snapshots.jsonl")
    strategies_path = get_output_path("extracted_strategies_test.jsonl")
    
    print("Loading data...")
    
    # Pick a random case's memory (Turn 0)
    sample_triples = []
    if os.path.exists(memory_path):
        with open(memory_path, 'r', encoding='utf-8') as f:
            for line in f:
                snap = json.loads(line)
                if snap['turn_index'] == 0:
                    sample_triples = snap['memory_state']
                    print(f"Loaded memory for Case {snap['case_no']}")
                    break
    else:
        print("Memory file not found, using dummy data.")
        sample_triples = [
            ["用户", "姓名", "张三"],
            ["用户", "欠款金额", "5000元"],
            ["用户", "还款意愿", "低"],
            ["5000元", "逾期时长", "30天"]
        ]

    # 2. Initialize Tools
    print("Initializing AgentTools (Loading Models)...")
    tools = AgentTools(memory_triples=sample_triples, strategies_path=strategies_path)
    
    # 3. Test lookup_profile
    print("\n--- Test: lookup_profile ---")
    query_profile = "用户欠了多少钱？"
    print(f"Query: {query_profile}")
    result_profile = tools.lookup_profile(query_profile)
    print(f"Result:\n{result_profile}")
    
    # 4. Test check_policy
    print("\n--- Test: check_policy ---")
    query_policy = "用户说他没钱还，怎么办？"
    print(f"Query: {query_policy}")
    result_policy = tools.check_policy(query_policy)
    print(f"Result:\n{result_policy}")

if __name__ == "__main__":
    main()
