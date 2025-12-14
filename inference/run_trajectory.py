import os
import sys
import json
from dotenv import load_dotenv

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from inference.inference_engine import InferenceEngine
from inference.agent_tools import AgentTools
from scripts.prepare_sft_data import SYSTEM_PROMPT

# Load Env
load_dotenv()
<<<<<<< HEAD
MODEL_PATH = os.getenv("SFT_MODEL_PATH", "output/v0-20251207-225342/checkpoint-1999")
BASE_MODEL_PATH = os.getenv("BASE_MODEL_PATH", "")
=======
MODEL_PATH = os.getenv("SFT_MODEL_PATH", "output/v2-20251209-112535/checkpoint-1500")
BASE_MODEL_PATH = os.getenv("BASE_MODEL_PATH", "/data/cf-model-gps-share/sunrp/pretrain_model/Qwen2.5-7B-Instruct/")
>>>>>>> acbea8890c403492f8dec0826155d4af2378ec30

def main():
    print("Initializing Inference Engine...")
    tools = AgentTools()
    engine = InferenceEngine(MODEL_PATH, tools, base_model_path=BASE_MODEL_PATH)
    
    # 1. Setup Context
    # Example: A user asking about debt details, triggering a profile lookup or policy check.
<<<<<<< HEAD
    case_no = "C12345" # Dummy case
    record_no = "R001"
=======
    case_no = "CN2503100002012125273759031" # Dummy case
    record_no = "04347441391824607604"
>>>>>>> acbea8890c403492f8dec0826155d4af2378ec30
    
    # Load memory for this case (if available, otherwise empty)
    engine.tools.load_case_memory(case_no, record_no)
    
    # Construct History
    # We simulate a conversation where the user just said something challenging.
    history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "喂，哪位？"},
        {"role": "assistant", "content": "<utterance>您好，我是信贷中心的，关于您之前的借款，想跟您核实一下情况。</utterance>"},
        {"role": "user", "content": "你们怎么天天打？我都说了我现在没钱，过两天再说行不行？"}
    ]
    
    print("\n--- Context ---")
    for msg in history:
        print(f"[{msg['role']}]: {msg['content']}")
        
    # Set Engine History
    engine.history = history
    
    print("\n--- Generating Trajectory ---")
    # Run Inference
    final_utterance = engine.run_turn()
    
    print("\n--- Result ---")
    # Print the last message which contains the full thought chain + tool output + utterance
    full_generation = engine.history[-1]["content"]
    print(full_generation)

if __name__ == "__main__":
    main()
