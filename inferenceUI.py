import streamlit as st
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '5,6,7'
import json
import sys
from dotenv import load_dotenv

# Add parent directory to path
sys.path.append(os.path.dirname(__file__))

from inference.inference_engine import InferenceEngine
from inference.agent_tools import AgentTools
from utils import get_output_path

# Load Env
load_dotenv()
DEFAULT_MODEL_PATH = os.getenv("SFT_MODEL_PATH", "output/v4-20251209-171329/checkpoint-2000")
DEFAULT_BASE_MODEL_PATH = os.getenv("BASE_MODEL_PATH", "")
MEMORY_PATH = "memory_snapshots_parquet1.jsonl"

st.set_page_config(page_title="Agent Inference Debugger", layout="wide")

@st.cache_resource
def load_engine(model_path, base_model_path=None):
    """Load Engine and Tools once."""
    print(f"Initializing Engine with model: {model_path}")
    # Initialize Tools (Global Strategy DB loaded once)
    tools = AgentTools() 
    # Initialize Engine
    engine = InferenceEngine(model_path, tools, base_model_path=base_model_path)
    return engine

def load_cases():
    """Load available cases from memory snapshots."""
    cases = []
    mem_path = MEMORY_PATH
    if os.path.exists(mem_path):
        with open(mem_path, 'r', encoding='utf-8') as f:
            seen = set()
            for line in f:
                try:
                    snap = json.loads(line)
                    # Use (case_no, record_no) as unique identifier
                    key = (str(snap['case_no']), str(snap['record_no']))
                    if key not in seen:
                        cases.append(key)
                        seen.add(key)
                except:
                    pass
    return sorted(list(cases))

def main():
    st.title("🤖 Agent Inference Debugger")

    # Sidebar: Configuration
    with st.sidebar:
        st.header("Configuration")
        model_path = st.text_input("Model Path (LoRA Adapter)", value=DEFAULT_MODEL_PATH)
        base_model_path = st.text_input("Base Model Path (Required for LoRA)", value=DEFAULT_BASE_MODEL_PATH)
        
        if st.button("Load/Reload Model"):
            st.cache_resource.clear()
            st.success("Cache cleared. Model will reload on next action.")

        st.divider()
        
        st.header("Case Selection")
        cases = load_cases()
        if not cases:
            st.warning(f"No cases found in {mem_path}")
            return

        selected_case = st.selectbox("Select Case (CaseNo, RecordNo)", cases, format_func=lambda x: f"Case {x[0]} - Rec {x[1]}")
        
        if st.button("Reset Session"):
            st.session_state.messages = []
            st.session_state.engine = load_engine(model_path, base_model_path)
            st.session_state.engine.reset_session(selected_case[0], selected_case[1])
            st.success(f"Session reset for Case {selected_case[0]}")

    # Initialize Session State
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "engine" not in st.session_state:
        # Initial load
        st.session_state.engine = load_engine(model_path, base_model_path)
        # Auto-reset to first case
        if cases:
            st.session_state.engine.reset_session(cases[0][0], cases[0][1])

    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            # If it's an assistant message containing XML, try to render it nicely
            content = msg["content"]
            if "<thought>" in content:
                # Split thought/tool/utterance for display
                # This is a simple heuristic visualization
                with st.expander("Agent Thought Process", expanded=False):
                    st.code(content, language="xml")
                
                # Try to extract just the utterance for the main bubble
                import re
                utterance_match = re.search(r"<utterance>(.*?)</utterance>", content, re.DOTALL)
                if utterance_match:
                    st.markdown(utterance_match.group(1))
                else:
                    st.markdown("*(Processing...)*")
            else:
                st.markdown(content)

    # Chat Input
    if prompt := st.chat_input("Type your message..."):
        # Add User Message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate Response
        with st.chat_message("assistant"):
            with st.spinner("Agent is thinking..."):
                try:
                    # The engine handles the loop and returns the final utterance
                    # But we want to see the full trace (Thought + Tool + Utterance)
                    # So we might need to modify engine.chat to return the full log or just access history
                    
                    # Let's use the engine's history to get the full raw content
                    # engine.chat returns just the utterance, but updates its internal history
                    response_utterance = st.session_state.engine.chat(prompt)
                    
                    # Get the full raw content of the last turn (which contains thoughts)
                    last_turn_raw = st.session_state.engine.history[-1]["content"]
                    
                    # Save full raw content to session state for rendering
                    st.session_state.messages.append({"role": "assistant", "content": last_turn_raw})
                    
                    # Render immediately
                    with st.expander("Agent Thought Process", expanded=True):
                        st.code(last_turn_raw, language="xml")
                    st.markdown(response_utterance)
                    
                except Exception as e:
                    st.error(f"Error: {e}")

if __name__ == "__main__":
    main()
