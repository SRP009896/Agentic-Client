import streamlit as st
import pandas as pd
import json
import os
import re
import random
from utils import get_output_path

# Page Config
st.set_page_config(page_title="Trajectory Visualizer", layout="wide")

# Path to data
DATA_PATH = get_output_path('generated_trajectories.jsonl')

def load_data():
    data = []
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return data 

def format_xml(text):
    """
    Robustly format XML-like string with indentation.
    Does not require valid XML.
    """
    if not text:
        return ""
        
    # Split by tags
    tokens = re.split(r'(<[^>]+>)', text)
    
    formatted_lines = []
    indent_level = 0
    indent_str = "    " # 4 spaces
    
    for token in tokens:
        token = token.strip()
        if not token:
            continue
            
        # Check if it's a tag
        if token.startswith('<') and token.endswith('>'):
            # Closing tag
            if token.startswith('</'):
                indent_level = max(0, indent_level - 1)
                formatted_lines.append(f"{indent_str * indent_level}{token}")
            # Self-closing tag or special (like <?xml ... ?> or <br/>)
            elif token.endswith('/>') or token.startswith('<?') or token.startswith('<!'):
                formatted_lines.append(f"{indent_str * indent_level}{token}")
            # Opening tag
            else:
                formatted_lines.append(f"{indent_str * indent_level}{token}")
                # Check if it's not a void tag (heuristic)
                # For our specific use case (observation, thought, plan, decision), they always have content.
                # So we always indent.
                indent_level += 1
        else:
            # Content
            formatted_lines.append(f"{indent_str * indent_level}{token}")
            
    return "\n".join(formatted_lines)

def main():
    st.title("🔍 Trajectory Visualizer")
    
    # Load Data
    data = load_data()
    st.sidebar.header("Controls")
    st.sidebar.text(f"Total Loaded: {len(data)}")
    
    if not data:
        st.warning(f"No data found at {DATA_PATH}")
        return

    # Sampling Logic
    if 'sample_indices' not in st.session_state:
        st.session_state.sample_indices = list(range(min(100, len(data))))
        
    sample_size = st.sidebar.number_input("Sample Size", min_value=1, max_value=len(data), value=min(10, len(data)))
    
    if st.sidebar.button("🎲 Random Sample"):
        st.session_state.sample_indices = random.sample(range(len(data)), sample_size)
    
    # Display
    for i in st.session_state.sample_indices:
        item = data[i]
        
        with st.container():
            st.markdown(f"### Case {item.get('case_no', '?')} - Turn {item.get('turn_index', '?')}")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown("**User Input**")
                st.info(item.get('user_input', ''))
                
                st.markdown("**Agent Reply (Ground Truth)**")
                st.markdown(f"> {item.get('agent_reply', '')}")
                
                with st.expander("Full Context"):
                    st.text(item.get('context', ''))
            
            with col2:
                st.markdown("**Generated Trajectory**")
                traj = item.get('trajectory', '')
                formatted_traj = format_xml(traj)
                st.code(formatted_traj, language="xml")
                
            st.divider()

if __name__ == "__main__":
    main()
