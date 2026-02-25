"""
Real Rollout Trajectory Synthesis.

Replaces the old mock-based synthesize_data.py with real retrieval rollouts.

Pipeline:
1. Teacher Model generates observation (thought + tool call decisions)
2. Real tool execution (lookup_profile for Factual Memory, check_policy for Experiential Memory)
3. Teacher Model generates decision based on real tool_output
4. Utterance = Ground Truth reply
5. Repeat N times with high temperature for diversity
"""

import pandas as pd
import json
import os
import sys
import re
import pickle
import numpy as np
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import generate_response, get_data_path, get_output_path
from prompts.rollout_prompts import (
    OBSERVATION_PROMPT, DECISION_PROMPT, DECISION_DIRECT_PROMPT, TOOL_DEFINITIONS
)
from prompts.quality_prompts import TURN_QUALITY_PROMPT

# ──────────────────── Configuration ────────────────────
# Teacher Model (used for trajectory generation)
TEACHER_MODEL_NAME = os.getenv("MODEL_NAME", "DeepSeek-V3.2")

# Gatekeeper Model (used for turn quality check)
SMALL_MODEL_API_KEY = os.getenv("SMALL_MODEL_API_KEY", "sk-7CSWe-Fy2uQkk4M0jilFdQ")
SMALL_MODEL_API_BASE = os.getenv("SMALL_MODEL_API_BASE", "http://deepseek.llm.ctripcorp.com")
SMALL_MODEL_NAME = os.getenv("SMALL_MODEL_NAME", "qwen2.5-7b-instruct")

# Data paths
DATA_PATH = get_data_path(os.getenv("PROCESSED_DATA_PATH", "postloandialogueseriesmodeling/dataset/src_data.csv"))
OUTPUT_PATH = get_output_path("rollout_candidates.jsonl")

# Rollout parameters
NUM_SAMPLES_PER_TURN = int(os.getenv("NUM_SAMPLES_PER_TURN", 3))  # N trajectories per turn
SAMPLING_TEMPERATURE = float(os.getenv("SAMPLING_TEMPERATURE", 0.8))
MAX_CASES = int(os.getenv("MAX_CASES", -1))  # -1 = all

# Memory DB paths (built by inference/build_vector_db.py)
MEMORY_DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'inference', 'data', 'memory_db.pkl')
STRATEGY_DB_DIR = os.path.join(os.path.dirname(__file__), '..', 'inference', 'data')


# ──────────────────── Tool Execution ────────────────────
class RolloutToolExecutor:
    """
    Lightweight tool executor for rollout trajectory generation.
    Uses the same data as AgentTools but without loading the embedding model
    for every single call — instead we batch-load everything at init.
    """
    def __init__(self):
        self.memory_data = {}  # {(case_no, record_no): {"triples": [...], "embeddings": np.array}}
        self.strategies = []
        self.strategy_index = None
        self.embedder = None  # Lazy load
        
        self._load_memory_db()
        self._load_strategy_db()
    
    def _load_memory_db(self):
        if os.path.exists(MEMORY_DB_PATH):
            print(f"Loading Memory DB from {MEMORY_DB_PATH}...")
            with open(MEMORY_DB_PATH, 'rb') as f:
                self.memory_data = pickle.load(f)
            print(f"Loaded {len(self.memory_data)} case memories.")
        else:
            print(f"Warning: Memory DB not found at {MEMORY_DB_PATH}")
    
    def _load_strategy_db(self):
        idx_path = os.path.join(STRATEGY_DB_DIR, 'strategy.faiss')
        meta_path = os.path.join(STRATEGY_DB_DIR, 'strategy_meta.pkl')
        
        if os.path.exists(idx_path) and os.path.exists(meta_path):
            import faiss
            print(f"Loading Strategy DB from {STRATEGY_DB_DIR}...")
            self.strategy_index = faiss.read_index(idx_path)
            with open(meta_path, 'rb') as f:
                self.strategies = pickle.load(f)
            print(f"Loaded {len(self.strategies)} strategies.")
        else:
            print(f"Warning: Strategy DB not found in {STRATEGY_DB_DIR}")
    
    def _get_embedder(self):
        """Lazy load the embedding model only when needed."""
        if self.embedder is None:
            from inference.agent_tools import EmbeddingModel
            self.embedder = EmbeddingModel()
        return self.embedder
    
    def lookup_profile(self, query: str, case_no: str, record_no: str) -> str:
        """Execute real Factual Memory search."""
        key = (str(case_no), str(record_no))
        case_data = self.memory_data.get(key)
        
        if not case_data:
            return "No information found in Factual Memory (user profile not loaded)."
        
        triples = case_data['triples']
        embeddings = case_data['embeddings']
        
        if not triples or embeddings is None or len(embeddings) == 0:
            return "No information found in Factual Memory."
        
        # Build temporary FAISS index for this case
        import faiss
        embedder = self._get_embedder()
        
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        
        # Search
        query_vec = embedder.encode([query])
        top_k = min(3, len(triples))
        scores, indices = index.search(query_vec, top_k)
        
        hits = []
        hit_nodes = set()
        
        for i, idx in enumerate(indices[0]):
            if idx == -1 or scores[0][i] < 0.3:
                continue
            triple = triples[idx]
            hits.append(triple)
            hit_nodes.add(triple[0])
            hit_nodes.add(triple[2])
        
        if not hits:
            return "No relevant information found in Factual Memory."
        
        # Simple subgraph expansion (1-hop from hit nodes)
        import networkx as nx
        graph = nx.MultiDiGraph()
        for t in triples:
            if len(t) == 3:
                graph.add_edge(t[0], t[2], relation=t[1])
        
        expanded = []
        for node in hit_nodes:
            if node in graph:
                for neighbor, edge_data in graph[node].items():
                    for k, attr in edge_data.items():
                        rel = attr.get('relation', 'related_to')
                        t = [node, rel, neighbor]
                        if t not in hits and t not in expanded:
                            expanded.append(t)
        
        final = hits + expanded[:2]
        return "\n".join([f"- {t[0]} {t[1]} {t[2]}" for t in final])
    
    def check_policy(self, query: str) -> str:
        """Execute real Experiential Memory search."""
        if not self.strategies or self.strategy_index is None:
            return "No matching policy found in Experiential Memory (strategy library not loaded)."
        
        import faiss
        embedder = self._get_embedder()
        
        query_vec = embedder.encode([query])
        scores, indices = self.strategy_index.search(query_vec, 3)
        
        candidates = []
        for i, idx in enumerate(indices[0]):
            if idx == -1 or scores[0][i] < 0.3:
                continue
            candidates.append(self.strategies[idx])
        
        if not candidates:
            return "No matching policy found in Experiential Memory."
        
        # Format the best match
        best = candidates[0]
        result_parts = [f"Policy: {best.get('name', 'Unknown')}"]
        if best.get('action'):
            result_parts.append(f"Action: {best['action']}")
        if best.get('script_template'):
            result_parts.append(f"Template: {best['script_template']}")
        if best.get('trigger'):
            result_parts.append(f"Trigger: {best['trigger']}")
        
        return "\n".join(result_parts)
    
    def execute_tool(self, tool_name: str, args: dict, case_no: str, record_no: str) -> str:
        """Execute a tool call and return real output."""
        query = args.get("query", "")
        
        if tool_name == "lookup_profile":
            return self.lookup_profile(query, case_no, record_no)
        elif tool_name == "check_policy":
            return self.check_policy(query)
        else:
            return f"Unknown tool: {tool_name}"


# ──────────────────── Dialogue Parsing ────────────────────
def parse_dialogue(full_dialogue):
    """Parse 'Speaker: Content' format into a list of turns."""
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
        return True  # Default keep on error


# ──────────────────── Observation Parsing ────────────────────
def parse_observation(observation_text):
    """
    Parse the Teacher's observation output to extract:
    - thought text
    - list of tool calls [{name, args}]
    - whether it's a direct (no-tool) path
    """
    thought_match = re.search(r'<thought>(.*?)</thought>', observation_text, re.DOTALL)
    thought_text = thought_match.group(1).strip() if thought_match else ""
    
    # Extract all tool calls
    tool_calls = []
    call_pattern = re.finditer(
        r'<call_tool\s+name="(\w+)">(.*?)</call_tool>',
        observation_text, re.DOTALL
    )
    for match in call_pattern:
        tool_name = match.group(1)
        args_str = match.group(2).strip()
        try:
            args = json.loads(args_str)
        except json.JSONDecodeError:
            # Try to extract query from malformed JSON
            query_match = re.search(r'"query"\s*:\s*"([^"]*)"', args_str)
            if query_match:
                args = {"query": query_match.group(1)}
            else:
                args = {"query": args_str}
        tool_calls.append({"name": tool_name, "args": args})
    
    is_direct = len(tool_calls) == 0
    
    return {
        "thought": thought_text,
        "tool_calls": tool_calls,
        "is_direct": is_direct
    }


def determine_path_type(parsed_obs, tool_outputs):
    """Determine the trajectory path type based on tool calls and outputs."""
    if parsed_obs["is_direct"]:
        return "direct"
    
    tool_names = [tc["name"] for tc in parsed_obs["tool_calls"]]
    has_factual = "lookup_profile" in tool_names
    has_experiential = "check_policy" in tool_names
    
    # Check if any output indicates failure/empty
    has_fallback = False
    for output in tool_outputs:
        if any(kw in output.lower() for kw in ["no information", "no relevant", "no matching", "not loaded", "not found"]):
            has_fallback = True
            break
    
    if has_fallback:
        return "fallback"
    elif has_factual and has_experiential:
        return "both"
    elif has_factual:
        return "factual_only"
    elif has_experiential:
        return "experiential_only"
    else:
        return "direct"


# ──────────────────── Trajectory Assembly ────────────────────
def build_observation_with_outputs(parsed_obs, tool_outputs):
    """
    Build the complete <observation> block with real tool outputs.
    """
    parts = [f"<observation>"]
    parts.append(f"  <thought>{parsed_obs['thought']}</thought>")
    
    for i, tc in enumerate(parsed_obs['tool_calls']):
        args_json = json.dumps(tc['args'], ensure_ascii=False)
        parts.append(f'  <call_tool name="{tc["name"]}">{args_json}</call_tool>')
        if i < len(tool_outputs):
            parts.append(f'  <tool_output>{tool_outputs[i]}</tool_output>')
    
    parts.append("</observation>")
    return "\n".join(parts)


def build_full_trajectory(observation_block, decision_block, utterance):
    """Assemble the complete trajectory."""
    return f"{observation_block}\n\n{decision_block}\n\n<utterance>\n{utterance}\n</utterance>"


# ──────────────────── Main Rollout Logic ────────────────────
def generate_single_rollout(context_str, user_input, agent_reply, case_no, record_no, tool_executor):
    """
    Generate a single rollout trajectory:
    1. Teacher generates observation (with tool call decisions)
    2. Execute real tools
    3. Teacher generates decision based on real tool_output
    4. Assemble trajectory with ground truth utterance
    """
    
    # Step 1: Generate Observation
    obs_prompt = OBSERVATION_PROMPT.format(
        context=context_str,
        user_input=user_input,
        agent_reply=agent_reply,
        tool_definitions=TOOL_DEFINITIONS
    )
    
    obs_response = generate_response(obs_prompt, temperature=SAMPLING_TEMPERATURE)
    if not obs_response or "<observation>" not in obs_response:
        return None
    
    # Clean: extract just the <observation> block
    obs_match = re.search(r'<observation>.*?</observation>', obs_response, re.DOTALL)
    if not obs_match:
        return None
    obs_raw = obs_match.group(0)
    
    # Parse observation
    parsed_obs = parse_observation(obs_raw)
    
    # Step 2: Execute real tools (if any)
    tool_outputs = []
    for tc in parsed_obs['tool_calls']:
        output = tool_executor.execute_tool(
            tc['name'], tc['args'], case_no, record_no
        )
        tool_outputs.append(output)
    
    # Determine path type
    path_type = determine_path_type(parsed_obs, tool_outputs)
    
    # Step 3: Generate Decision
    if parsed_obs['is_direct']:
        # Direct path: no tool calls
        decision_prompt = DECISION_DIRECT_PROMPT.format(
            context=context_str,
            user_input=user_input,
            agent_reply=agent_reply,
            no_tool_reason=parsed_obs['thought']
        )
        observation_block = f"<observation>\n  <thought>{parsed_obs['thought']}</thought>\n</observation>"
    else:
        # Tool path: build observation with real outputs, then generate decision
        observation_block = build_observation_with_outputs(parsed_obs, tool_outputs)
        decision_prompt = DECISION_PROMPT.format(
            context=context_str,
            user_input=user_input,
            agent_reply=agent_reply,
            observation_block=observation_block
        )
    
    decision_response = generate_response(decision_prompt, temperature=SAMPLING_TEMPERATURE)
    if not decision_response:
        return None
    
    # Extract <decision> block
    decision_match = re.search(r'<decision>.*?</decision>', decision_response, re.DOTALL)
    if not decision_match:
        return None
    decision_block = decision_match.group(0)
    
    # Step 4: Assemble full trajectory
    trajectory = build_full_trajectory(observation_block, decision_block, agent_reply)
    
    return {
        "trajectory": trajectory,
        "path_type": path_type,
        "tool_calls": [{"name": tc["name"], "query": tc["args"].get("query", "")} for tc in parsed_obs['tool_calls']],
        "tool_outputs_raw": tool_outputs,
        "observation_thought": parsed_obs['thought'],
    }


def process_case(case_row, tool_executor):
    """Process a single case row, generating rollout trajectories for valid turns."""
    full_dialogue = case_row.get('full_dialogue', '')
    turns = parse_dialogue(full_dialogue)
    case_no = str(case_row.get('case_no', 'unknown'))
    record_no = str(case_row.get('record_no', ''))
    
    all_candidates = []
    context = []
    
    for i in range(len(turns)):
        turn = turns[i]
        speaker = turn['speaker']
        content = turn['content']
        
        # Look for User → Agent transitions
        if speaker == "用户" and i + 1 < len(turns):
            next_turn = turns[i + 1]
            if next_turn['speaker'] == "坐席":
                user_input = content
                agent_reply = next_turn['content']
                
                # Build context string (last 5 turns)
                context_turns = context[-5:]
                context_str = "\n".join([f"{t['speaker']}: {t['content']}" for t in context_turns])
                
                # Gatekeeper check
                if not check_turn_quality(context_str, agent_reply):
                    context.append(turn)
                    continue
                
                # Generate N rollout candidates
                for sample_i in range(NUM_SAMPLES_PER_TURN):
                    try:
                        result = generate_single_rollout(
                            context_str, user_input, agent_reply,
                            case_no, record_no, tool_executor
                        )
                        if result:
                            candidate = {
                                "case_no": case_no,
                                "record_no": record_no,
                                "turn_index": i,
                                "sample_index": sample_i,
                                "context": context_str,
                                "user_input": user_input,
                                "agent_reply": agent_reply,
                                **result
                            }
                            all_candidates.append(candidate)
                    except Exception as e:
                        print(f"Error in rollout (case={case_no}, turn={i}, sample={sample_i}): {e}")
        
        context.append(turn)
    
    return all_candidates


def main():
    print("=" * 60)
    print("Real Rollout Trajectory Synthesis")
    print("=" * 60)
    
    # Load data
    print(f"\nLoading data from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        return
    
    df = pd.read_csv(DATA_PATH)
    if MAX_CASES > 0:
        df = df.head(MAX_CASES)
    print(f"Loaded {len(df)} records.")
    
    # Initialize tool executor
    print("\nInitializing Tool Executor...")
    tool_executor = RolloutToolExecutor()
    
    # Process cases
    print(f"\nStarting rollout (N={NUM_SAMPLES_PER_TURN}, temp={SAMPLING_TEMPERATURE})...")
    print(f"Output: {OUTPUT_PATH}")
    
    total_candidates = 0
    path_type_counts = {}
    
    with open(OUTPUT_PATH, 'a', encoding='utf-8') as f:
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            candidates = process_case(row, tool_executor)
            for c in candidates:
                f.write(json.dumps(c, ensure_ascii=False) + '\n')
                f.flush()
                
                # Track statistics
                pt = c.get('path_type', 'unknown')
                path_type_counts[pt] = path_type_counts.get(pt, 0) + 1
                total_candidates += 1
    
    print(f"\n{'=' * 60}")
    print(f"Done! Generated {total_candidates} candidate trajectories.")
    print(f"Saved to {OUTPUT_PATH}")
    print(f"\nPath Type Distribution:")
    for pt, count in sorted(path_type_counts.items()):
        print(f"  {pt}: {count} ({count/max(total_candidates,1)*100:.1f}%)")


if __name__ == "__main__":
    main()
