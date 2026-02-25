"""
Judge / Filter script for rollout trajectory candidates.

Reads rollout_candidates.jsonl, evaluates each trajectory with LLM judge,
and keeps the best trajectory per (case_no, turn_index) group.

Evaluation uses four dimensions:
- Tool Call Rationality
- Information Utilization
- Thought Coherence
- Utterance Alignment

Keeps trajectories with avg_score >= MIN_SCORE,
and for each sample picks the highest-scoring candidate.
"""

import json
import os
import sys
from collections import defaultdict
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils import generate_response, get_output_path
from prompts.evaluation_prompts import ROLLOUT_EVALUATION_PROMPT

# Configuration
INPUT_PATH = get_output_path("rollout_candidates.jsonl")
OUTPUT_PATH = get_output_path("rollout_judged.jsonl")
MIN_SCORE = float(os.getenv("MIN_JUDGE_SCORE", 3.5))  # Minimum avg score to keep


def evaluate_trajectory(record):
    """
    Call LLM to evaluate a single rollout trajectory record.
    Returns evaluation dict or None on failure.
    """
    prompt = ROLLOUT_EVALUATION_PROMPT.format(
        context=record['context'],
        user_input=record['user_input'],
        agent_reply=record['agent_reply'],
        path_type=record.get('path_type', 'unknown'),
        trajectory=record['trajectory']
    )
    
    try:
        response = generate_response(prompt, temperature=0.0)
        # Clean up code blocks if present
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
        
        eval_result = json.loads(response)
        
        # Ensure avg_score exists
        if 'avg_score' not in eval_result:
            scores = [
                eval_result.get('tool_call_rationality', 0),
                eval_result.get('info_utilization', 0),
                eval_result.get('thought_coherence', 0),
                eval_result.get('utterance_alignment', 0),
            ]
            eval_result['avg_score'] = sum(scores) / len(scores) if scores else 0
        
        return eval_result
    except Exception as e:
        print(f"Error evaluating trajectory: {e}")
        return None


def main():
    print("=" * 60)
    print("Rollout Trajectory Judge")
    print("=" * 60)
    
    if not os.path.exists(INPUT_PATH):
        print(f"Error: Input file {INPUT_PATH} not found.")
        return
    
    # Phase 1: Evaluate all candidates
    print(f"\nLoading candidates from {INPUT_PATH}...")
    
    # Group by (case_no, turn_index)
    groups = defaultdict(list)
    total_count = 0
    
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                total_count += 1
    
    print(f"Found {total_count} candidates. Evaluating...")
    
    evaluated = []
    
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        for line in tqdm(f, total=total_count):
            if not line.strip():
                continue
            
            record = json.loads(line)
            eval_result = evaluate_trajectory(record)
            
            if eval_result:
                record['evaluation'] = eval_result
                avg_score = eval_result.get('avg_score', 0)
                
                if avg_score >= MIN_SCORE:
                    key = (record['case_no'], record['turn_index'])
                    groups[key].append(record)
    
    # Phase 2: For each group, pick the best trajectory
    print(f"\nFiltering: keeping best trajectory per turn (min_score={MIN_SCORE})...")
    
    kept_count = 0
    path_type_counts = {}
    score_sum = 0
    
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for key, candidates in sorted(groups.items()):
            # Sort by avg_score descending, pick the best
            candidates.sort(key=lambda x: x['evaluation']['avg_score'], reverse=True)
            best = candidates[0]
            
            f.write(json.dumps(best, ensure_ascii=False) + '\n')
            kept_count += 1
            
            # Track stats
            pt = best.get('path_type', 'unknown')
            path_type_counts[pt] = path_type_counts.get(pt, 0) + 1
            score_sum += best['evaluation']['avg_score']
    
    # Summary
    print(f"\n{'=' * 60}")
    print(f"Judge Complete.")
    print(f"  Total candidates: {total_count}")
    print(f"  Passed threshold: {sum(len(v) for v in groups.values())}")
    print(f"  Final (best-of-N): {kept_count}")
    if kept_count > 0:
        print(f"  Average score: {score_sum / kept_count:.2f}")
    print(f"\nPath Type Distribution (final):")
    for pt, count in sorted(path_type_counts.items()):
        print(f"  {pt}: {count} ({count/max(kept_count,1)*100:.1f}%)")
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
