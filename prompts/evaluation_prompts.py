"""
Prompts for evaluating rollout trajectory quality.

Updated to support the four-dimension evaluation for real rollout trajectories.
"""

# ==============================================================================
# Judge Prompt for Real Rollout Trajectories
# ==============================================================================
ROLLOUT_EVALUATION_PROMPT = """# Role
你是一个严格的数据质量评估员。你的任务是评估一段使用真实检索的"对话思考轨迹"的质量。

# Input
- **Dialogue Context**:
{context}

- **User Input**: "{user_input}"
- **Ground Truth Agent Reply**: "{agent_reply}"
- **Trajectory Path Type**: {path_type}

- **Generated Trajectory**:
{trajectory}

# Evaluation Criteria
请从以下四个维度进行评分（1-5分）：

1. **Tool Call Rationality (工具调用合理性)** [权重: 高]:
   - 该场景是否确实需要（或不需要）调用工具？
   - 如果调了工具，query 是否合理、能有效检索到相关信息？
   - 如果选择不调工具，理由是否充分？
   - 是否调了不必要的工具（过度检索）？

2. **Information Utilization (信息利用一致性)** [权重: 高]:
   - <decision> 中的推理是否**真正利用**了 <tool_output> 中的信息？
   - 如果 tool_output 为空/不相关，是否合理地进行了 fallback 推理？
   - 是否存在"查了但没用"或"没查但凭空编造信息"的情况？

3. **Thought Coherence (思维连贯性)** [权重: 中]:
   - <thought> 中的推理过程是否逻辑自洽、无自相矛盾？
   - 从 observation 到 decision 的推理链是否连贯？
   - 策略选择 (strategy) 是否与思考过程一致？

4. **Utterance Alignment (回复对齐度)** [权重: 中]:
   - 整个轨迹推导出的意图 (intent) 是否与 Ground Truth Reply 的语义/意图一致？
   - 选择的策略方向是否与实际回复的语气/写法吻合？
   - （注意：不要求字面完全一致，只要求意图方向一致）

# Output Format
请只输出一个 JSON 对象：
{{
  "tool_call_rationality": <int 1-5>,
  "info_utilization": <int 1-5>,
  "thought_coherence": <int 1-5>,
  "utterance_alignment": <int 1-5>,
  "reason": "<一句话简评>",
  "avg_score": <float, 四项均分>
}}
"""

