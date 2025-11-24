EVALUATION_PROMPT = """
# Role
你是一个严格的数据质量评估员。你的任务是评估一段"对话思考轨迹"的质量。

# Input
- **Context**: 
{context}

- **User Input**: "{user_input}"
- **Agent Reply**: "{agent_reply}"

- **Generated Trajectory**:
{trajectory}

# Evaluation Criteria
请从以下两个维度进行评分（1-5分）：

1. **Logic Score (逻辑性)**: 
   - 工具调用是否合理？（例如：确实需要查信息才查，没有乱查）
   - 思考过程 (<thought>) 是否清晰、符合逻辑？
   - 工具返回的参数 (<tool_output>) 是否与 Agent Reply 一致？

2. **Alignment Score (一致性)**:
   - 最终的 Decision 和 Utterance 是否是由 Observation 推导出来的？
   - 轨迹是否完美解释了 Agent 为什么要说这句话？

# Output Format
请只输出一个 JSON 对象，格式如下：
{{
  "logic_score": <int>,
  "alignment_score": <int>,
  "reason": "<简短评价>",
  "final_score": <float, average of logic and alignment>
}}
"""
