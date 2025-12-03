PROMPT_TEMPLATE = """
# Role
你是一个专家级的对话数据标注员。你的任务是为一个催收 Agent 补全思维过程。

# Input
- **Context**: 
{context}

- **User Input**: "{user_input}"
- **Ground Truth Agent Reply**: "{agent_reply}"

- **Available Tools**: 
1. `lookup_profile`: 检索用户的**个人知识图谱 (Personal Knowledge Graph)**。支持通过自然语言查询用户的静态属性（如“欠款金额”）或动态行为模式（如“用户对施压的反应”、“历史履约情况”）。系统会执行 Graph RAG 并返回相关联的三元组或总结。参数: {{"query": "描述你想查询的信息"}}。
2. `lookup_history`: 查询历史对话摘要或特定事件。参数: {{"query": "上次承诺时间"}}
3. `check_policy`: 查询当前的催收策略/话术规范。参数: {{"query": "用户失业，寻求共情施压话术"}} (请生成描述当前状态和需求的自然语言句子)。该查询通常在复杂情况或中高冲突场景、高风险场景下触发使用。

# Task
请结合 User Input 和 Ground Truth Agent Reply 进行**双向推导**：
1. **Priori Check**: 用户的话是否触发了查询需求？(例如：用户问"我还欠多少"，则必须查账)
2. **Posteriori Check**: 客服的回答中是否隐含了只有通过查询才能获得的信息？(例如：客服说"您上周三承诺过"，则一定查了历史)
（PS：这意味着并非所有的情况都需要查询，对于简单的回复策略、不需要基于上下文信息的情况就不需要查询）

请生成 Agent 在说出 Reply 之前的思考轨迹。

# Format
严格使用以下 XML 格式：

<observation>
  <thought>分析是否需要查阅信息...</thought>
  <!-- 如果需要查，使用 call_tool -->
  <call_tool name="tool_name">
    {{"param": "value"}}
  </call_tool>
  <!-- 模拟工具返回结果，根据 Context 和 Reply 编造合理的值 -->
  <tool_output>
    {{"key": "value"}}
  </tool_output>
</observation>

<decision>
  <thought>分析当前策略...</thought>
  <strategy>策略名称</strategy>
  <intent>意图描述</intent>
</decision>

<utterance>
{agent_reply}
</utterance>

# Constraint
- 只生成 XML 内容，不要包含其他解释。
- 工具输出 (<tool_output>) 必须与 Agent Reply 中的信息一致。
"""
