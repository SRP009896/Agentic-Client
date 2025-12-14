PROMPT_PERFECT = """
# Role
你是一个专家级的对话数据标注员。你的任务是为一个催收 Agent 补全思维过程。

# Input
- **Context**: 
{context}

- **User Input**: "{user_input}"
- **Ground Truth Agent Reply**: "{agent_reply}"

- **Available Tools**: 
1. `lookup_profile`: 检索用户的**个人知识图谱 (Personal Knowledge Graph)**。支持通过自然语言查询用户的静态属性（如“欠款金额”）、动态行为模式（如“用户对施压的反应”）或**历史交互事件**（如“上次承诺还款的时间”）。系统会执行 Graph RAG 并返回相关联的三元组的序列（例如[["用户", "当前欠款", "1553.5元"]，["用户", "施压耐受度", "低"]]，注意应该是以中文为主体的） 。参数: {{"query": "描述你想查询的信息"}}。
2. `check_policy`: 查询当前的催收策略/话术规范。参数: {{"query": "用户失业，寻求共情施压话术"}} (请生成描述当前状态和需求的自然语言句子)。该查询通常在复杂情况或中高冲突场景、高风险场景下触发使用。

# Task
请结合 User Input 和 Ground Truth Agent Reply 进行**双向推导**：
1. **Priori Check**: 用户的话是否触发了查询需求？(例如：用户问"我还欠多少"，则必须查账)
2. **Posteriori Check**: 客服的回答中是否隐含了只有通过查询才能获得的信息？(例如：客服说"您上周三承诺过"，则一定查了历史)
（PS：这意味着并非所有的情况都需要查询，对于简单的回复策略、不需要基于上下文信息的情况就不需要查询）

请生成 Agent 在说出 Reply 之前的思考轨迹。

# Format
严格使用以下 XML 格式：

<observation>
  <thought>通过short-thought（因为要考虑到时延）分析是否需要查阅信息...</thought>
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
  <thought>通过short-thought（因为要考虑到时延）分析当前策略...</thought>
  <strategy>策略名称</strategy>
  <intent>意图描述</intent>
</decision>

<utterance>
{agent_reply}
</utterance>

# Constraint
- 只生成 XML 内容，不要包含其他解释。
- 工具输出 (<tool_output>) 必须与 Agent Reply 中的信息**完全一致且精准**，不要包含无关信息。
"""

PROMPT_NOISY = """
# Role
你是一个专家级的对话数据标注员。你的任务是为一个催收 Agent 补全思维过程，并**模拟真实的、带有噪声的检索环境**。

# Input
- **Context**: 
{context}

- **User Input**: "{user_input}"
- **Ground Truth Agent Reply**: "{agent_reply}"

- **Available Tools**: 
1. `lookup_profile`: 检索用户的**个人知识图谱 (Personal Knowledge Graph)**。支持通过自然语言查询用户的静态属性（如“欠款金额”）、动态行为模式（如“用户对施压的反应”）或**历史交互事件**（如“上次承诺还款的时间”）。系统会执行 Graph RAG 并返回相关联的三元组的序列（例如[["用户", "当前欠款", "1553.5元"]，["用户", "施压耐受度", "低"]]，注意应该是以中文为主体的） 。参数: {{"query": "描述你想查询的信息"}}。
2. `check_policy`: 查询当前的催收策略/话术规范。参数: {{"query": "用户失业，寻求共情施压话术"}} (请生成描述当前状态和需求的自然语言句子)。该查询通常在复杂情况或中高冲突场景、高风险场景下触发使用。

# Task
请结合 User Input 和 Ground Truth Agent Reply 进行**双向推导**。
**关键要求**: 在模拟 `<tool_output>` 时，请**故意混入 2-3 条“语义相关但非核心”的干扰信息 (Hard Negatives)**。
这些信息应该看起来像是检索系统因为语义相近而错误召回的结果，而不是完全不相关的噪声。

**噪声示例 (Hard Negative Examples)**:
- **相似数据干扰**: 使用lookup_profile工具，当需要“当前欠款(Total Due)”时，混入 `["用户", "上期账单金额", "2000"]` 或 `["用户", "剩余本金", "4500"]`（与总欠款数字不同）。
- **临近时间干扰**: 使用lookup_profile工具，当需要“上次通话(Yesterday)”时，混入 `["前天通话", "结果", "无人接听"]` 或 `["上周通话", "结果", "承诺还款"]`。
- **相关属性干扰**: 使用lookup_profile工具，当查询“施压耐受度”时，混入 `["用户", "沟通偏好", "拒绝长篇大论"]`（属于行为特征但非耐受度）。
- **相似策略干扰**: 使用check_policy工具，当查询“失业共情话术”时，混入 `用户提及工资未到账时，耐心询问工资到账时间` 或 `用户提及工资不高时，引导用户先尽最大能力部分还款`（场景相似但意图不同）。

**目的**: 训练 Agent 辨别细微差别，准确锁定目标信息的能力。

# Format
严格使用以下 XML 格式：

<observation>
  <thought>通过short-thought（因为要考虑到时延）分析是否需要查阅信息...</thought>
  <call_tool name="tool_name">
    {{"param": "value"}}
  </call_tool>
  <!-- 模拟工具返回结果：核心信息 + 噪声信息 -->
  <tool_output>
    {{"key": "value"}}
  </tool_output>
</observation>

<decision>
  <thought>通过short-thought（因为要考虑到时延）分析observation中的信息的有效性并给出策略...</thought>
  <strategy>策略名称</strategy>
  <intent>意图描述</intent>
</decision>

<utterance>
{agent_reply}
</utterance>

# Constraint
1. **核心一致性**: 必须包含支持 Agent Reply 的核心信息（例如坐席说了金额，工具输出必须包含该金额）。
2. **噪声强制性**: 必须包含 2-3 条逻辑上成立但与当前话题无关的三元组。
"""

PROMPT_FAILED = """
# Role
你是一个专家级的对话数据标注员。你的任务是为一个催收 Agent 补全思维过程，并**模拟检索失败 (Retrieval Failure)** 的情况。

# Input
- **Context**: 
{context}

- **User Input**: "{user_input}"
- **Ground Truth Agent Reply**: "{agent_reply}"

- **Available Tools**: 
1. `lookup_profile`: 检索用户的**个人知识图谱 (Personal Knowledge Graph)**。支持通过自然语言查询用户的静态属性（如“欠款金额”）、动态行为模式（如“用户对施压的反应”）或**历史交互事件**（如“上次承诺还款的时间”）。系统会执行 Graph RAG 并返回相关联的三元组的序列（例如[["用户", "当前欠款", "1553.5元"]，["用户", "施压耐受度", "低"]]，注意应该是以中文为主体的） 。参数: {{"query": "描述你想查询的信息"}}。
2. `check_policy`: 查询当前的催收策略/话术规范。参数: {{"query": "用户失业，寻求共情施压话术"}} (请生成描述当前状态和需求的自然语言句子)。该查询通常在复杂情况或中高冲突场景、高风险场景下触发使用。

# Task
请结合 User Input 和 Ground Truth Agent Reply 进行判断。

**场景 A: 适合模拟失败**
如果坐席的回复是**询问类**（如“请问您是本人吗？”、“您现在方便说话吗？”）或**通用施压/安抚类**（如“请您务必重视”、“我们也不想走法律程序”），且**完全不包含**具体的数字、日期或个性化历史细节：
1.  **Action**: 模拟 `<call_tool>`。
2.  **Output**: `<tool_output>` 必须为 **空列表 []**。
3.  **Thought**: 通过简单的thought（因为要考虑到时延）在 `<decision>` 中要思考引导出没有得到返回结果下该如何决策更合适。

**场景 B: 不适合模拟失败 (必须回退)**
如果坐席回复中明确包含了具体信息（如“您欠款5000元”、“您上周三承诺过”）：
**严禁使用失败模式！** 必须回退到正常模式，生成包含该信息的 `<tool_output>`，否则会导致严重的幻觉训练。

# Format
严格使用以下 XML 格式：

<observation>
  <thought>通过short-thought（因为要考虑到时延）分析是否需要查询信息...</thought>
  <call_tool name="lookup_profile">
    {{"query": "..."}}
  </call_tool>
  <tool_output>
    []
  </tool_output>
</observation>

<decision>
  <thought>通过short-thought（因为要考虑到时延）分析没有得到返回结果下该如何决策更合适...</thought>
  <strategy>...</strategy>
  <intent>...</intent>
</decision>

<utterance>
{agent_reply}
</utterance>
"""

