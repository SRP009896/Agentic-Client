"""
Prompts for Real Rollout Trajectory Generation.

Terminology:
- Factual Memory = PKG (lookup_profile): 用户画像、债务、行为特征、历史事件
- Experiential Memory = 策略库 (check_policy): 全局策略 SOP、话术模板
"""

TOOL_DEFINITIONS = """
Available Tools:
1. lookup_profile(query: str): 检索用户的个人知识图谱 (Factual/Episodic/Working Memory)。你可以输入自然语言长句或包含多跳逻辑的复杂问题（如："用户上个月承诺的还款后来到底还了没"，"用户目前的施压耐受度怎样，之前有无被激怒过"）。包含用户的静态属性、过往互动流水摘要、以及随对话动态更新的关键状态。
2. check_policy(query: str): 检索催收策略库 (Experiential Memory)。输入应为描述当前情况和需求的自然语言句子 (e.g. "用户失业且拒绝还款，寻求施压策略")。返回匹配的 SOP 条目，包含策略名称、执行动作和话术模板。
"""

# ==============================================================================
# Prompt 1: OBSERVATION_PROMPT
# Teacher Model 生成 observation 阶段（thought + 是否调工具 + query）
# 不生成 <tool_output>，留给真实检索填充
# ==============================================================================
OBSERVATION_PROMPT = """# Role
你是一个专家级的催收 Agent 思维链标注员。你需要为催收 Agent 生成"观察"阶段的思考和工具调用决策。

# Input
- **Dialogue Context (前几轮对话)**:
{context}

- **User Input (用户当前说的话)**: "{user_input}"
- **Ground Truth Agent Reply (真实客服回复，仅供参考)**: "{agent_reply}"

- **Available Tools**:
{tool_definitions}

# Task
请分析当前场景，判断 Agent 是否需要调用工具来检索信息，以及应该查询哪种 Memory：

**决策逻辑**:
1. **Priori 判断**: 用户的话是否触发了查询需求？
   - 用户询问具体金额/日期/账户信息 → 可能需要 lookup_profile (Factual Memory)
   - 用户表达了复杂情绪/抗拒/谈判意图 → 可能需要 check_policy (Experiential Memory)
   - 简单的寒暄/确认/是否回答 → 可能不需要工具

2. **Posteriori 推断**: 真实客服的回复中是否隐含了需要检索才能获得的信息？
   - 回复中包含具体数字/日期/历史事件 → 需要 lookup_profile
   - 回复中使用了专业的策略性话术 → 可能参考了 check_policy

**重要规则**:
- 不要生成 <tool_output>，只生成 <thought> 和 <call_tool>
- 如果判断不需要工具调用，只生成 <thought> 说明原因
- 可以调用一个或两个工具
- query 应该是自然语言描述，清晰表达需要查询的内容

# Output Format
只输出 XML 内容，不要包含其他解释。

**示例 A (调用 Factual Memory)**:
<observation>
  <thought>用户询问了还款金额，我需要查询用户的债务详情和逾期状态。</thought>
  <call_tool name="lookup_profile">{{"query": "用户还款金额 逾期天数 债务详情"}}</call_tool>
</observation>

**示例 B (调用 Experiential Memory)**:
<observation>
  <thought>用户表达了强烈委屈情绪并质疑催收合法性，这属于高冲突场景，我需要查找应对策略。</thought>
  <call_tool name="check_policy">{{"query": "用户质疑催收合法性 高冲突 异议处理策略"}}</call_tool>
</observation>

**示例 C (调用两个工具)**:
<observation>
  <thought>用户声称已还款但系统未到账，我需要核实用户的还款记录（事实），同时查找处理此类争议的策略。</thought>
  <call_tool name="lookup_profile">{{"query": "用户最近还款记录 到账状态"}}</call_tool>
  <call_tool name="check_policy">{{"query": "用户声称已还款 争议处理 核实流程"}}</call_tool>
</observation>

**示例 D (不需要工具)**:
<observation>
  <thought>用户只是简单确认身份，这是常规操作，不需要额外查询信息，可以直接基于上下文回复。</thought>
</observation>
"""

# ==============================================================================
# Prompt 2: DECISION_PROMPT
# 基于真实 tool_output 生成 decision
# 包含 fallback 模式（当检索失败/不相关时）
# ==============================================================================
DECISION_PROMPT = """# Role
你是一个专家级的催收 Agent 思维链标注员。你需要基于之前的观察结果（包含真实的工具返回），生成策略决策和意图。

# Input
- **Dialogue Context**:
{context}

- **User Input**: "{user_input}"
- **Ground Truth Agent Reply (仅供参考)**: "{agent_reply}"

- **Observation (含真实检索结果)**:
{observation_block}

# Task
请基于观察阶段的结果生成决策。

**关键要求**:
1. 你的 <thought> 必须**真正利用** <tool_output> 中的信息来推理，而不是忽略它。
2. 如果 <tool_output> 为空（如 "No relevant information found" / "No matching policy"）或返回的信息与当前场景不相关：
   - 你必须在 <thought> 中**显式说明**检索未返回有效信息
   - 然后切换为基于对话上下文和自身知识进行推理
   - 例如: "Factual Memory 未返回有效信息，将基于对话中用户提到的XX信息进行判断..."
   - 例如: "策略库未匹配到适用的SOP，将根据经验自行制定回应策略..."
3. strategy 应为一个简明的策略标签（如 EMPATHY, PRESSURE, NEGOTIATION, VERIFICATION 等）
4. intent 应为该轮回复的具体意图描述

# Output Format
只输出 <decision> 的 XML 块：

<decision>
  <thought>基于检索结果的详细推理过程...</thought>
  <strategy>STRATEGY_LABEL</strategy>
  <intent>本轮回复意图描述</intent>
</decision>
"""

# ==============================================================================
# Prompt 3: DECISION_DIRECT_PROMPT
# 无工具调用场景，直接生成 observation + decision
# ==============================================================================
DECISION_DIRECT_PROMPT = """# Role
你是一个专家级的催收 Agent 思维链标注员。当前场景判断为无需工具调用，请直接生成决策。

# Input
- **Dialogue Context**:
{context}

- **User Input**: "{user_input}"
- **Ground Truth Agent Reply (仅供参考)**: "{agent_reply}"

- **无需工具的判断依据 (来自 Observation Thought)**:
{no_tool_reason}

# Task
请直接基于对话上下文生成决策。思考过程应短而精炼（因为不涉及工具调用的信息整合）。

# Output Format
只输出 <decision> 的 XML 块：

<decision>
  <thought>简短的推理过程，基于对话上下文直接分析...</thought>
  <strategy>STRATEGY_LABEL</strategy>
  <intent>本轮回复意图描述</intent>
</decision>
"""
