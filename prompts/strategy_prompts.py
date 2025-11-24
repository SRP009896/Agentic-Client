STRATEGY_DETECTION_PROMPT = """
# Role
你是一个资深的催收质检专家。你的任务是判断一段对话中，催收员是否使用了**值得学习的高质量策略** (High-Quality Strategy)。

# Input
- **Dialogue Log**:
{dialogue}

# Criteria for "Highlight" (高光时刻)
1.  **有效性**: 成功引导用户承诺还款，或有效化解了用户的抗拒/借口。
2.  **专业性**: 使用了标准的施压、共情、谈判或法律告知技巧，而非简单的复读机。
3.  **可复用性**: 该策略具有一定的通用性，可以抽象为 SOP 供其他坐席学习。

# Task
请分析对话，判断是否包含"高光策略"。
- 如果是普通的寒暄、简单的身份核实或无效的争吵，请返回 FALSE。
- 如果包含有技巧的谈判、施压或异议处理，请返回 TRUE。

# Output Format
只输出 JSON:
{{
  "has_highlight": true/false,
  "reason": "简述理由"
}}
"""

STRATEGY_EXTRACTION_PROMPT = """
# Role
你是一个催收策略分析师。既然这段对话被标记为"包含高光策略"，请将其抽象为标准的 SOP 条目。

# Input
- **Dialogue Log**:
{dialogue}

# Task
提取对话中使用的核心策略 (只提取最精彩的一个)，并将其泛化。

# Output Schema
{{
  "intent": "策略意图 (e.g., negotiation_hardship, pressure_consequences)",
  "name": "策略名称 (e.g., 共情施压法)",
  "description": "简要描述该策略的逻辑",
  
  "retrieval_keys": {{
      "user_triggers": ["用户具体表达了什么意图/观点/想法/主题/...触发了该策略? (e.g. '用户称自己刚失业', '用户质疑我为骗子')"],
      "user_state": ["用户的状态标签 (e.g. 焦虑, 愤怒, 拖延, 配合)"],
      "dialogue_stage": "对话阶段 (e.g. 身份核实, 施压, 协商, 结案)",
      "memory_constraints": ["适用的画像/历史条件 (e.g. 逾期>30天, 历史承诺跳票>2次, 欠款>1万)"]
  }},

  "script_templates": ["将原话改写为通用的模板1", "模板2"],
  "risk_level_applicability": ["适用哪些风险等级 (A/B/C/D)"]
}}

# Output Format
只输出标准的 JSON 字符串。
"""
