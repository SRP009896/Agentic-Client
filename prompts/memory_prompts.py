MEMORY_CONSTRUCTION_PROMPT = """
# Role
你是一个专业的"记忆构建 Agent" (Memory Agent)。你的任务是根据提供的【案件元数据】和【对话上下文】，构建一个结构化的用户画像 (User Memory)。

# Input
- **Case Metadata**:
{metadata}

- **Dialogue Context (Start)**:
{context}

# Task
请分析上述信息，生成一个 JSON 对象。你可以根据信息丰富度自动补充合理的字段、以及忽略无法从原文中获知的字段。以下是一个参考的结构：

1.  **Profile (基础画像)**:
    -   `name`: 客户姓名 (从对话或元数据推断)
    -   `gender`: 性别
    -   `risk_level`: 风险等级 (根据逾期天数 od_days 和金额推断: A/B/C/D)
    -   `sensitivity`: 客户敏感度/性格标签 (e.g., 易怒, 配合, 害怕高压)
    -   `income_status`: 收入/职业状况 (如有)

2.  **Debt (债务详情)**:
    -   `total_due`: 当前欠款 (from new_coll_prcp_amt)
    -   `overdue_days`: 逾期天数 (from od_days)
    -   `product_type`: 产品类型

3.  **History (历史交互)**:
    -   根据 `until_now_total_connected_times` (历史通话次数) 和 `last_connected_days_diff` (上次通话距今) 生成 1-3 条关键的历史交互摘要。
    -   如果没有历史 (count=0)，则为空列表。
    -   格式: `[{{"date": "...", "event": "...", "summary": "..."}}]`

# Output Format
只输出标准的 JSON 字符串，不要包含 Markdown 格式化 (```json ... ```)。

Example:
{{{{
  "profile": {{{{ "name": "张三", "risk_level": "B", ... }}}},
  "debt": {{{{ ... }}}},
  "history": [ ... ]
}}}}
"""
