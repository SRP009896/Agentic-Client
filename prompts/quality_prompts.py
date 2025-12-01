# Prompt for Dialogue-Level Filtering (Phase 1)
DIALOGUE_QUALITY_PROMPT = """
你是一个专业的数据筛选员。请评估以下贷后催收对话的质量，判断其是否适合用于训练催收机器人。

# 评估标准
1. **场景相关性**: 必须是贷后催收场景。
2. **信息量**: 对话必须包含实质性的博弈、协商或信息核实。如果是纯粹的“打不通”、“挂断”、“无意义骂战”，则为不合格。
3. **信噪比**: 排除包含大量语音转写错误、乱码或无法理解的对话。

# 对话内容
{dialogue_text}

# 输出格式 (JSON)
请仅输出 JSON，不要包含其他文本：
{{
    "is_valid": true/false,
    "reason": "简要说明原因",
    "score": 1-5 (5为高质量)
}}
"""

# Prompt for Turn-Level Filtering (Phase 2 - Gatekeeper)
TURN_QUALITY_PROMPT = """
你是一个严格的数据质检员。请判断以下【坐席回复】是否值得让模型学习。

# 上下文
{context_str}

# 待评估的坐席回复
坐席: "{agent_reply}"

# 判断标准 (必须同时满足)
1. **完整性**: 回复句子完整，没有明显的截断或转写错误。
2. **有效性**: 不是纯粹的“嗯”、“啊”、“喂”、“听到了吗”等无意义填充词。
3. **专业性**: 没有严重的情绪失控或脏话。

# 输出格式 (JSON)
请仅输出 JSON：
{{
    "keep": true/false,
    "reason": "拒绝原因"
}}
"""
