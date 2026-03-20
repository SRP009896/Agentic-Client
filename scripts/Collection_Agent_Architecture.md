# 催收 Agent 建模架构设计文档 (草案)
## 1. Introduction (引言)
**场景特性：**在真实催收业务场景中，长程复杂对话对坐席的专业性与沟通策略提出了极高要求。**Vanilla LLM 仅能基于参数化内化知识生成回复，无法感知真实场景下的对话分布与垂直领域业务约束，同时缺乏对客观事实的核查能力与环境状态的记忆能力**。
**当前现状**：企业内部已积累大量高质量真实催收对话数据与标准化作业流程（SOP）。如何将这些隐性知识有效注入智能体（Agent）的推理与决策过程，从而构建出**能遵循业务约束与专家偏好的沟通策略、贴合真实对话场景分布进行自然交互的催收对话 Agent/chatbot**，是当前亟待解决的关键问题。
<callout emoji="bulb" background-color="light-blue">
核心目标：构建factual memory和experiential memory，让agentic client**在回复前自主决定推理和工具检索**factual memory/experiential memory，在long-horizon multi-turn的多轮对话中能够更符合专家偏好和业务逻辑。
</callout>

为构建在 long-horizon 多轮对话中符合专家偏好的 Agent，本项目的核心需求重新定义为：
1. **事实记忆的构建与真实检索 (Factual Memory & Grounding)**：模型需学会主动调用检索工具（如 `lookup_profile`）访问用户个人维度的 **Factual Memory**（例如：欠款金额、承诺日期、逾期天数）。其回复必须严格建立在检索到的客观事实上，防范大模型幻觉与参数捏造。
1. **经验记忆的构建与策略寻优 (Experiential Memory & Strategic Reasoning)**：将企业沉淀的 SOP 与优质催收日志转化为 **Experiential Memory**（例如：应对不同客群借口的最优协商策略）。当面临特定博弈节点时，Agent 需自主决断是否检索该记忆库，在合规约束下选择最符合专家偏好的沟通策略。
1. **自主推理与工具调用流 (Agentic Reasoning & Tool-Use)**：在输出 `<utterance>` 前，Agent 必须进行Faithful Reasoning（根据上下文判定是否需要检索 factual memory/experiential memory -> 检索 factual memory/experiential memory -> 综合上下文制定意图 -> 最终表达）。
1. **长程对话分布对齐 (Long-Horizon Distribution Alignment)**：Agent 的应答不仅要在单轮逻辑上正确，更要能在 long-horizon 多轮对话中维持连贯的业务逻辑与态度设定，贴合真实对话场景中的复杂分布。
---

## 2. Methodology
### 2.1 Dual Memory设计
为兼顾长期事实的准确性与沟通策略的专业性，系统设计了双轨记忆架构：**Factual Memory** 和 **Experiential Memory**。系统不仅在底层存储上进行了区分，也在使用上为智能体提供了动态调阅机制，避免全量上下文导致的“迷失”（Lost in the Middle）。
<grid cols="2">
  <column width="50">
    **Factual Memory (事实记忆)**
    用于存储客观事实与用户画像，例如全局脱水摘要记录、结构化的基础字段（如：欠款金额、承诺日期、历史逾期天数等）。
  </column>
  <column width="50">
    **Experiential Memory (经验记忆)**
    用于存储从优质录音和 SOP 中提炼的高级沟通策略与可复用战术（例如针对失业借口的施压退让策略、态度冷漠时的破冰话术）。
  </column>
</grid>

**记忆与工具调用结合示例：**
```json
{
  "observation": "用户提到前两天已经做过承诺了，我需要查阅 factual memory 确认具体日期。同时目前沟通进入僵局，用户情绪激动，我需要检索 experiential memory 寻找安抚与破冰的 SOP。",
  "call_tool": [
    {"name": "lookup_profile", "arguments": {"query": "最近一次承诺还款记录"}},
    {"name": "query_experiential_memory", "arguments": {"query": "用户情绪激动且出现对抗情绪的缓和策略"}}
  ]
}

```


### 2.2 Sequential Multi-Agent Framework
在单轮交互内，我们摒弃了直接生成回复的做法，构建了基于 **Observation - Action - Utterance** 的序贯多智能体推理架构。该工作流将认知、决策与表达解耦，赋予系统充分的“慢思考”能力：
<whiteboard token="VMaIwWVF7h1APvbLk1cci6uRnNe" align="left"/>

- **Observation Agent (观察单元)**：负责识别当前对话场景的“复杂程度”与冲突的“严重程度”，并以此为主准则决策是否需要主动检索用户的 Factual Memory 以及历史沉淀的 Experiential Memory。
- **Action Agent (动作与策略单元)**：基于 Observation 阶段的分析以及检索回来的外部真实事实或策略记录，决断下一步回复应采取的具体战术或行动。
- **Utterance Agent (表达单元)**：将 Action Agent 制定的抽象沟通策略转化为最终贴合人设、能够直接输出给用户的语言片段。

### 2.3 Post-Training 动机分析：端到端内化 vs 纯多智能体组装
**为什么仅仅搭建 3 个 Agent 是不够的？**单纯的纯多 Agent 搭建方案，其核心局限性在于：**它仍严重依赖模型自身的先验知识来决定是否进行检索、如何检索、以及如何利用检索结果进行回答**。在面对复杂且极具长尾特征的真实商业对话分布时，通用模型的先验知识难以保持稳定，极易出现时机误判或检索失效。
通过引入以 **轨迹合成 (Trajectory Synthesis) - SFT - RLFT** 为核心的后训练 (post-training) 对齐机制，我们可以将解决问题的能力深度**内化 (Internalize)** 沉淀。这使得模型不再依赖外部的多重串联调用，而是将 observation - action - utterance 的全链路能力压缩吸收进单一模型的 rollout 轨迹中。在这个过程中，模型能够在垂直的奖励分布下**隐式地学会**到底在什么时候应该进行 memory 检索、不同场景下该用什么姿势进行检索，以及如何最合理地统筹知识完成高质量沟通。

### 2.4 轨迹数据合成与基于 Rubrics 的质量过滤
为了构建高质量的微调数据集，并为后续的强化学习提供可探索的广阔动作空间，我们构建了一套自动化的交互引擎来进行大规模的轨迹合成（Trajectory Synthesis）。
1. **交互引擎与状态快照**：引擎会依次回放真实数据流日志，在对话的每一轮动态重构用户的 Memory Snapshot。大体量模型扮演 Agent 接入该引擎，当模型生成检索意图（如 `<call_tool>`）时，引擎会实时阻断生成，访问 Memory 库返回真实的 `<tool_output>` 后再交由模型继续推演。这种基于 Grounding 的截断式合成有效打断了模型凭空捏造环境反馈的幻觉。
1. **高温采样 (High-temperature Sampling)**：为了探索更多样的工作流策略，我们在给定同一个真实对话上文（同一个起点）的情况下，对 Agent 施加高温采样机制。这使得即使面对同样的局部冲突，Agent 也能生成出多条走向分布各异的完整轨迹（Trajectory）。
1. **基于 Rubrics 的双维质量评估与过滤**：同一对话下生成的这组多条轨迹良莠不齐。我们设计了**基于多维综合 Rubrics 的判别机制**，利用 JudgeLLM 对每条轨迹进行打分。此 Rubrics 体系不仅评估 Outcome（结果），更严格检视 Process（过程）：
  - **Outcome 质量评估（生成结果）**：最终的 utterance 表示是否友善、是否有效应对了用户的反抗借口、是否符合业务合规性。
  - **Process 质量评估（过程逻辑）**：Observation 阶段对冲突程度的判断是否准确、Action 阶段的战术选择是否合理、Query 的构建质量（例如是否查到了多余的冗余信息或缺漏了关键信息）。过滤掉总分不及格的死胡同轨迹后，我们得到了包含正向与次优示范的多样化轨迹集。

### 2.5 Alignment：SFT 冷启动与 GRPO 强化学习对齐
在获取了经过 Rubrics 过滤的多样化轨迹库后，模型训练分为两个递进的阶段：
1. **Stage 1: SFT (Supervised Fine-Tuning) 冷启动**我们从过滤后的轨迹集中，专门提取出在 Outcome 和 Process 双重 Rubrics 打分中均拿到最高分的“黄金轨迹（Golden Trajectories）”用于第一阶段的监督微调。SFT 的核心目的在于**格式规范化与基础行为克隆**。它能让处于白板状态的基座模型快速掌握严格的 `<observation>` -> `<action>` -> `<call_tool>` -> `<decision>` -> `<utterance>` XML 标签规范，并形成调用 Factual/Experiential memory 的初步直觉（即初步模仿人类专家在何时该查什么资料）。
1. **Stage 2: GRPO (Group Relative Policy Optimization) 与 Rubrics 密集奖励**仅靠 SFT 会带来分布偏移（Exposure Bias）与状态泛化性不足的问题。在第二阶段，我们将此前构建的多维 Rubrics 转换为在线强化学习环境中的**密集奖励函数 (Dense Rewards)**。我们采用目前极具高样本效率的 **GRPO** 算法：在面对相同的环境状态时，让当前策略网络（Policy Model）进行高温采样，生成一个包含不同轨迹序列的输出组合组（Group）；随后利用基于 Rubrics 的 Reward Model 或是 Rule-based 判别器，对组内的每条轨迹从过程逻辑、事实服从度和意图贴合度上分别打分，并进行组内优势归一化（Advantage Normalization）。系统接着通过策略梯度按比例去提高相对高分轨迹的对数概率。利用这种在线的不断自我试错与动态密集奖励指引，模型最终实现了从“被动模仿”向“主动统筹调度内外部知识”的智能博弈水平进化。
---

## 3. Related Work (相关工作)
本项目在技术选型与架构设计上，深度参考了以下前沿领域的研究与实践：
### 3.1 Factual Memory
事实记忆（Factual Memory）的管理对于长期对话和复杂任务至关重要。近期的研究表明，传统的静态规则和预定义指令不足以让大模型自主地进行有效的记忆更新和检索。
**1. Mem-α** ([https://arxiv.org/abs/2509.25911](https://arxiv.org/abs/2509.25911))
- **Motivation**: 当前的记忆增强智能体通常依赖预定义的指令和工具来进行记忆更新。然而，大语言模型缺乏判断“应该存储哪些信息、如何结构化这些信息以及何时进行更新”的固有能力，尤其是在记忆系统变得复杂时。如果仅依靠静态指令，会导致次优的记忆构建和大量的信息丢失。
- **Contribution**: 论文提出了一个名为 Mem-α 的强化学习框架，通过交互和反馈训练智能体管理复杂的记忆系统（包含核心、情节和语义三个组件，其中语义组件用于存储事实声明）。该方法将记忆构建视为序列决策问题，以全局的下游问答准确率等作为奖励信号直接优化记忆的构建。实验表明，该智能体能有效组织信息并展现出极强的长文本泛化能力（能处理长达训练长度13倍以上的文本）。
**2. Memory-R1** ([https://arxiv.org/abs/2508.19828](https://arxiv.org/abs/2508.19828))
- **Motivation**: 现有大语言模型的记忆系统大多是静态且由启发式规则驱动的，缺乏能够决定“存储、更新或检索什么内容”的学习机制。这种缺陷导致模型在检索时容易被大量无关噪声干扰，并且在仅依赖上下文指令进行记忆管理时容易出错（例如将新事实误认为冲突信息而错误覆盖原始记忆）。
- **Contribution**: 提出了一个基于强化学习（PPO和GRPO）微调的框架 Memory-R1，通过两个专门的智能体来主动管理和利用外部记忆。其一是“记忆管理器（Memory Manager）”，学习通过执行结构化操作（ADD、UPDATE、DELETE、NOOP）来维护和演进记忆库；其二是“问答智能体（Answer Agent）”，应用记忆蒸馏（Memory Distillation）策略来过滤检索记忆并在高相关的记忆上进行推理。仅需极少监督数据即可实现自适应的记忆管理。
**3. AgeMem (Agentic Memory)** ([https://arxiv.org/abs/2601.01885](https://arxiv.org/abs/2601.01885))
- **Motivation**: 现有的方法通常将长期记忆（LTM，如持久的事实或偏好）和短期记忆（STM，如当前输入上下文）作为相互独立的组件来处理，且高度依赖启发式规则或辅助控制器。这种碎片化的管理方式限制了系统的适应性，很难进行端到端的优化，并在复杂推理任务中表现不佳。
- **Contribution**: 提出了统一的“智能体记忆（AgeMem）”框架，将 LTM 和 STM 的管理直接集成到智能体的决策策略中。智能体可通过调用特定工具（针对 LTM 的 ADD/UPDATE/DELETE 以及针对 STM 的 RETRIEVE/SUMMARY/FILTER）自主决定信息的去留与更新。配合“三阶段渐进式强化学习策略”及分步的 GRPO 机制，克服了记忆操作的奖励稀疏问题，实现长短期记忆的端到端协调。

### 3.2 Experiential Memory
经验记忆（Experiential Memory）赋予智能体从过去成功或失败的轨迹中提取可复用策略与高级推理模式的能力，使其能在与环境的持续交互中自我进化。
**1. AWM (Agent Workflow Memory)** ([https://arxiv.org/abs/2409.07429](https://arxiv.org/abs/2409.07429))
- **Motivation**: 现有大语言模型智能体通常将每次任务作为独立事件处理，无法像人类那样从过去的经验中提取可复用的任务工作流，也无法从过去的成功或失败中学习并适应复杂环境。
- **Contribution**: 提出了一种名为 AWM 的方法，从智能体过去的动作轨迹（经验）中提取常用的可复用子程序（工作流），并整合到记忆中指导未来行动。AWM 支持离线或在线无监督学习，能不断构建更复杂的工作流，显著提升了复杂任务（如 Web 导航）中的成功率。
**2. ReasoningBank** ([https://arxiv.org/abs/2509.25140](https://arxiv.org/abs/2509.25140))
- **Motivation**: 现有的经验记忆机制主要局限于存储原始轨迹或仅保留成功的执行流程。它们既缺乏提取高层次、可迁移推理模式的能力，也严重忽略了智能体自身失败经验中的宝贵教训，沦为被动的记录工具。
- **Contribution**: 提出了一个新颖的推理记忆框架，通过让智能体自我评判，从成功和失败的经验中提炼具有泛化能力的推理策略，并存储为结构化记忆（标题、描述和内容）。结合推断时生成多样探索经验的“记忆感知测试时扩展（MaTTS）”，实现了记忆驱动的经验扩展与自我进化。
**3. EvolveR** ([https://arxiv.org/abs/2510.16079](https://arxiv.org/abs/2510.16079))
- **Motivation**: 当前智能体在连续任务中存在“操作失忆症”，将每次交互视为独立片段，无法系统地从结果中反思和学习。现有框架（如单纯 RAG）主要解决外部知识空白，却无法解决智能体从自身经验中抽象策略并迭代策略参数的根本限制。
- **Contribution**: 引入经验驱动的完整闭环生命周期框架。在“离线自我蒸馏”阶段，智能体将交互轨迹合成为结构化的“经验库”，提取抽象战术原则；在“在线交互”阶段主动检索原则指导决策。配合基于 GRPO 的强化学习机制，实现策略参数的持续迭代更新。
**4. SkillRL** ([https://arxiv.org/abs/2602.08234](https://arxiv.org/abs/2602.08234))
- **Motivation**: 现有的基于记忆的方法主要存储原始交互轨迹，其中存在大量冗余和噪声，阻碍了智能体从中提取实现泛化所必需的高级、可复用行为模式（技能）。
- **Contribution**: 提出了自动技能发现和递归进化框架。采用基于经验的蒸馏机制，将冗长轨迹和失败教训转化为分层技能库（SkillBank），大幅减少上下文占用。此外，在强化学习中引入递归进化，通过分析验证阶段的失败模式动态生成新技能或细化现有技能，实现技能库与策略的协同进化。

### 3.3 多轮对话 (Multi-turn Dialogue)
在真实的催收等涉及人机协作或博弈的业务场景中，模型必须从单轮的“被动响应者”转变为能够考虑整条对话轨迹长期影响的“主动参与者”。
**1. COLLABLLM** ([https://arxiv.org/pdf/2502.00640](https://arxiv.org/pdf/2502.00640))
- **Motivation**: 现有的 LLM 通常使用单轮奖励进行训练，导致面对模糊或开放用户请求时表现被动，无法主动明确真实意图，多轮对话效率低下。模型必须转变为能考虑整个对话轨迹影响的“主动协作者”。
- **Contribution**: 提出了统一训练框架 COLLABLLM，核心创新是“协作模拟”模块，通过前向采样估计当前回复在未来的长期贡献。引入评估任务表现与交互效率的“多轮感知奖励（MR）”，并通过 PPO/DPO 微调，显著提升多轮长文本任务质量与用户交互体验。
**2. SOTOPIA-Ω** ([https://arxiv.org/pdf/2502.15538](https://arxiv.org/pdf/2502.15538))
- **Motivation**: 尽管 LLM 在社会模拟中展现潜力，但在处理复杂冲突的社会和多轮任务时常陷入对话僵局。传统策略注入或行为克隆难以适应开放任务，限制了智能体打破多轮交互僵局的能力。
- **Contribution**: 提出了动态策略注入框架 SOTOPIA-Ω。受谈判理论启发，设计了“快/慢思考”多步推理工作流，并通过步骤评分动态选择策略。引入了“社会指令遵循”概念及响应多样性与目标相关性指标，使得智能体在多轮社会目标达成上显著超越 GPT-4。
**3. SOTOPIA-RL** ([https://arxiv.org/pdf/2508.03905](https://arxiv.org/pdf/2508.03905))
- **Motivation**: 在说服、协作等社会交互中，单轮话语质量通常与最终结果关联微弱，且对话包含关系维护等多维目标。仅依赖粗粒度回合级反馈进行强化学习会导致样本效率低下并易引发奖励作弊。
- **Contribution**: 提出了 SOTOPIA-RL 强化学习框架，将回合级反馈细化为话语级、多维度的社会奖励（如目标完成度、关系维护等）。在线阶段训练专门的话语级奖励模型，利用单轮 GRPO 算法优化策略，有效引导模型学习复杂社交技巧。
**4. UserRL** ([https://arxiv.org/pdf/2509.19736](https://arxiv.org/pdf/2509.19736))
- **Motivation**: 真实以用户为中心的场景充满动态演变，现有 RL 通常局限于静态基准，缺乏标准化框架结合动态用户反馈来全面训练和评估智能体在多轮场景中的交互能力。
- **Contribution**: 提出了 UserRL 框架，提供具有标准化接口的 Gym 环境，结合模拟用户支持动态多轮 RL 训练。研究表明，SFT 冷启动对持续 RL 提升至关重要；轨迹级整体评分优于简单的轮次分化；利用低成本开源模型作为模拟用户训练，仍能向真实用户实现良好的多轮交互能力迁移。

### 3.4 Rubrics
在开放式和长文本的生成任务中，基于评估准则（Rubrics）的密集奖励机制成为引导模型对齐专家偏好和复杂业务要求的有效手段。
**1. OnlineRubrics (Online Rubrics Elicitation from Pairwise Comparisons)** ([https://arxiv.org/abs/2510.07284](https://arxiv.org/abs/2510.07284))
- **Motivation**: 开放式长文本问答缺乏可验证的绝对奖励，人类偏好信号又过于粗糙，因此基于 Rubric 的奖励成为训练 LLM 的有效方式。然而现有方法多依赖静态 Rubrics，容易引发模型“奖励作弊（reward-hacking）”，且无法捕捉训练中涌现出的新需求。
- **Contribution**: 提出了在线评估准则启发方法 OnlineRubrics，通过对比当前策略和参考策略生成的回复，动态生成和管理评估准则。这种在线过程使模型在训练时持续识别并缓解错误，在多个基准测试上相比静态 Rubrics 训练带来了一致提升（最高达8%），并提取出了透明度、实用性、组织性和逻辑推理等重要评估维度。
**2. WebAnchor** ([https://arxiv.org/abs/2601.03164](https://arxiv.org/abs/2601.03164))
- **Motivation**: 在长周期的推理任务中，智能体的第一步规划（First Step/Plan Anchor）对后续轨迹的成功有决定性影响。现有 RL 算法通常将奖励均匀分配到整个轨迹中，未能考虑到第一步规划的特殊重要性。
- **Contribution**: 提出了两阶段强化学习框架 Anchor-GRPO，将规划与执行解耦。第一阶段利用“基于 Rubrics 的密集奖励”来优化初始规划：通过“规划准则学习器”提炼任务拆解、目标对齐、工具选择等维度；系统使用 JudgeLLM 在这些维度上进行打分并归一化求和得到综合标量分数；该分数作为密集、可解释的即时奖励指导 RL，在 GRPO 更新时通过掩码机制仅对第一步规划逻辑进行梯度更新。
---

## Appendix.1 Prompt
###  System Prompt (Agent 角色与工具定义)
这是智能体推断与生成时所遵循的核心系统指令，约束了其通过 XML 标签输出标准结构的过程。
```plaintext
你是一位专业的催收专家。你的任务是分析对话上下文，使用可用工具观察必要信息，制定策略决策，然后生成合适的回复。

Available Tools:
1. lookup_profile(query: str): 检索用户的个人知识图谱 (Factual Memory)。涵盖用户的静态属性（姓名、欠款金额、逾期天数、风险等级）、行为特征（施压耐受度、谈判风格）和历史事件（过去的承诺、违约记录等）。
2. check_policy(query: str): 检索催收策略库 (Experiential Memory)。输入应为描述当前情况和需求的自然语言句子 (e.g. "用户失业且拒绝还款，寻求施压策略")。返回匹配的 SOP 条目，包含策略名称、执行动作和话术模板。

你必须在最终回复之前，以 XML 格式输出你的内部思考过程和工具调用。
格式要求：
<observation>
  <thought>...</thought>
  <call_tool name="...">...</call_tool>
  <tool_output>...</tool_output>
</observation>
<decision>
  <thought>...</thought>
  <strategy>...</strategy>
  <intent>...</intent>
</decision>
<utterance>
...
</utterance>

```

### 记忆引擎相关 Prompt
**Memory Construction Prompt (Factual & Episodic Memory 构建)**这是用于从每次对话回合中抽取出用户核心信息的 Prompt，确保了记忆库的准确性与更新迭代。
```plaintext
# Role
你是一个专业的"记忆构建 Agent" (Memory Agent)。你的任务是基于用户的【静态数据(Metadata)】、【上一轮的记忆快照(Previous Memory)】以及【本次最新的对话记录(Current Dialogue)】，更新并输出用户最新的【个人状态图谱 (Factual Memory)】。

# Memory Architecture
用户的 Memory 由三个层级组成，你需要严格遵循这种结构进行抽取和更新：
1. factual (事实静态记忆)
2. episodic (情景流水记忆)
3. working (工作动态记忆)

# Input
- Case Metadata (案件基础信息): {metadata}
- Previous Memory State: {previous_memory}
- Current Dialogue: {current_dialogue}

# Task
请分析输入信息，按照上述三层架构更新 Memory。如果 Previous Memory 不为空，请在此基础上进行融合、更新或追加。所有涉及隐私信息的实体必须使用特殊 token 掩码...
（严格返回限定结构的三级 JSON 格式）

```

**Strategy Extraction Prompt (Experiential Memory 提取)**针对被判定为高质量的对弈日志，通过此 Prompt 提取出通用的高级沟通策略，形成 SOP。
```plaintext
# Role
你是一个催收策略分析师。既然这段对话被标记为"包含高光策略"，请将其抽象为标准的 SOP 条目。

# Input
- Dialogue Log: {dialogue}

# Task
提取对话中使用的核心策略 (只提取最精彩的一个)，并将其泛化。

# Output Schema (JSON)
{{
  "intent": "策略意图 (e.g., negotiation_hardship, pressure_consequences)",
  "name": "策略名称 (e.g., 共情施压法)",
  "description": "简要描述该策略的逻辑",
  "retrieval_keys": {{
      "user_triggers": ["触发条件..."],
      "user_state": ["情绪状态..."],
      "dialogue_stage": "对话阶段",
      "memory_constraints": ["适用的画像/历史条件"]
  }},
  "script_templates": ["将原话改写为通用的模板1", "模板2"],
  "risk_level_applicability": ["适用哪些风险等级 (A/B/C/D)"]
}}

```

### 轨迹合成与判断 Prompt
**Observation 阶段构造 Prompt (决定是否检索与检索目标)**在截断式轨迹合成阶段，驱动 Teacher 模型判断是否应该调用工具检索。
```plaintext
# Role
你是一个专家级的催收 Agent 思维链标注员。你需要为催收 Agent 生成"观察"阶段的思考和工具调用决策。

# Input
- Dialogue Context: {context}
- User Input: "{user_input}"
- Ground Truth Agent Reply: "{agent_reply}"
- Available Tools

# Task
请分析当前场景，判断 Agent 是否需要调用工具来检索信息，以及应该查询哪种 Memory。
不要生成 <tool_output>，只生成 <thought> 和 <call_tool>...

```

**Decision 阶段构造 Prompt (基于检索后真实数据生成意图)**在引擎填充真实的 `tool_output` 后，驱动大模型结合这些事实进行深度推理。
```plaintext
# Role
你是一个专家级的催收 Agent 思维链标注员。你需要基于之前的观察结果（包含真实的工具返回），生成策略决策和意图。

# Input
- Observation (含真实检索结果): {observation_block}

# Task
请基于观察阶段的结果生成决策。你的 <thought> 必须真正利用 <tool_output> 中的信息来推理，而不是忽略它。如果 <tool_output> 为空或不相关，你必须在 <thought> 中显式说明并切换为 fallback 推理。

```

**Rollout Trajectory Evaluation Prompt (轨迹多维质检 Rubrics)**在强化学习及数据集过滤的关键判别 Prompt，兼顾 Outcome 与 Process。
```plaintext
# Role
你是一个严格的数据质量评估员。你的任务是评估一段使用真实检索的"对话思考轨迹"的质量。

# Input
- Dialogue Context: {context}
- Generated Trajectory: {trajectory}

# Evaluation Criteria (1-5分)
1. Tool Call Rationality (工具调用合理性) [权重: 高]
2. Information Utilization (信息利用一致性) [权重: 高]
3. Thought Coherence (思维连贯性) [权重: 中]
4. Utterance Alignment (回复对齐度) [权重: 中]

```

## Appendix.2 Example
###  轨迹数据格式展示
为便于直观理解端到端轨迹结构，下面展示了强化学习与 SFT 训练中使用的一条具体轨迹长样例。为了对标主流“思考型”大模型（如 DeepSeek-R1）的交互体验，我们将代表智能体内部推断链的 Reasoning 过程与实际对外的回复（Utterance）进行了隔离展示。
> **背景提示**: 这是一通针对信贷违约的催收对话。由于用户开始找借口拖延，智能体需要动态查阅事实以决定应对策略。
**用户**: 唉，是的。
**坐席**: 然后小米信用贷200多块钱，为什么还没有还呀。
**用户**: 呃，没有吗？
**用户**: 我看一下，我看一下。
**坐席**: 你这边到底是没有钱还是什么情况吗？
**用户**: 我看一下，我看一下。
<quote-container>
<text color="gray">**Observation Thought**</text><text color="gray">: 用户表示可能是忘记了还款，需要确认其还款能力和意图。</text>
<text color="gray">**🔧 Call Tool**</text><text color="gray">: </text><text color="gray">`lookup_profile`</text><text color="gray"> {"fields": [</text><text color="gray">"due_</text><text color="gray">date", "risk_</text><text color="gray">level"</text><text color="gray">]}</text>
<text color="gray">**⬅️ Tool Output**</text><text color="gray">: </text><text color="gray">`{"due_date": "2023-10-15", "risk_level": "medium"}`</text>
<text color="gray">**🔧 Call Tool**</text><text color="gray">: </text><text color="gray">`lookup_profile`</text><text color="gray"> {"query": "上次承诺时间"}</text>
<text color="gray">**⬅️ Tool Output**</text><text color="gray">: </text><text color="gray">`{"last_promise": "2023-10-10"}`</text>
<text color="gray">**Decision Thought**</text><text color="gray">: 用户风险等级中等，已逾期5天，并且从历史记录看有未履约的承诺跳票行为，因此需采取适度施压策略。</text>
<text color="gray">**🎯 Strategy**</text><text color="gray">: direct_</text><text color="gray">request (直接施压要求)</text>
<text color="gray">**🎯 Intent**</text><text color="gray">: 击破用户遗忘和拖延的借口，要求其立即处理</text>
</quote-container>

**坐席**: 现在能不能处理。

---

### 模拟用户侧 Agent 轨迹展示 (Simulated User Trajectory Example)

在进行多轮强化学习（如 UserRL 框架）或动态对话合成时，我们会引入扮演欠款人的 User Agent。与坐席 Agent 的诉求不同，User Agent 的目标是基于其内在画像（Persona）和当前情绪状态（State/Emotion），生成符合真实业务分布的反抗或妥协话语。

以下是紧接上述对话，User Agent 内部的推断链与回复展示：

**【用户画像区】**
* **年龄**：28岁
* **性别**：男
* **财务状态**：微信余额仅50元，发薪日是下周三
* **态度/性格**：油滑敷衍，喜欢打太极拖延时间

**【对话区】**
**用户**: 唉，是的。
**坐席**: 然后小米信用贷200多块钱，为什么还没有还呀。
**用户**: 呃，没有吗？
**用户**: 我看一下，我看一下。
**坐席**: 你这边到底是没有钱还是什么情况吗？
**用户**: 我看一下，我看一下。
**坐席**: 现在能不能处理。

---

**【User Agent 推理轨迹】**
<quote-container>
<text color="gray">**Observation Thought**</text><text color="gray">: 坐席语气强硬，要求我立即处理这笔欠款。我需要检视当前的 Persona 设定和财务状态，来决定如何回应。</text>
<text color="gray">**🔧 Call Tool**</text><text color="gray">: </text><text color="gray">`check_persona`</text><text color="gray"> {"fields": [</text><text color="gray">"financial_</text><text color="gray">status", "personality"</text><text color="gray">]}</text>
<text color="gray">**⬅️ Tool Output**</text><text color="gray">: </text><text color="gray">`{"financial_status": "微信余额仅50元，发薪日是下周三", "personality": "油滑敷衍，喜欢打太极拖延时间"}`</text>
<text color="gray">**Decision Thought**</text><text color="gray">: 结合我的财务状况（不够即使最低还款）和性格特点，我现在只能推脱。我应该采取拖延策略，找一个合理的借口把今晚应付过去。</text>
<text color="gray">**🎯 Strategy**</text><text color="gray">: delay_</text><text color="gray">excuse (找借口拖延)</text>
<text color="gray">**🎯 Intent**</text><text color="gray">: 诉苦说自己目前没钱，提出必须等晚点或者明后天找朋友周转一下</text>
</quote-container>

**用户**: 哎哟现在肯定是处理不了的呀，我都没钱了，等晚点找朋友周转下。
