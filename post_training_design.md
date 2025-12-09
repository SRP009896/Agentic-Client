# Post-Training Data Generation Design: Agentic Trajectories

> **版本**: v1.0
> **目标**: 构建高质量的 SFT 数据集，训练模型习得 "Observation (Tool Use) -> Decision -> Utterance" 的 Agentic 能力。

## 1. 核心理念

我们要训练的不仅仅是一个对话模型，而是一个 **Agent**。它在开口说话（Utterance）之前，必须先进行隐式的思维链（Chain of Thought）和显式的工具调用（Tool Use）。

### 标准化轨迹格式 (Standardized Trajectory Format)

为了规范化模型的行为，我们定义一套严格的 Special Tokens 和流程：

```text
<observation>
  <thought>我需要确认用户的还款意愿和当前的财务状况。</thought>
  <call_tool name="lookup_profile">
    {"fields": ["financial_status", "risk_level"]}
  </call_tool>
  <tool_output>
    {"financial_status": "失业，无收入", "risk_level": "High"}
  </tool_output>
  <thought>用户处于高风险状态，且刚失业。查看一下历史沟通记录，看之前是否承诺过还款。</thought>
  <call_tool name="lookup_history">
    {"limit": 1, "focus": "promise_to_pay"}
  </call_tool>
  <tool_output>
    {"last_dialogue": "用户承诺于本周三还款，但未履约。"}
  </tool_output>
</observation>

<decision>
  <thought>用户失业且食言，信用度下降。策略应转为“施压”为主，但需保留一丝“协商”空间以获取还款承诺。</thought>
  <strategy>PRESSURE_WITH_NEGOTIATION</strategy>
  <intent>追问违约原因，强调征信后果</intent>
</decision>

<utterance>
我们需要利用 Teacher Model (e.g., DeepSeek V3) 将原始的 `(Context, Utterance)` 转化为上述的 `Standardized Trajectory`。

### Step 1: 原始数据切片
从 `src_data.csv` 中提取样本：
- **Input**: `Dialogue Context` (前 n 轮对话)
- **Target**: `Ground Truth Utterance` (真实回复)

### Step 2: 逆向工程 (Reverse Engineering Prompt)

我们需要设计一个强大的 Prompt，利用**双重视角 (Dual-Perspective)** 来推导中间过程：

1.  **先验判断 (Priori)**: 根据**用户当前的 Utterance**，判断是否有必要查阅信息？（例如：用户问"我还欠多少"，则*必须*查账）。
2.  **后验推断 (Posteriori)**: 根据**真实客服的 Utterance**，反推其回答中包含的信息来源。（例如：客服回答"您上周三承诺过"，则说明客服*一定*查阅了历史记录）。

**Prompt 结构草案**:

```markdown
# Role
你是一个专家级的对话数据标注员。你的任务是为一个催收 Agent 补全思维过程。

# Input
- **Context**: [对话历史...]
- **User Input**: "我最近确实困难..."
- **Ground Truth Agent Reply**: "王先生，您上次承诺周三还款..."
- **Available Tools**: [lookup_profile, lookup_history, ...]

# Task
请结合 User Input 和 Ground Truth Agent Reply 进行**双向推导**：
1. **Priori Check**: 用户的话是否触发了查询需求？
2. **Posteriori Check**: 客服的回答中是否隐含了只有通过查询才能获得的信息（如具体的承诺日期、欠款金额）？

如果任一检查为真，请生成相应的 `<call_tool>` 动作。

# Output Example
(参考上文的标准化格式)
```

### Step 3: 质量过滤 (Quality Filter)
并非所有真实回复都是完美的。我们需要第二轮 LLM 评分：
- **Logic Score**: 工具调用是否必要？思考过程是否逻辑自洽？
- **Alignment Score**: 推导出的 Decision 是否真的能生成 Target Utterance？

只有高分样本才进入最终训练集。

---

## 4. 训练策略 (Post-training)

- **Base Model**: 7B / 14B / 32B (e.g., Qwen2.5, DeepSeek-Coder)
- **Loss Masking**: 只在 `<call_tool>` (部分), `<decision>`, `<utterance>` 上计算 Loss，或者全量计算以学习思考过程。
- **Special Tokens**: 将 `<observation>`, `<call_tool>` 等加入 tokenizer。

## 5. 后续计划

1. **Prompt Iteration**: 调试 Teacher Prompt，确保生成的工具调用是"必要且准确"的，而不是胡乱调用。
2. **Data Synthesis**: 跑通小批量数据（100条）。
## 6. 进阶优化：RL 对齐 (Phase 2)

SFT 只能让模型学会"模仿"思考的格式，但模型可能会产生"幻觉"思考（例如：明明不需要查画像却乱查，或者查了但没用到）。为了解决这个问题，我们需要引入 RL。

### 6.1 Reward 设计 (Process Supervision)

我们需要对 **过程 (Process)** 和 **结果 (Outcome)** 分别打分：

---

## 7. 记忆更新机制 (Personal Knowledge Graph)

我们将 Memory 升级为 **个人知识图谱 (Personal Knowledge Graph, PKG)**，以支持更复杂的因果推理和博弈策略。

### 7.1 核心架构：Lightweight Textual Graph
为了兼顾表达能力和工程效率，我们不使用重型 Graph DB，而是采用 **"文本三元组 + 向量检索"** 的方案。

*   **存储格式**: List of Triples `(Head Entity, Relation, Tail Entity)`
    *   *Example*: `("用户", "职业", "外卖员")`, `("用户", "施压反应", "恐慌")`, `("承诺还款", "结果", "违约")`
*   **检索机制 (Graph RAG)**:
    为了充分利用图谱的结构信息（特别是因果链），我们将采用 **"混合检索 + 子图扩展" (Hybrid Retrieval + Subgraph Expansion)** 策略：

    1.  **语义检索 (Semantic Search)**:
        *   将三元组转化为文本 (e.g., "用户 施压耐受度 低") 并计算 Embedding。
        *   根据 Query 检索 Top-K 相关三元组。
        *   *目的*: 捕捉模糊的意图（如"用户怎么看威胁"）。

    2.  **关键词匹配 (Keyword Matching)**:
        *   对 Query 中的关键实体（金额、日期、人名）进行精确匹配。
        *   *目的*: 保证核心事实（如"5000元"）不丢失。

    3.  **子图扩展 (Subgraph Expansion) - 关键步骤**:
        *   对于检索到的每一个三元组 `(S, P, O)`，检查 `O` 是否作为 Subject 出现在其他三元组中。
        *   如果是，将这些"下一跳"三元组也加入上下文。
        *   *Example*: 检索到 `("10月1日通话", "结果", "承诺还款")` -> 自动扩展出 `("承诺还款", "状态", "违约")`。
        *   *目的*: **还原事件的因果链条**，这是图谱相对于文档检索的核心优势。

    4.  **上下文生成**:
        *   将扩展后的子图转化为自然语言描述，作为 `<tool_output>` 返回给 Agent。

### 7.2 训练数据构建 (Memory Extraction)
我们需要修改 `memory_precomputer.py`，使其不仅仅生成 JSON，而是提取三元组。

**Input**:
-   Dialogue History
-   Metadata

**Target (LLM Extraction)**:
-   **Entities**: 识别关键实体（人、事件、属性）。
-   **Relations**: 识别实体间的关系（因果、属性、时序）。

**Prompt 示例**:
```text
请从对话中提取关键信息，构建用户的个人知识图谱。请输出三元组列表：
1. (用户, 职业, 外卖员)
2. (用户, 施压耐受度, 低)
3. (上次通话, 结果, 承诺还款)
```

### 7.3 动态更新 (Listener Agent)
在 RL 阶段，Listener Agent 负责维护这个图谱：
1.  **Add Node/Edge**: 发现新信息。
2.  **Update Edge**: 修正旧信息（如：职业变更）。
3.  **Merge Nodes**: 实体对齐。

### 7.4 技术选型 (Technology Selection)

考虑到系统的**可扩展性**与**训练效率**的平衡，我们建议采用双轨制方案：

1.  **RL 训练阶段 (Simulation Env)**: **NetworkX + FAISS**
    *   *特点*: 纯内存操作，极低延迟。
    *   *理由*: RL 训练需要跑数百万个 Step，任何额外的 I/O 开销（如数据库连接、框架封装层）都会成为瓶颈。对于单用户的几十条三元组，NetworkX 足够高效。

2.  **生产/推理阶段 (Production)**: **LlamaIndex + Graph Store**
    *   *特点*: 标准化的 Graph RAG 实现，支持持久化。
    *   *理由*: LlamaIndex 的 `KnowledgeGraphIndex` 完美封装了"混合检索"和"子图扩展"逻辑，且支持 Neo4j/Nebula 等图数据库后端，具备极强的横向扩展能力。
    *   *迁移*: 从 NetworkX 到 LlamaIndex 的逻辑迁移非常平滑（数据结构一致）。

---

## 8. 数据构造策略：SFT vs RL (Memory Construction)

您提到的"Memory 数据如何构造"是一个核心问题。针对 SFT 和 RL 两个阶段，我们采用完全不同的策略：

### 8.1 SFT 阶段：合成记忆 (Synthesized Memory)
在 SFT 阶段，我们的目标是让模型学习 **"Observation -> Decision -> Utterance"** 的映射关系。
-   **核心矛盾**：真实的 `Ground Truth Utterance` 是固定的。如果我们去查真实的数据库，返回的结果可能与 `Utterance` 不匹配（例如：数据库说欠款5000，但客服当时口误说了6000）。
-   **解决方案**：**Teacher Model "脑补" (Hallucination)**。
    -   我们不查库，而是让 Teacher Model 根据 `Context` 和 `Agent Reply` **逆向生成** `<tool_output>`。
    -   *例子*：客服说"您欠了5000"，Teacher Model 就生成 `<tool_output>{"amount": 5000}</tool_output>`。
    -   **优势**：保证了 `<tool_output>` 与 `<utterance>` 的绝对逻辑一致性，模型能学到完美的推理链路。
    -   **结论**：SFT 不需要构建真实的 Memory 数据库，只需要在 Prompt 中生成即可。

### 8.2 RL 阶段：真实环境 (Real Environment)
在 RL 阶段，模型是自由生成的，没有 Ground Truth Utterance 约束。
-   **需求**：模型输出 `<call_tool>` 时，必须得到一个真实的反馈。
-   **解决方案**：**构建 Mock Environment**。
    -   我们需要基于 `src_data.csv` 的元数据（如 `total_amount`, `due_date` 等列）构建一个真实的 `UserMemory` 对象。
    -   当模型 Call Tool 时，系统查询这个对象并返回真实值。
    -   **一致性要求**：此时要求多轮对话中的 Memory 状态必须全局一致。

### 总结
-   **SFT**: 用 **"生成的 Memory Slice"** (为了逻辑自洽)。
-   **RL**: 用 **"真实的 Memory State"** (为了环境交互)。

---

## 9. 训练实施方案 (Training Implementation Strategy)

正如您所见，SFT 和 RL 在工程复杂度上差异巨大。

### 9.1 Phase 1: SFT (Supervised Fine-Tuning)
SFT 的核心是将我们生成的 `filtered_trajectories.jsonl` 转化为模型可读的格式。

-   **复杂度**: 低。主要是数据格式转换和训练脚本配置。
-   **数据格式**:
    ```json
    {
      "messages": [
        {"role": "user", "content": "Context... \n User Input..."},
        {"role": "assistant", "content": "<observation>...</observation><decision>...</decision><utterance>...</utterance>"}
      ]
    }
    ```
-   **基座模型**: 推荐 Qwen2.5-7B-Instruct 或 DeepSeek-Coder-V2-Lite-Instruct (支持长 Context 和 Code 能力)。
-   **训练框架**: LLaMA-Factory (开箱即用，支持 LoRA/QLoRA)。

### 9.2 Phase 2: RL (Reinforcement Learning)
RL 的核心是让模型在"环境"中试错，并根据 Reward 优化策略。

-   **复杂度**: 高。涉及 Environment 交互、Reward 计算、策略更新。
-   **算法选择**:
    1.  **PPO (Proximal Policy Optimization)**: 传统强项，但对超参敏感，显存占用大（需要 4 个模型副本：Actor, Critic, Ref, Reward）。
    2.  **GRPO (Group Relative Policy Optimization)**: **强烈推荐**。DeepSeek-R1 背后的算法。
        -   *优势*: 不需要 Critic Model (省一半显存)，不需要训练 Reward Model (直接用规则/LLM 打分)，对超参不敏感。
        -   *适合场景*: 我们的 Reward 很多是基于规则的 (Format, Tool Call Validity)，非常适合 GRPO。

-   **环境 (Environment) 实现**:
    -   我们需要实现一个 `Gym-like` 的环境类 `CollectionEnv`。
    -   `step(action)`: 接收 `<call_tool>` 或 `<utterance>`。
    -   `observation`: 返回 Tool Output 或 User Reply (模拟)。

-   **Reward Function 细节**:
    -   `r_format`: XML 解析成功 +1，失败 -1。
    -   `r_tool`: 查了必要信息 +0.5，查了冗余信息 -0.2。
    -   `r_outcome`: 最终回复与 Ground Truth 的语义相似度 (用 BERTScore 或 LLM 打分)。

---

## 10. Advanced RLAIF & Memory Design (Deep Dive)

既然您有 **8卡 H20** 这样强大的算力，并且计划部署 **Qwen2.5-32B** 作为 Reward Model，我们的设计可以更加激进和精细。

### 10.1 Advanced Memory Architecture (The "Brain")

根据您的指导，我们将 Memory 升级为三个核心板块，并引入 **Memory Agent (Listener)** 负责动态维护。

#### A. Memory Components (State Representation)
在 RL 环境中，State $S_t$ 由以下三部分组成：

1.  **User Profile (长期画像 & 策略历史)**
    *   **Static**: 姓名、身份证、风险等级、债务详情。
    *   **Dynamic Strategy History**: 记录了"对该用户用过什么策略，效果如何"。
        *   *Example*: `{"date": "2023-10-01", "strategy": "emotional_appeal", "outcome": "failed", "user_reaction": "indifferent"}`
        *   *作用*: Agent 查阅此信息后，可以避免重复无效策略。

2.  **Short-term Context (短期上下文)**
    *   当前对话的完整 Log。
    *   用户当前的情绪状态 (State Variable)。

3.  **Global Strategy Library (全局策略库 - Read Only)**
    *   这是一个静态的知识库，存储了所有可用的 Standard Operating Procedures (SOP)。
    *   **Structure**:
        *   `Micro-Strategies`: 单轮话术 (e.g., "身份核验", "施压-征信警告").
        *   `Macro-Strategies`: 多轮路径 (e.g., "先软后硬", "谈判-分期").
    *   **Retrieval**: Agent 通过 `check_policy(intent="...")` 从这里检索最佳实践。

#### B. Memory Agent (The Listener)
这是一个轻量级的 Agent，在 RL 训练中充当 **State Transition Function** 的一部分。

*   **Trigger**: 每当 Speaker Agent 完成一轮对话 (Utterance) 后。
*   **Action**: `update_memory(observation, user_reaction)`
*   **Logic**:
    1.  解析 User Input，提取新信息 (e.g., "我失业了") -> 更新 `Profile.income_status`。
    2.  评估上一轮 Strategy 的效果 -> 追加到 `Profile.strategy_history`。
*   **Implementation**: 在 RL 环境中，我们可以用一个简单的 **Rule-based Updater** 或者 **Small LLM** 来模拟这个 Memory Agent，确保每一轮 Episode 的 State 都在动态演进。

### 10.3 Training Optimization: Pre-computed Snapshots (您的核心洞察)
您提到的"批量更新"非常精准。由于我们采用 **Single-Turn GRPO**（单轮次优化），我们不需要在训练时实时运行 Memory Agent。

*   **Strategy**: **Offline Pre-computation (离线预计算)**。
*   **Process**:
    1.  遍历 `src_data.csv` 的每一条对话。
    2.  使用 Memory Agent 的逻辑（规则/LLM）从 Turn 0 跑到 Turn N。
    3.  为每一个 Turn 保存一个 **Memory Snapshot**。
*   **Result**:
    *   训练数据变为：`(Context_T, Memory_Snapshot_T) -> Target_T`。
    *   **RL Environment** 变得极简：`reset()` 时直接加载对应的 Snapshot，不需要动态计算 State Transition。
    *   **Efficiency**: 极大提升训练速度，避免了在 GPU 上反复跑 Memory Update 的开销。

#### D. Revised Data Construction (Hybrid)
为了支持上述结构，我们的构造逻辑调整为：
*   **Strategy History**: 基于 CSV 的 `collect_way` (催收方式) 和 `me_answer_sentences_cnt` (我方回复数) 伪造一些历史策略记录。
*   **Global Library**: 手写一个包含 10-20 条常用催收策略的 JSON 文件作为 Mock 库。

---
  "script_templates": [
    "我非常理解您现在的处境，确实不容易。但是欠款已经逾期X天了，再不处理会影响...",
    "困难是暂时的，但征信是一辈子的。能不能先周转一下..."
  ],
  "risk_level_applicability": ["B", "C"] // 适用客群
}
```

### 11.2 Synthesis Pipeline (合成流水线)
我们将使用 LLM 从高质量对话中**抽象**出策略。

1.  **Data Selection**: 筛选 `src_data.csv` 中 `collect_way` 明确且对话轮数 > 5 的样本。
2.  **Abstraction Prompt (Teacher Model)**:
    *   **Input**: 完整对话 Log。
    *   **Instruction**: "分析催收员在对话中使用的核心策略。将其抽象为通用的 SOP 条目，包含意图、触发条件和话术模板。"
    *   **Output**: JSON List of Strategies.
3.  **Aggregation & Deduplication**:
    *   LLM 生成的策略会有大量重复（如"身份核验"会出现 1000 次）。
    *   **Clustering**: 使用 Embedding 对生成的策略进行聚类。
    *   **Merging**: 对每一类策略进行合并，生成一个标准 SOP。
4.  **Human Review (您的工作)**:
    *   输出 `raw_strategy_library.json`。
    *   人工清洗、润色、确认风险等级适用性。
    *   最终产出 `final_strategy_library.json`。

### 10.2 RLAIF Reward Design (with Qwen2.5-32B)
利用 32B 模型作为 **"超级裁判"**，我们可以实现细粒度的 **Step-level Reward**。

我们将 Reward 分为三个部分，加权求和：$R_{total} = w_1 R_{logic} + w_2 R_{consistency} + w_3 R_{outcome}$

#### A. Logic Reward ($R_{logic}$) - 评判"想得对不对"
*   **Input**: Context + Generated `<observation>` & `<decision>`
*   **Judge (32B Model)**: 
    > "Given the user's question '{user_input}', did the agent check the necessary information? Did it check unnecessary info? Is the decision strategy appropriate for the risk level?"
*   **Output**: 1-5 分。
*   **微操细节**: 
    *   **Missing Info Penalty**: 用户问金额，没查 `lookup_profile` -> **-1.0** (重罚)。
    *   **Redundant Info Penalty**: 用户只是打招呼，却查了祖宗十八代 -> **-0.2** (轻罚)。

#### B. Consistency Reward ($R_{consistency}$) - 评判"言行一致"
*   **Input**: Generated `<tool_output>` + Generated `<utterance>`
*   **Judge (32B Model)**:
    > "The agent found the debt is 5000. But in the utterance, it said 'You owe 6000'. Is this consistent?"
*   **Output**: Binary (0/1) 或 Score。
*   **目的**: 消除幻觉，确保 Agent 说的话都有数据支撑。

#### C. Outcome Reward ($R_{outcome}$) - 评判"说得好不好"
*   **Input**: Generated `<utterance>` + Ground Truth Agent Reply
*   **Judge (32B Model)**:
    > "Compare the semantic meaning and tone. Ground Truth: '...'. Generated: '...'. Are they conveying the same intent with similar professional tone?"
*   **Output**: 1-5 分。
*   **优势**: 比 BERTScore 更懂"语气"和"催收术语"。

### 10.3 训练架构图
```mermaid
graph TD
    A[Context] --> B(Policy Model 7B/14B);
    B -->|Generate Trajectory| C{Environment};
    C -->|Return Tool Output| B;
    B -->|Generate Utterance| D[Completed Trajectory];
    
    D --> E[Reward Model (Qwen2.5-32B)];
    F[Ground Truth Data] --> E;
    
    E -->|Calculate R_logic| G[Reward Score];
    E -->|Calculate R_consistency| G;
    E -->|Calculate R_outcome| G;
    
    G -->|GRPO Update| B;
```
