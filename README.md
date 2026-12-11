**中文** | [English](README_EN.md)

# memsearch：带记忆压缩的多跳搜索 Agent（数据 → SFT → GRPO → 评测）

一句话：让一个 4B~8B 的小模型学会用本地维基检索回答多跳问题，并且在任务变长（一次要回答 8、16 个问题）时不被上下文撑爆。做法是每一步让模型自己写一段 `<memory>`，旧的对话历史直接丢掉，再用强化学习教它"该记什么"。

训练框架用字节开源的 [verl](https://github.com/volcengine/verl)（最新版的 `ToolAgentLoop` + 自己写的搜索工具）。

## 现在的状态（先看这个）

**代码全部写完，CPU 上能测的都测过了。GPU 上的训练一步都还没跑，所以本仓库目前没有任何实验数字。**

| 已经验证（CPU，24 个测试全过） | 还没验证（必须上 GPU） |
|---|---|
| 核心逻辑：解析、打分、奖励、两种上下文模式 | 真实 Qwen3 模型的训练和推理 |
| 两个 agent loop 接在**真实的 verl 类**上跑通（模型用规则策略冒充） | vLLM rollout、显存和速度 |
| SFT 数据能被 verl 的 `MultiTurnSFTDataset` 正确读取，loss 只算在 assistant 上 | 真实 Qwen3 chat template 下的 token 拼接检查 |
| 训练脚本里每个参数名都对照 verl 的配置校验过 | HuggingFace 数据和索引的下载（这里的网络连不上 HF） |
| 检索服务（HTTP、动态批处理、Flat → IVF 索引转换） | E5 在 2100 万段维基上的真实检索效果 |
| 整条流水线在玩具数据上端到端跑通 | 所有超参数（都是按经验给的初值） |

租到卡之后按 [docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md) 一步步来，第一步是一个十几分钟的冒烟测试，专门用来尽早暴露右边这一列的问题。

## 一分钟体验（不需要 GPU）

```bash
pip install -e ".[test]"
bash scripts/smoke_cpu.sh        # 用内置的虚构小世界 + 规则策略，把整条流水线跑一遍
python -m pytest -q              # 装了 verl 的话会连 verl 集成测试一起跑
```

`smoke_cpu.sh` 打印的数字是规则策略的，没有任何意义，只说明数据流是通的。跑完去 `/tmp/memsearch_smoke` 看每个阶段的输入输出长什么样，这是读懂项目最快的方式。

## 项目五个环节

| 环节 | 做什么 | 代码 |
|---|---|---|
| 数据 | 多跳问答拼成多目标长任务，按通过率筛题，教师模型造轨迹 | `memsearch/data/` |
| 模型 | Qwen3-4B-Instruct + 本地 E5 维基检索 + verl agent loop | `memsearch/verl_ext/`、`memsearch/retrieval/` |
| 算法 | SFT 冷启动 → GRPO（答案 F1 + 格式分）→ 记忆压缩 | `memsearch/reward.py`、`memsearch/episode.py` |
| 测评 | 5 个数据集的 EM/F1，任务长度 1/4/8/16 的掉点曲线，过程指标 | `memsearch/eval/` |
| 调优 | 规则化的 bad case 归因，每类对应一个可调的旋钮 | `memsearch/eval/badcase.py` |

## 核心设计：模型每一步输出什么、能看到什么

模型每一步固定输出两段（定义在 `memsearch/prompts.py`）：

```
<memory>
Q1: 导演是 X，还缺 X 的出生地。Q2: 已确定答案 1998。
</memory>
<tool_call>
{"name": "search", "arguments": {"query": "X director birthplace"}}
</tool_call>
```

全部问题答完时，第二段换成 `<answer>`，每个问题一行。

两种上下文模式，**唯一的区别是下一步模型能看到什么**：

```
full（基线）                                memory（创新点）
system                                      system
user: 任务（k 个问题）                       user: 任务（k 个问题）
assistant: memory₁ + 搜索₁                        + 上一步的 memory
tool: 检索结果₁                                   + 上一步的检索结果
assistant: memory₂ + 搜索₂                  （更早的内容全部丢弃）
tool: 检索结果₂
...（一直变长）
```

- full 模式：上下文随步数线性增长。16 个问题大约要 40 多步，每步进来约 500 token 的文档，很快超过训练时见过的长度。
- memory 模式：上下文大小基本恒定。代价是没写进 `<memory>` 的信息就永远丢了，所以"记什么"变成了模型必须学会的技能。

两种模式共用同一套提示词、同一个搜索工具、同一批 SFT 轨迹、同一个奖励函数。这样对比出来的差距只能来自上下文管理，这是做消融实验的基本要求。

### memory 模式怎么接进 GRPO（面试最可能被追问的点）

普通的多轮 RL 把整条轨迹当成一个越来越长的 token 序列，工具返回的 token 用 mask 盖住不算 loss。memory 模式每一步都重建上下文，轨迹不再是一个连续序列。

做法（`memsearch/verl_ext/agent_loops.py` 里的 `MemorySearchAgentLoop`）：一条 T 步的轨迹拆成 T 个独立的 `(prompt, response)` 片段，`run()` 返回一个列表。verl 新版 trainer 原生支持这种"一条轨迹多段输出"：只用最后一段的奖励在组内算优势，再把同一个优势值广播给这条轨迹的每一段。

效果是：第 3 步漏记了一个关键事实 → 最后答错 → 整条轨迹优势为负 → 第 3 步写的那段 memory 被压低概率。模型没有任何"该记什么"的监督信号，全靠最终答案的对错反推。

## 每个阶段在做什么，以及为什么

### 1. 数据（`scripts/10_build_sft_data.sh`、`scripts/30_build_rl_data.sh`）

**原料**：HotpotQA、2WikiMultiHopQA、MuSiQue 的训练集。三个都是多跳题，但风格不同（HotpotQA 偏自然，2Wiki 是模板生成的、推理链严格，MuSiQue 最难、防捷径），混在一起防止模型只学会一种题型。训练集对半切开，一半给 SFT、一半给 RL，两个阶段的题不重叠。

**拼成多目标任务**（`compose.py`）：把 k 个互不相关的问题拼成一个任务。原因：单个多跳题只要搜 2~4 次，上下文根本不会爆，记忆机制没有用武之地。拼起来之后轨迹长度随 k 线性增长，模型回答第 4 题时还得记着第 1 题的答案。训练用 k=1~4，测试外推到 8 和 16。

**按通过率筛题**（`passrate.py`），用两次，目的不同：

| 时机 | 用哪个模型 | 留下哪些题 | 为什么 |
|---|---|---|---|
| 造 SFT 数据前 | 基座模型 | 通过率 ≤ 0.75 | 基座随便就能答对的题，教师轨迹再好也教不了新东西 |
| 造 RL 数据前 | SFT 后的模型 | 0 < 通过率 < 1 | GRPO 的优势是组内相对值。一组轨迹全对或全错时优势全是 0，这道题白白烧算力 |

**教师造轨迹**（`gen_teacher.py`）：强模型在真实检索环境里、以 memory 模式做题。只留同时满足这些条件的轨迹：全部答对、每步格式合法、没有重复搜索、至少搜过一次、memory 没有超长。被拒的原因会统计出来，本身就是一份教师模型的 bad case 报告。

教师用 memory 模式做题有一个好处：它每一步也只能看到自己写的 memory，所以它写下的 memory 天然是"只靠这段话就能继续做下去"的记忆。

**一批轨迹出两份 SFT 数据**（`build_sft.py`）：
- memory 版：每一步一条样本，输入是"任务 + 上一步 memory + 上一步检索结果"。训练时看到的上下文必须和推理时一模一样，推理时旧历史已经丢了，训练样本里就不能有。
- full 版：整条轨迹一条样本，标准多轮工具调用对话。

### 2. 模型和检索

- **学生模型**：默认 `Qwen/Qwen3-4B-Instruct-2507`。它是纯非思考版本，不会输出 `<think>`，省 token 也省掉了模板里处理思考内容的麻烦。换 `Qwen/Qwen3-8B` 时要设 `ENABLE_THINKING=false`。
- **检索**：`intfloat/e5-base-v2` + 2018 版维基（2100 万段，每段约 100 词），每次返回 3 段。全部本地跑，没有 API 费用，也保证实验可复现（在线搜索引擎的结果每天都在变）。
- **检索服务**（`retrieval/server.py`）做了动态批处理：rollout 时几百条轨迹并发，每条一次只发一个 query，服务端把 10ms 内到的请求攒成一批再编码和检索。
- **索引**：作者公开的 Flat 索引约 64GB，暴力检索必须放 GPU。`build_index.py convert` 把它转成 IVF-SQ8（约 16GB），CPU 上就能毫秒级检索，训练时 GPU 全留给模型，代价是召回略降。

### 3. 算法

**SFT 冷启动**（`scripts/20_train_sft.sh`）：目的不是刷分，是让模型稳定输出合法格式、学到"先找桥接实体再搜下一跳"的基本套路。没有这一步，RL 一开始几乎拿不到非零奖励，学不动。

**GRPO**（`scripts/31_train_grpo.sh`）：同一个任务采样 8 条轨迹，用组内平均分做基线，不需要训练 critic。

**奖励**（`reward.py`）：

```
reward = 0.8 × 答案分 + 0.2 × 格式分
答案分 = k 个问题的平均 F1
格式分 = 给出了完整的 <answer> 才有分，分值是格式正确的步数占比
```

- 用 F1 而不是 EM：多目标任务本来就有部分分（答对 4 题里的 3 题），F1 再给一层部分分，信号更稠密。评测时 EM 和 F1 都报。
- 格式分权重只有 0.2：它的作用是防止模型格式崩掉后完全拿不到信号。权重大了模型会只保格式不管对错。
- 重复搜索惩罚默认关闭，留作 bad case 分析之后再打开的旋钮（`configs/agent_loops.yaml` 里的 `repeat_penalty`）。

### 4. 评测（`scripts/40_eval.sh`、`scripts/41_report.sh`）

- **标准单题评测**：NQ、HotpotQA、2Wiki、MuSiQue、Bamboogle 各抽 500 题（Bamboogle 只有 125 题）。NQ 是单跳题，Bamboogle 是完全没在训练里出现过的数据集，用来看泛化。
- **长程扩展评测**：固定抽 320 道多跳题，分别按每任务 1、4、8、16 题打包成四个文件。四个文件是**同一批问题**，所以准确率随 k 的下降只能归因于任务变长。这是证明记忆机制有用的核心实验。
- **过程指标**：平均轮数、搜索次数、峰值上下文长度、格式错误率、重复搜索率。
- 评测时的提示词用学生模型自己的 chat template 在本地渲染，和 verl 训练时逐 token 一致。

要跑的对比（数字等实验出来再填）：

| 模型 | 模式 | 单题 EM/F1 | k=1 | k=4 | k=8 | k=16 | 峰值上下文 |
|---|---|---|---|---|---|---|---|
| 基座 | full | | | | | | |
| SFT | full | | | | | | |
| SFT | memory | | | | | | |
| SFT + GRPO | full | | | | | | |
| SFT + GRPO | memory | | | | | | |

### 5. 调优：bad case 分析（`eval/badcase.py`）

对每一道答错的题，沿着"证据链"归因：轨迹有没有正常结束 → 证据有没有被搜到 → 有没有被记下来 → 有没有一路带到最后。

| 类别 | 含义 | 对应的调法 |
|---|---|---|
| `context_overflow` | 上下文超长 | full 模式的结构性问题，引出 memory |
| `budget_exhausted` | 步数用完还没作答 | 步数预算、重复搜索惩罚 |
| `format_break` | 格式崩了，轨迹中断 | SFT 数据量、格式分权重 |
| `no_search` | 没搜就答 | 收紧通过率过滤 |
| `retrieval_miss` | 搜了但证据没出现 | query 质量（RL）、检索器 |
| `evidence_ignored` | 证据出现了但没记进 memory | 记忆写入 |
| `memory_lost` | 记下过，后来丢了 | 记忆保持，memory + RL 直接针对的失败 |
| `wrong_extraction` | 最终 memory 里有答案却答错 | 作答格式、答案归一化 |

归因用"标准答案字符串有没有出现在文本里"来近似，是启发式的。报告每一类都附原始样例，结论要抽样人工核对。

## 我替你做的决定

你说尽量别问，下面这些是我自己定的，都可以改：

| 决定 | 选了什么 | 理由 | 在哪改 |
|---|---|---|---|
| 学生模型 | Qwen3-4B-Instruct-2507 | 纯非思考版，最省事，租卡成本最低 | `scripts/env.sh` 的 `MODEL_PATH` |
| 输出格式 | `<memory>` + hermes 风格 `<tool_call>` | hermes 是 Qwen 模板和 verl 解析器的原生格式 | `prompts.py` |
| memory 模式的状态放哪 | 拼进 user 消息 | 每步是干净的单轮样本，SFT 时 loss 只算在当前这一步上 | `prompts.py`、`episode.py` |
| 基线和 memory 是否共用轨迹 | 共用 | 消融只改一个变量，教师费用也省一半 | `build_sft.py` |
| 奖励在哪算 | agent loop 内部 | 需要每步的格式和搜索记录，在这里最容易拿到 | `agent_loops.py` |
| 步数预算 | 每题 3 步 + 2 步，并把"已用几步"告诉模型 | memory 模式下模型数不出自己走了几步 | `HarnessConfig` |
| 问答数据来源 | FlashRAG 统一格式 | 五个数据集一套解析 | `data/download.py` |
| 语料和索引 | Search-R1 作者公开的 wiki-18 + E5 索引 | 省掉自己编码 2100 万段的 GPU 时间 | `data/download.py` |
| 索引类型 | IVF16384,SQ8，nprobe=64 | CPU 检索，GPU 留给训练 | `scripts/01_download.sh` |
| 教师模型 | 任意 OpenAI 兼容接口，默认填了通义的地址 | 你手上有什么用什么，也可以本机起一个大模型 | `scripts/env.sh` |
| 日志 | 默认 tensorboard | 离线可用，国内机器连 wandb 不稳 | `scripts/env.sh` 的 `LOGGER` |
| verl 版本 | 固定到 commit `bb7ae42a` | verl 接口变得快，固定版本保证脚本可用 | `scripts/00_setup_env.sh` |

没做的：rsi（按约定不做）；ARPO 备选方案没有实现。

## 目录

```
memsearch/
  prompts.py      协议：提示词、工具 schema、两种模式的上下文渲染
  parsing.py      解析模型一步的输出，给出格式错误码
  scoring.py      答案归一化、EM、F1
  reward.py       轨迹级奖励
  episode.py      一个任务的状态机（训练、造数据、评测三处共用）
  llm.py          verl 之外用的模型后端（chat 接口 / 本地模板 + completions / 测试用）
  runner.py       并发跑任务，支持断点续跑
  retrieval/      语料访问、E5 + FAISS、HTTP 服务、客户端、玩具语料
  data/           下载、拼任务、通过率过滤、教师轨迹、SFT 和 RL 数据
  eval/           评测集、评测、对比表、bad case
  verl_ext/       verl 的搜索工具和两个 agent loop
configs/          verl 的工具配置和 agent loop 注册表
scripts/          00~41 按顺序跑的 GPU 脚本，外加 CPU / GPU 两个冒烟测试
tests/            24 个 CPU 测试
docs/GPU_RUNBOOK.md   租卡后的操作手册
```

## 参考

- [verl](https://github.com/volcengine/verl)：训练框架
- [MEM1](https://arxiv.org/abs/2506.15841)（[代码](https://github.com/MIT-MI/MEM1)）：记忆压缩和多目标任务的思路来源
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)：搜索 Agent 的 RL 设计参考，语料和索引的来源
- [FlashRAG datasets](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets)：统一格式的问答数据
