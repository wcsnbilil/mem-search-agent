**中文** | [English](README_EN.md)

# memsearch

用 4B 到 8B 的小模型做多跳搜索问答。检索是本地的维基百科，训练框架是 [verl](https://github.com/volcengine/verl)。

问题在长任务上。一个任务里放 8 个、16 个问题时，搜索结果很快把上下文塞满。这里的做法是让模型每一步写一段 `<memory>`，旧的对话历史直接丢掉，下一步只看任务、上一步的 memory 和上一步的搜索结果。该记什么没有标注，靠 GRPO 从最终答案的对错里学。思路来自 [MEM1](https://arxiv.org/abs/2506.15841)。

流程是造数据、SFT、GRPO、评测，四步都在这个仓库里。

## 状态

代码写完了，CPU 上 24 个测试全过。正式的 GPU 训练还没跑，所以下面的结果表是空的。

CPU 上测过的：

- 解析、打分、奖励、两种上下文模式
- 两个 agent loop 接在真实的 verl 类上能跑通（模型用规则策略代替）
- SFT 数据能被 verl 的 `MultiTurnSFTDataset` 读取，loss 只算在 assistant 上
- 训练脚本里的参数名都对着 verl 的配置校验过
- 检索服务：HTTP、动态批处理、Flat 转 IVF
- 整条流水线在玩具数据上端到端跑通

要上 GPU 才能确认的：

- 真实 Qwen3 的训练和推理，vLLM rollout 的显存和速度
- 真实 Qwen3 chat template 下的 token 拼接检查
- E5 在 2100 万段维基上的检索效果
- 超参数，现在都是初值

上 GPU 的步骤在 [docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md)。

## 快速试一下

不需要 GPU。

```bash
pip install -e ".[test]"
bash scripts/smoke_cpu.sh
python -m pytest -q
```

`smoke_cpu.sh` 用一个虚构的小语料和规则策略把整条流水线跑一遍。打印的数字没有意义，只说明数据流是通的。每个阶段的输入输出在 `/tmp/memsearch_smoke`。

装了 verl 的话，pytest 会把 verl 的集成测试一起跑。

## 模型每一步输出什么

每一步固定两段，定义在 `memsearch/prompts.py`：

```
<memory>
Q1: 导演是 X，还缺 X 的出生地。Q2: 已确定答案 1998。
</memory>
<tool_call>
{"name": "search", "arguments": {"query": "X director birthplace"}}
</tool_call>
```

问题都答完时，第二段换成 `<answer>`，每个问题一行。

## 两种上下文模式

```
full（基线）                                memory
system                                      system
user: 任务（k 个问题）                       user: 任务（k 个问题）
assistant: memory₁ + 搜索₁                        + 上一步的 memory
tool: 检索结果₁                                   + 上一步的检索结果
assistant: memory₂ + 搜索₂                  （更早的内容都丢掉）
tool: 检索结果₂
...（一直变长）
```

full 模式的上下文随步数变长。16 个问题大约要 40 多步，每步进来约 500 token 的文档，很快超过训练时见过的长度。

memory 模式的上下文大小基本不变。没写进 `<memory>` 的信息就丢了，所以模型得学会记什么。

两种模式用同一套提示词、同一个搜索工具、同一批 SFT 轨迹、同一个奖励。两边的差距只来自上下文怎么管。

## memory 模式怎么接进 GRPO

普通的多轮 RL 把一条轨迹当成一个越来越长的 token 序列，工具返回的 token 用 mask 盖住。memory 模式每一步都重建上下文，轨迹不是一个连续序列，这个办法用不了。

`memsearch/verl_ext/agent_loops.py` 里的 `MemorySearchAgentLoop` 把一条 T 步的轨迹拆成 T 个独立的 `(prompt, response)`，`run()` 返回一个列表。verl 的 trainer 支持一条轨迹返回多段输出：用最后一段的奖励在组内算优势，再把这个优势给这条轨迹的每一段。

比如第 3 步漏记了一个事实，最后答错，整条轨迹的优势是负的，第 3 步写的那段 memory 的概率就被压低。

## 数据

脚本是 `scripts/10_build_sft_data.sh` 和 `scripts/30_build_rl_data.sh`。

原始数据是 HotpotQA、2WikiMultiHopQA、MuSiQue 的训练集。HotpotQA 的问法自然一些，2Wiki 是模板生成的，MuSiQue 最难。三个混着用，免得模型只会一种题型。每个训练集对半分，一半给 SFT，一半给 RL。

`compose.py` 把 k 个不相关的问题拼成一个任务。单个多跳题只要搜 2 到 4 次，上下文不会满，记忆用不上。拼起来以后轨迹长度随 k 增长，模型答第 4 题时还得记着第 1 题的答案。训练用 k=1 到 4，测试用到 8 和 16。

`passrate.py` 按通过率筛题，用两次：

| 什么时候 | 用哪个模型 | 留下的题 | 原因 |
|---|---|---|---|
| 造 SFT 数据前 | 基座模型 | 通过率 ≤ 0.75 | 基座已经会的题，教师轨迹教不了新东西 |
| 造 RL 数据前 | SFT 后的模型 | 0 < 通过率 < 1 | GRPO 的优势是组内相对值，一组全对或全错时优势都是 0 |

`gen_teacher.py` 让一个强模型在真实检索环境里用 memory 模式做题。留下的轨迹要全部答对、每步格式合法、没有重复搜索、至少搜过一次、memory 不超长。被拒的原因会统计出来。教师每一步也只能看到自己写的 memory，所以它写的 memory 够下一步接着用。

`build_sft.py` 从同一批轨迹出两份 SFT 数据。memory 版每一步一条样本，输入是任务、上一步 memory、上一步检索结果，和推理时看到的一样。full 版一条轨迹一条样本，是标准的多轮工具调用对话。

## 模型和检索

学生模型默认是 `Qwen/Qwen3-4B-Instruct-2507`。它不输出 `<think>`，省 token。换成 `Qwen/Qwen3-8B` 时要设 `ENABLE_THINKING=false`。

检索用 `intfloat/e5-base-v2` 和 2018 版维基，2100 万段，每段约 100 词，每次返回 3 段。全在本地跑，不花 API 的钱，结果也不会像在线搜索那样每天变。

`retrieval/server.py` 做了动态批处理。rollout 时几百条轨迹并发，每条一次只发一个 query，服务端把 10ms 内到的请求攒成一批再编码和检索。

公开的 Flat 索引约 64GB，要放 GPU 上才够快。`build_index.py convert` 把它转成 IVF-SQ8，约 16GB，CPU 上几毫秒一次，GPU 留给模型。召回会低一点。

## 训练

SFT（`scripts/20_train_sft.sh`）是为了让模型稳定输出合法格式，学会先找桥接实体再搜下一跳。不做这一步，RL 一开始几乎拿不到非零奖励。

GRPO（`scripts/31_train_grpo.sh`）每个任务采 8 条轨迹，用组内平均分做基线，不训练 critic。

奖励在 `reward.py`：

```
reward = 0.8 × 答案分 + 0.2 × 格式分
答案分 = k 个问题的平均 F1
格式分 = 给出了完整的 <answer> 才有，等于格式正确的步数占比
```

用 F1 是因为信号比 EM 密。评测时两个都报。

格式分只占 0.2。它保证模型格式出错时还有一点信号。权重再大，模型会只顾格式。

重复搜索的惩罚默认关着，开关是 `configs/agent_loops.yaml` 里的 `repeat_penalty`。

每个任务的步数上限是 3k+2。memory 模式下模型数不出自己走了几步，所以工具返回里会写已用步数。

## 评测

脚本是 `scripts/40_eval.sh` 和 `scripts/41_report.sh`。

单题评测：NQ、HotpotQA、2Wiki、MuSiQue 各抽 500 题，Bamboogle 全部 125 题。NQ 是单跳题。Bamboogle 没在训练里出现过，用来看泛化。

长任务评测：固定 320 道多跳题，按每个任务 1、4、8、16 题打包成四个文件。四个文件是同一批问题，准确率随 k 下降多少就是任务变长带来的。

过程指标：平均轮数、搜索次数、峰值上下文长度、格式错误率、重复搜索率。

评测的提示词用学生模型自己的 chat template 在本地渲染，和 verl 训练时的 token 一致。

结果（待填）：

| 模型 | 模式 | 单题 EM/F1 | k=1 | k=4 | k=8 | k=16 | 峰值上下文 |
|---|---|---|---|---|---|---|---|
| 基座 | full | | | | | | |
| SFT | full | | | | | | |
| SFT | memory | | | | | | |
| SFT + GRPO | full | | | | | | |
| SFT + GRPO | memory | | | | | | |

## 失败分析

`eval/badcase.py` 给每道答错的题归一个类。它依次看：轨迹有没有正常结束，证据有没有被搜到，有没有记进 memory，有没有留到最后。

| 类别 | 含义 | 可以调什么 |
|---|---|---|
| `context_overflow` | 上下文超长 | full 模式本身的问题 |
| `budget_exhausted` | 步数用完还没作答 | 步数上限、重复搜索惩罚 |
| `format_break` | 格式错了，轨迹中断 | SFT 数据量、格式分权重 |
| `no_search` | 没搜就答 | 收紧通过率过滤 |
| `retrieval_miss` | 搜了但证据没出现 | query 质量、检索器 |
| `evidence_ignored` | 证据出现了但没记进 memory | 记忆写入 |
| `memory_lost` | 记过，后来丢了 | 记忆保持 |
| `wrong_extraction` | 最后的 memory 里有答案却答错 | 作答格式、答案归一化 |

归类靠的是标准答案的字符串有没有出现在文本里，不精确。报告里每一类都带原始样例，结论要抽样人工看。

## 几个选择

| 选择 | 原因 | 在哪改 |
|---|---|---|
| 输出用 `<memory>` 加 hermes 风格的 `<tool_call>` | Qwen 的模板和 verl 的解析器都用 hermes 格式 | `prompts.py` |
| memory 模式的状态拼进 user 消息 | 每步是一条单轮样本，SFT 的 loss 只算在当前这一步 | `prompts.py`、`episode.py` |
| 奖励在 agent loop 里算 | 要用每步的格式和搜索记录，在这里最好拿 | `agent_loops.py` |
| 问答数据用 FlashRAG 的统一格式 | 五个数据集一套解析 | `data/download.py` |
| 语料和索引用 Search-R1 公开的 wiki-18 和 E5 索引 | 不用自己编码 2100 万段 | `data/download.py` |
| 索引用 IVF16384,SQ8，nprobe=64 | CPU 检索 | `scripts/01_download.sh` |
| 教师模型接任意 OpenAI 兼容接口 | 也可以本机起一个大模型 | `scripts/env.sh` |
| 日志默认 tensorboard | 离线能用 | `scripts/env.sh` 的 `LOGGER` |
| verl 固定在 commit `bb7ae42a` | verl 接口变得快 | `scripts/00_setup_env.sh` |

## 目录

```
memsearch/
  prompts.py      提示词、工具 schema、两种模式的上下文渲染
  parsing.py      解析模型一步的输出，给出格式错误码
  scoring.py      答案归一化、EM、F1
  reward.py       轨迹级奖励
  episode.py      一个任务的状态机，训练、造数据、评测共用
  llm.py          verl 之外用的模型后端
  runner.py       并发跑任务，可以断点续跑
  retrieval/      语料、E5 + FAISS、HTTP 服务、客户端、玩具语料
  data/           下载、拼任务、通过率过滤、教师轨迹、SFT 和 RL 数据
  eval/           评测集、评测、对比表、失败分析
  verl_ext/       verl 的搜索工具和两个 agent loop
configs/          verl 的工具配置和 agent loop 注册
scripts/          00 到 41 按顺序跑，另有 CPU 和 GPU 两个冒烟测试
tests/            CPU 测试
docs/GPU_RUNBOOK.md   GPU 上的操作步骤
```

## 参考

- [verl](https://github.com/volcengine/verl)：训练框架
- [MEM1](https://arxiv.org/abs/2506.15841)（[代码](https://github.com/MIT-MI/MEM1)）：记忆压缩和多目标任务
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)：搜索 Agent 的 RL 设计，语料和索引也来自它
- [FlashRAG datasets](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets)：统一格式的问答数据
