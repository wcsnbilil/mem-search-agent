# 租卡操作手册

写在前面：下面的显存、时间、费用都是**估计值，没有实测过**。第 1 步的冒烟测试就是用来把估计换成实测的，先跑它再决定后面租多久。

## 0. 租什么机器

| 资源 | 建议 | 说明 |
|---|---|---|
| GPU | 全参微调 4B：单卡 48GB 以上（或 2 张 24GB）；只有一张 24GB：用 LoRA（`LORA_RANK=64`） | 训练时 verl 的训练进程和 vLLM 推理引擎共用显卡。估计值 |
| 内存 | 64GB 以上 | IVF 索引常驻约 16GB；转换索引时还要映射 64GB 的 Flat 索引文件 |
| 硬盘 | 200GB | 语料 14GB + Flat 索引约 64GB + IVF 索引 16GB + 模型 + checkpoint |
| 镜像 | Python 3.10~3.12，CUDA 12.x | verl 要求 Python < 3.13 |

国内机器先 `export HF_ENDPOINT=https://hf-mirror.com`。

所有可调的变量集中在 `scripts/env.sh`，也可以在命令前临时覆盖，例如 `NGPUS=2 LORA_RANK=64 bash scripts/20_train_sft.sh memory`。

## 1. 装环境 + 冒烟测试（先做这个，十几分钟）

```bash
git clone <本仓库> && cd mem-search-agent
bash scripts/00_setup_env.sh          # 装 verl（固定 commit）、vLLM、本项目，最后自动跑 CPU 测试
bash scripts/smoke_gpu.sh memory      # 基座模型 + 玩具语料，只跑 2 个训练步
bash scripts/smoke_gpu.sh full
```

冒烟测试不需要维基语料、不需要 SFT。它要回答的问题：

1. **能不能跑通**：2 步训练 + 验证不报错。
2. **真实 chat template 对不对**：CPU 测试用的是我照着 Qwen 模板手写的测试模板，真模板第一次在这里出场。full 模式启动时 verl 会做一次 token 拼接一致性检查（tokenization sanity check），报错的话先试 `actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=ignore_strippable`。
3. **格式错误率**：日志里找 `format_error_rate`。基座模型没学过格式，高一点正常；如果是 1.0，说明提示词或解析有问题，把 `trainer.validation_data_dir` 下 dump 出来的生成结果贴给我看。
4. **每步多久、显存多少**：`nvidia-smi` 看峰值，日志看每步耗时，据此估算正式训练的时间和费用。

显存不够时按这个顺序调：`LORA_RANK=64` → `ROLLOUT_GPU_UTIL=0.35` → `TOKENS_PER_GPU=8192` → full 模式把 `RESP_LEN` 调小。

## 2. 下载数据，起检索服务

```bash
bash scripts/01_download.sh                     # 问答数据、维基语料、索引（下载 + 转 IVF），模型
tmux new -d -s retriever 'bash scripts/02_launch_retriever.sh'
curl -s localhost:8000/retrieve -H 'content-type: application/json' \
     -d '{"queries":["who wrote the novel Dune"],"topk":3}'
```

检查返回的 3 段是不是跟问题相关。如果明显不相关，多半是索引和语料行数对不上（服务启动时有断言），或者 E5 模型没下对。

数据集和索引的仓库名取自 FlashRAG 的数据卡片和 Search-R1 的下载脚本，我这边连不上 HuggingFace，没有实际下载过。下载报 404 的话告诉我。

## 3. 造 SFT 数据

```bash
tmux new -d -s serve 'bash scripts/03_serve_model.sh'      # 基座模型，用来测通过率
export TEACHER_URL=...  TEACHER_MODEL=...  OPENAI_API_KEY=...
bash scripts/10_build_sft_data.sh
```

- 脚本可以中断后重跑，已经跑完的题会跳过。
- **教师模型的费用**：默认 6000 个任务，平均每个任务约 7 步，每步输入 1.5k~2k token。粗估输入 6000 万~8000 万 token、输出约 800 万 token，按你用的模型单价自己算一下。想省钱就把 `N_SFT_TASKS` 调小，或者在本机用 vLLM 起一个 Qwen3-32B 当教师（把 `TEACHER_URL` 指到本机）。
- 建议先用 `N_PER_SOURCE=200 N_SFT_TASKS=100` 小规模跑一遍，看 `gen_teacher` 打印的接受率和拒绝原因，再放大。接受率太低（比如低于 20%）说明教师模型或提示词有问题，先别烧钱。
- 跑完看一眼 `data/teacher/trajs.jsonl` 里的几条轨迹，确认 memory 写得像样。

## 4. SFT

```bash
tmux kill-session -t serve            # 把显存让出来
bash scripts/20_train_sft.sh memory
bash scripts/20_train_sft.sh full
```

看验证集 loss 是否下降并趋于平稳。checkpoint 在 `checkpoints/sft_<mode>/` 下的 `huggingface` 目录。

verl 的 SFT 数据集启动时会检查"逐条消息渲染再拼接"和"整段对话一次渲染"的 token 是否一致，不一致会报错。Qwen3-Instruct-2507 应该没问题；万一报错，加 `data.ignore_input_ids_mismatch=True` 并把报错贴给我。

## 5. SFT 后先评测一次

```bash
bash scripts/03_serve_model.sh $(find checkpoints/sft_memory -type d -name huggingface | sort -V | tail -1)
bash scripts/40_eval.sh sft_memory memory
```

这一步决定值不值得继续花钱做 RL：

- 格式错误率应该降到很低（个位数百分比以内）。没降下来就回去加 SFT 数据或轮数。
- 单题 EM 应该明显高于基座（基座也用同样的方法评一次：`bash scripts/40_eval.sh base_full full`）。

## 6. 造 RL 数据，GRPO

```bash
# vLLM 里还开着 SFT 后的模型
bash scripts/30_build_rl_data.sh memory
tmux kill-session -t serve
bash scripts/31_train_grpo.sh memory
```

full 模式同样的流程，把 `memory` 换成 `full`，并换成 full 的 SFT checkpoint。

默认规模：4000 个任务 ÷ 每步 64 个任务 × 2 轮 = 125 步，每步 64 × 8 = 512 条轨迹。

训练中看验证集上的这几个指标（验证集按 k 分组，agent loop 算出的指标会随验证结果一起记录）：

| 曲线 | 正常的样子 | 不正常时 |
|---|---|---|
| 验证集 `em` / `f1` | 缓慢上升 | 不动：学习率太小，或者 RL 题全对/全错（检查通过率过滤） |
| `format_error_rate` | 保持很低 | 上升：模型在"忘格式"，调小学习率或调大 KL 系数 |
| `n_search` | 稳定或略升 | 掉到 0：模型学会了不搜直接猜，检查奖励和题目难度 |
| `repeat_search_rate` | 低 | 高：把 `configs/agent_loops.yaml` 里的 `repeat_penalty` 调到 0.1 |
| `peak_context_tokens`（memory 模式） | 基本不变 | 持续变大：模型在把检索结果整段抄进 memory，需要加长度约束 |

## 7. 最终评测和报告

每个要比的模型各跑一次（先用 03 脚本换模型，再跑 40）：

```bash
bash scripts/40_eval.sh base_full   full
bash scripts/40_eval.sh sft_full    full
bash scripts/40_eval.sh sft_memory  memory
bash scripts/40_eval.sh grpo_full   full
bash scripts/40_eval.sh grpo_memory memory
bash scripts/41_report.sh base_full sft_full sft_memory grpo_full grpo_memory
```

产出 `outputs/eval/report.md`（三张对比表）、`outputs/eval/scaling.png`（EM 和峰值上下文随 k 的变化）、`outputs/badcase/*.md`（每个模型的失败归因）。

`MAX_CONTEXT_TOKENS`（默认 24000）是 full 模式的上下文上限，超过就判为溢出。这个值会直接影响 full 模式在 k=16 上的成绩，写进报告时要说明取值和理由。

## 上 GPU 后可能要改代码的地方

按可能性从高到低：

1. **超参数**。学习率、batch、KL 系数、每步 token 上限都是初值。
2. **verl 多段输出的 batch 行为**。memory 模式一条轨迹产生多段样本，一个训练 batch 的实际样本数是"轨迹数 × 平均步数"。接口层面我对着源码和测试确认过，但真实规模下的显存和速度没有测过。
3. **真实 chat template 的细节**。见第 1 步。
4. **提示词**。基座模型如果老是不按格式输出，改 `memsearch/prompts.py`，改完要重造 SFT 和 RL 数据。
