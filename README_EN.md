[中文](README.md) | **English**

# memsearch: a multi-hop search agent with memory compression (data → SFT → GRPO → eval)

In one sentence: teach a small 4B–8B model to answer multi-hop questions with a local Wikipedia retriever, and keep it from drowning in context when the task gets long (8 or 16 questions in one go). At every step the model writes a `<memory>` block, the old conversation history is dropped, and reinforcement learning teaches the model what is worth remembering.

Training runs on [verl](https://github.com/volcengine/verl), ByteDance's open-source RL framework (the latest `ToolAgentLoop` plus a custom search tool).

## Current status (read this first)

**All code is written, and everything that can be tested on CPU has been tested. Not a single GPU training step has been run, so this repository contains no experimental numbers yet.**

| Verified (CPU, all 24 tests pass) | Not verified (needs a GPU) |
|---|---|
| Core logic: parsing, scoring, reward, both context modes | Training and inference with a real Qwen3 model |
| Both agent loops run on the **real verl classes** (a scripted policy stands in for the model) | vLLM rollouts, GPU memory and speed |
| SFT data loads correctly in verl's `MultiTurnSFTDataset`, with loss only on assistant tokens | Token-merging checks under the real Qwen3 chat template |
| Every parameter name in the training scripts is validated against verl's configs | Downloading data and indexes from HuggingFace (unreachable from where this was built) |
| Retrieval service (HTTP, dynamic batching, Flat → IVF index conversion) | Real retrieval quality of E5 over 21M Wikipedia passages |
| The whole pipeline runs end to end on toy data | All hyperparameters (they are experience-based starting values) |

Once you have a GPU, follow [docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md) (in Chinese) step by step. Its first step is a smoke test of ten-odd minutes, designed to surface the right-hand column as early as possible.

## One-minute tour (no GPU needed)

```bash
pip install -e ".[test]"
bash scripts/smoke_cpu.sh        # runs the whole pipeline on a built-in fictional world with a scripted policy
python -m pytest -q              # also runs the verl integration tests if verl is installed
```

The numbers printed by `smoke_cpu.sh` come from the scripted policy and mean nothing; they only show that the data flows. Afterwards, look in `/tmp/memsearch_smoke` to see what each stage reads and writes. That is the fastest way to understand the project.

## The five parts of the project

| Part | What it does | Code |
|---|---|---|
| Data | Compose multi-hop questions into multi-objective long tasks, filter by pass rate, generate teacher trajectories | `memsearch/data/` |
| Model | Qwen3-4B-Instruct + local E5 Wikipedia retrieval + verl agent loop | `memsearch/verl_ext/`, `memsearch/retrieval/` |
| Algorithm | SFT cold start → GRPO (answer F1 + format score) → memory compression | `memsearch/reward.py`, `memsearch/episode.py` |
| Evaluation | EM/F1 on 5 datasets, the accuracy drop at task lengths 1/4/8/16, process metrics | `memsearch/eval/` |
| Tuning | Rule-based bad-case attribution, each category mapped to a knob | `memsearch/eval/badcase.py` |

## Core design: what the model outputs and what it sees at each step

At every step the model outputs exactly two blocks (defined in `memsearch/prompts.py`):

```
<memory>
Q1: the director is X, X's birthplace still missing. Q2: answer confirmed, 1998.
</memory>
<tool_call>
{"name": "search", "arguments": {"query": "X director birthplace"}}
</tool_call>
```

When all questions are answered, the second block becomes `<answer>`, one line per question.

There are two context modes, and **the only difference is what the model sees at the next step**:

```
full (baseline)                              memory (the contribution)
system                                       system
user: task (k questions)                     user: task (k questions)
assistant: memory₁ + search₁                       + the previous memory
tool: results₁                                     + the previous search results
assistant: memory₂ + search₂                 (everything older is discarded)
tool: results₂
... (keeps growing)
```

- full mode: context grows linearly with the number of steps. Sixteen questions take roughly 40+ steps, each bringing in about 500 tokens of passages, which quickly exceeds the lengths seen in training.
- memory mode: context size stays roughly constant. The price is that anything not written into `<memory>` is gone for good, so "what to remember" becomes a skill the model has to learn.

Both modes share the same prompt, the same search tool, the same SFT trajectories and the same reward function. Any gap between them can therefore only come from context management, which is the basic requirement of an ablation.

### How memory mode plugs into GRPO (the most likely interview follow-up)

Ordinary multi-turn RL treats a trajectory as one ever-growing token sequence and masks tool-response tokens out of the loss. Memory mode rebuilds the context at every step, so a trajectory is no longer one contiguous sequence.

The approach (`MemorySearchAgentLoop` in `memsearch/verl_ext/agent_loops.py`): a T-step trajectory is split into T independent `(prompt, response)` segments, and `run()` returns them as a list. verl's current trainer natively supports this "one trajectory, many outputs" shape: it computes the group-relative advantage from the final segment's reward only, then broadcasts that same advantage to every segment of the trajectory.

The effect: step 3 fails to record a key fact → the final answer is wrong → the whole trajectory gets a negative advantage → the memory written at step 3 is pushed down. The model receives no direct supervision on what to remember; it is all inferred backwards from whether the final answer was right.

## What each stage does, and why

### 1. Data (`scripts/10_build_sft_data.sh`, `scripts/30_build_rl_data.sh`)

**Raw material**: the training sets of HotpotQA, 2WikiMultiHopQA and MuSiQue. All three are multi-hop but differ in style (HotpotQA is more natural, 2Wiki is template-generated with strict reasoning chains, MuSiQue is the hardest and shortcut-resistant). Mixing them keeps the model from learning a single question style. Each training set is split in half, one half for SFT and one for RL, so the two stages never share questions.

**Composing multi-objective tasks** (`compose.py`): k unrelated questions are packed into one task. Reason: a single multi-hop question needs only 2–4 searches, so context never blows up and a memory mechanism has nothing to do. Once packed, trajectory length grows linearly with k, and the model still has to remember the answer to question 1 while working on question 4. Training uses k=1–4; testing extrapolates to 8 and 16.

**Pass-rate filtering** (`passrate.py`), used twice for different purposes:

| When | Which model | Questions kept | Why |
|---|---|---|---|
| Before building SFT data | Base model | pass rate ≤ 0.75 | If the base model already answers a question easily, even a perfect teacher trajectory teaches nothing new |
| Before building RL data | SFT model | 0 < pass rate < 1 | GRPO's advantage is relative within a group. If all rollouts are right or all wrong, every advantage is 0 and the question burns compute for nothing |

**Teacher trajectories** (`gen_teacher.py`): a strong model solves the tasks in the real retrieval environment, in memory mode. A trajectory is kept only if all answers are correct, every step is well-formed, there is no repeated search, at least one search was made, and no memory is overlong. Rejection reasons are counted, which doubles as a bad-case report for the teacher.

Running the teacher in memory mode has a benefit: it too only sees its own memory at each step, so the memory it writes is by construction "enough to continue from this text alone".

**One batch of trajectories, two SFT datasets** (`build_sft.py`):
- memory version: one sample per step, whose input is "task + previous memory + previous search results". The training context must match inference exactly; old history is gone at inference, so it must not appear in training samples.
- full version: one sample per trajectory, a standard multi-turn tool-calling conversation.

### 2. Model and retrieval

- **Student model**: `Qwen/Qwen3-4B-Instruct-2507` by default. It is a pure non-thinking variant and never emits `<think>`, which saves tokens and avoids handling reasoning content in the template. For `Qwen/Qwen3-8B`, set `ENABLE_THINKING=false`.
- **Retrieval**: `intfloat/e5-base-v2` over the 2018 Wikipedia dump (21M passages of about 100 words), returning 3 passages per query. Everything runs locally: no API cost, and experiments stay reproducible (online search results change daily).
- **Retrieval service** (`retrieval/server.py`) uses dynamic batching: during rollout hundreds of trajectories each send one query at a time, and the server groups requests arriving within 10 ms into one batch for encoding and search.
- **Index**: the published Flat index is about 64GB and brute-force search needs a GPU. `build_index.py convert` turns it into IVF-SQ8 (about 16GB), which searches in milliseconds on CPU and leaves the GPU to the model, at a small cost in recall.

### 3. Algorithm

**SFT cold start** (`scripts/20_train_sft.sh`): the goal is not a high score but a model that reliably emits the right format and has learned the basic routine of "find the bridge entity, then search the next hop". Without it, RL starts with almost no non-zero reward and cannot learn.

**GRPO** (`scripts/31_train_grpo.sh`): 8 rollouts per task, with the group mean as baseline, so no critic has to be trained.

**Reward** (`reward.py`):

```
reward = 0.8 × answer score + 0.2 × format score
answer score = mean F1 over the k questions
format score = only awarded when a complete <answer> is given; equals the fraction of well-formed steps
```

- F1 rather than EM: multi-objective tasks already give partial credit (3 of 4 questions right), and F1 adds another layer, making the signal denser. Evaluation reports both EM and F1.
- The format weight is only 0.2: it exists so a model whose format collapses still gets some signal. Any higher and the model would protect format and ignore correctness.
- The repeated-search penalty is off by default, kept as a knob to turn on after bad-case analysis (`repeat_penalty` in `configs/agent_loops.yaml`).

### 4. Evaluation (`scripts/40_eval.sh`, `scripts/41_report.sh`)

- **Standard single-question evaluation**: 500 questions each from NQ, HotpotQA, 2Wiki and MuSiQue, plus all 125 of Bamboogle. NQ is single-hop; Bamboogle never appears in training and tests generalization.
- **Long-horizon scaling evaluation**: 320 fixed multi-hop questions, packed 1, 4, 8 and 16 per task into four files. The four files contain **the same questions**, so any accuracy drop as k grows can only be attributed to task length. This is the key experiment for showing the memory mechanism matters.
- **Process metrics**: mean turns, number of searches, peak context length, format error rate, repeated-search rate.
- Evaluation prompts are rendered locally with the student's own chat template, token-for-token identical to verl training.

Comparisons to run (numbers to be filled in once experiments exist):

| Model | Mode | Single-question EM/F1 | k=1 | k=4 | k=8 | k=16 | Peak context |
|---|---|---|---|---|---|---|---|
| Base | full | | | | | | |
| SFT | full | | | | | | |
| SFT | memory | | | | | | |
| SFT + GRPO | full | | | | | | |
| SFT + GRPO | memory | | | | | | |

### 5. Tuning: bad-case analysis (`eval/badcase.py`)

Every wrong answer is attributed along an "evidence chain": did the trajectory end normally → was the evidence ever retrieved → was it written down → was it carried to the end.

| Category | Meaning | What to adjust |
|---|---|---|
| `context_overflow` | Context too long | Structural problem of full mode; motivates memory |
| `budget_exhausted` | Step budget used up without answering | Step budget, repeated-search penalty |
| `format_break` | Format collapsed, trajectory aborted | SFT data volume, format weight |
| `no_search` | Answered without searching | Tighten pass-rate filtering |
| `retrieval_miss` | Searched, but the evidence never showed up | Query quality (RL), retriever |
| `evidence_ignored` | Evidence showed up but was not written to memory | Memory writing |
| `memory_lost` | Written down once, dropped later | Memory retention, the failure memory + RL targets directly |
| `wrong_extraction` | The final memory holds the answer, yet the answer is wrong | Answer format, answer normalization |

Attribution approximates "evidence present" by whether a gold answer string appears in the text, so it is heuristic. Each category in the report comes with raw examples, and conclusions should be spot-checked by hand.

## Decisions made on your behalf

These were chosen without asking; all can be changed:

| Decision | Choice | Reason | Where to change |
|---|---|---|---|
| Student model | Qwen3-4B-Instruct-2507 | Pure non-thinking variant, least hassle, cheapest to rent for | `MODEL_PATH` in `scripts/env.sh` |
| Output format | `<memory>` + hermes-style `<tool_call>` | hermes is the native format of both Qwen's template and verl's parser | `prompts.py` |
| Where memory-mode state lives | Appended to the user message | Each step is a clean single-turn sample, so SFT loss falls only on the current step | `prompts.py`, `episode.py` |
| Shared trajectories for baseline and memory | Shared | The ablation changes one variable, and teacher cost is halved | `build_sft.py` |
| Where reward is computed | Inside the agent loop | It needs per-step format and search records, easiest to get there | `agent_loops.py` |
| Step budget | 3 steps per question + 2, and the model is told how many it has used | In memory mode the model cannot count its own steps | `HarnessConfig` |
| QA data source | FlashRAG unified format | One parser for five datasets | `data/download.py` |
| Corpus and index | wiki-18 + E5 index published by the Search-R1 authors | Skips the GPU time of encoding 21M passages | `data/download.py` |
| Index type | IVF16384,SQ8, nprobe=64 | CPU retrieval, GPU left for training | `scripts/01_download.sh` |
| Teacher model | Any OpenAI-compatible endpoint, DashScope's address filled in by default | Use whatever you have, or serve a large model locally | `scripts/env.sh` |
| Logging | tensorboard by default | Works offline | `LOGGER` in `scripts/env.sh` |
| verl version | Pinned to commit `bb7ae42a` | verl's interfaces move fast; pinning keeps the scripts working | `scripts/00_setup_env.sh` |

Not done: rsi (out of scope by agreement); the ARPO fallback is not implemented.

## Layout

```
memsearch/
  prompts.py      the protocol: prompts, tool schema, context rendering for both modes
  parsing.py      parses one model step and reports format error codes
  scoring.py      answer normalization, EM, F1
  reward.py       trajectory-level reward
  episode.py      state machine of one task (shared by training, data generation and evaluation)
  llm.py          model backends used outside verl (chat API / local template + completions / tests)
  runner.py       runs tasks concurrently, resumable
  retrieval/      corpus access, E5 + FAISS, HTTP service, client, toy corpus
  data/           download, task composition, pass-rate filtering, teacher trajectories, SFT and RL data
  eval/           eval sets, evaluation, comparison tables, bad cases
  verl_ext/       verl search tool and the two agent loops
configs/          verl tool config and agent loop registry
scripts/          GPU scripts 00–41 to run in order, plus CPU and GPU smoke tests
tests/            24 CPU tests
docs/GPU_RUNBOOK.md   runbook for a rented GPU (Chinese)
```

## References

- [verl](https://github.com/volcengine/verl): training framework
- [MEM1](https://arxiv.org/abs/2506.15841) ([code](https://github.com/MIT-MI/MEM1)): source of the memory-compression and multi-objective-task ideas
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1): RL design reference for search agents, source of the corpus and index
- [FlashRAG datasets](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets): QA data in a unified format
