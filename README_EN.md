[中文](README.md) | **English**

# memsearch

Multi-hop search QA with a small model (4B to 8B). Retrieval is a local Wikipedia index. Training runs on [verl](https://github.com/volcengine/verl).

The problem is long tasks. Put 8 or 16 questions in one task and the search results fill the context fast. Here the model writes a `<memory>` block at every step and the old history is dropped. At the next step it sees only the task, its last memory and the last search results. There are no labels for what to remember. GRPO learns it from whether the final answers are right. The idea comes from [MEM1](https://arxiv.org/abs/2506.15841).

The repo covers data building, SFT, GRPO and evaluation.

## Status

The code is done and all 24 CPU tests pass. The full GPU training has not been run yet, so the results table below is empty.

Tested on CPU:

- Parsing, scoring, reward, both context modes
- Both agent loops run on the real verl classes, with a scripted policy in place of the model
- verl's `MultiTurnSFTDataset` reads the SFT data, and loss is on assistant tokens only
- Every parameter name in the training scripts is checked against verl's configs
- Retrieval service: HTTP, dynamic batching, Flat to IVF conversion
- The whole pipeline runs end to end on toy data

Needs a GPU to confirm:

- Training and inference with a real Qwen3, vLLM rollout memory and speed
- Token-merging checks under the real Qwen3 chat template
- E5 retrieval quality over 21M Wikipedia passages
- Hyperparameters. They are starting values.

GPU steps are in [docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md) (Chinese).

## Quick start

No GPU needed.

```bash
pip install -e ".[test]"
bash scripts/smoke_cpu.sh
python -m pytest -q
```

`smoke_cpu.sh` runs the whole pipeline on a small made-up corpus with a scripted policy. The numbers it prints mean nothing. They only show that data flows through. Each stage's inputs and outputs are in `/tmp/memsearch_smoke`.

If verl is installed, pytest also runs the verl integration tests.

## What the model outputs

Two blocks at every step, defined in `memsearch/prompts.py`:

```
<memory>
Q1: the director is X, X's birthplace still missing. Q2: answer confirmed, 1998.
</memory>
<tool_call>
{"name": "search", "arguments": {"query": "X director birthplace"}}
</tool_call>
```

When all questions are answered, the second block is `<answer>` with one line per question.

## Two context modes

```
full (baseline)                              memory
system                                       system
user: task (k questions)                     user: task (k questions)
assistant: memory₁ + search₁                       + the previous memory
tool: results₁                                     + the previous search results
assistant: memory₂ + search₂                 (everything older is dropped)
tool: results₂
... (keeps growing)
```

In full mode the context grows with every step. Sixteen questions take about 40 steps, and each step adds about 500 tokens of passages. That soon goes past the lengths seen in training.

In memory mode the context stays about the same size. Anything not written into `<memory>` is lost, so the model has to learn what to keep.

Both modes use the same prompt, search tool, SFT trajectories and reward. The only thing that differs is how context is handled.

## How memory mode fits into GRPO

Normal multi-turn RL treats a trajectory as one growing token sequence and masks the tool tokens. Memory mode rebuilds the context at every step, so the trajectory is not one sequence and that does not work.

`MemorySearchAgentLoop` in `memsearch/verl_ext/agent_loops.py` splits a T-step trajectory into T separate `(prompt, response)` pairs, and `run()` returns them as a list. The verl trainer accepts several outputs for one trajectory. It computes the group advantage from the last segment's reward and gives the same advantage to every segment.

Say step 3 fails to write down a fact. The final answer is wrong, the trajectory gets a negative advantage, and the memory written at step 3 becomes less likely.

## Data

Scripts: `scripts/10_build_sft_data.sh` and `scripts/30_build_rl_data.sh`.

The source data is the training sets of HotpotQA, 2WikiMultiHopQA and MuSiQue. HotpotQA questions read more naturally, 2Wiki is template-generated, and MuSiQue is the hardest. Mixing them stops the model from learning one question style. Each training set is split in half: one half for SFT, one for RL.

`compose.py` packs k unrelated questions into one task. A single multi-hop question needs 2 to 4 searches, so the context never fills up and memory has nothing to do. Packed tasks get longer with k, and the model still needs the answer to question 1 while working on question 4. Training uses k=1 to 4. Testing goes up to 8 and 16.

`passrate.py` filters questions by pass rate, twice:

| When | Model | Kept | Why |
|---|---|---|---|
| Before SFT data | Base model | pass rate ≤ 0.75 | Teacher trajectories teach nothing on questions the base model already gets |
| Before RL data | SFT model | 0 < pass rate < 1 | GRPO's advantage is relative within a group. All right or all wrong gives zero advantage |

`gen_teacher.py` has a strong model solve the tasks against the real retriever in memory mode. A trajectory is kept if every answer is correct, every step is well-formed, no search is repeated, there is at least one search, and no memory is too long. Rejection reasons are counted. The teacher also sees only its own memory at each step, so what it writes is enough to continue from.

`build_sft.py` makes two SFT datasets from the same trajectories. The memory version has one sample per step. Its input is the task, the previous memory and the previous search results, the same as at inference. The full version has one sample per trajectory, a standard multi-turn tool-calling conversation.

## Model and retrieval

The default student is `Qwen/Qwen3-4B-Instruct-2507`. It does not emit `<think>`, which saves tokens. For `Qwen/Qwen3-8B`, set `ENABLE_THINKING=false`.

Retrieval uses `intfloat/e5-base-v2` over the 2018 Wikipedia dump: 21M passages of about 100 words, 3 passages per query. It all runs locally. There is no API cost, and results do not change from day to day the way online search does.

`retrieval/server.py` batches requests. During rollout, hundreds of trajectories each send one query at a time. The server groups requests that arrive within 10 ms and encodes and searches them together.

The published Flat index is about 64GB and needs a GPU to be fast. `build_index.py convert` turns it into IVF-SQ8, about 16GB. That takes a few milliseconds per query on CPU and leaves the GPU for the model. Recall drops a little.

## Training

SFT (`scripts/20_train_sft.sh`) gets the model to output the format reliably and to find the bridge entity before searching the next hop. Without it, RL starts with almost no non-zero reward.

GRPO (`scripts/31_train_grpo.sh`) samples 8 rollouts per task and uses the group mean as the baseline. There is no critic.

The reward is in `reward.py`:

```
reward = 0.8 × answer score + 0.2 × format score
answer score = mean F1 over the k questions
format score = given only with a complete <answer>; the fraction of well-formed steps
```

F1 is used because it gives a denser signal than EM. Evaluation reports both.

The format score is only 0.2 of the reward. It gives some signal when the format breaks. With a larger weight the model would care only about format.

The repeated-search penalty is off by default. The switch is `repeat_penalty` in `configs/agent_loops.yaml`.

Each task gets at most 3k+2 steps. In memory mode the model cannot count its own steps, so the tool response says how many are used.

## Evaluation

Scripts: `scripts/40_eval.sh` and `scripts/41_report.sh`.

Single-question sets: 500 questions each from NQ, HotpotQA, 2Wiki and MuSiQue, and all 125 from Bamboogle. NQ is single-hop. Bamboogle is never seen in training and checks generalization.

Long-task sets: 320 fixed multi-hop questions, packed 1, 4, 8 and 16 per task into four files. The four files hold the same questions, so the drop in accuracy as k grows is due to task length.

Process metrics: mean turns, number of searches, peak context length, format error rate, repeated-search rate.

Evaluation prompts are rendered locally with the student's own chat template, so the tokens match verl training.

Results (to be filled in):

| Model | Mode | Single-question EM/F1 | k=1 | k=4 | k=8 | k=16 | Peak context |
|---|---|---|---|---|---|---|---|
| Base | full | | | | | | |
| SFT | full | | | | | | |
| SFT | memory | | | | | | |
| SFT + GRPO | full | | | | | | |
| SFT + GRPO | memory | | | | | | |

## Failure analysis

`eval/badcase.py` puts each wrong answer into one category. It checks in order: did the trajectory finish, was the evidence retrieved, was it written to memory, was it still there at the end.

| Category | Meaning | What to adjust |
|---|---|---|
| `context_overflow` | Context too long | A problem of full mode itself |
| `budget_exhausted` | Out of steps before answering | Step limit, repeated-search penalty |
| `format_break` | Bad format, trajectory stopped | SFT data size, format weight |
| `no_search` | Answered without searching | Tighter pass-rate filter |
| `retrieval_miss` | Searched, but the evidence never came up | Query quality, retriever |
| `evidence_ignored` | Evidence came up but was not written to memory | Memory writing |
| `memory_lost` | Written once, dropped later | Memory retention |
| `wrong_extraction` | Final memory has the answer, but the answer is wrong | Answer format, normalization |

The check is whether a gold answer string appears in the text, so it is not exact. Each category in the report has raw examples. Check a sample by hand before trusting the counts.

## Design choices

| Choice | Why | Where |
|---|---|---|
| Output is `<memory>` plus a hermes-style `<tool_call>` | Qwen's template and verl's parser both use the hermes format | `prompts.py` |
| Memory-mode state goes in the user message | Each step is a single-turn sample, so SFT loss is on the current step only | `prompts.py`, `episode.py` |
| Reward is computed inside the agent loop | It needs per-step format and search records, which are at hand there | `agent_loops.py` |
| QA data in FlashRAG's unified format | One parser for five datasets | `data/download.py` |
| Corpus and index from Search-R1 (wiki-18, E5) | No need to encode 21M passages | `data/download.py` |
| Index is IVF16384,SQ8 with nprobe=64 | Search on CPU | `scripts/01_download.sh` |
| Teacher is any OpenAI-compatible endpoint | A locally served large model works too | `scripts/env.sh` |
| Logging defaults to tensorboard | Works offline | `LOGGER` in `scripts/env.sh` |
| verl pinned to commit `bb7ae42a` | verl's interfaces change often | `scripts/00_setup_env.sh` |

## Layout

```
memsearch/
  prompts.py      prompts, tool schema, context rendering for both modes
  parsing.py      parses one model step, returns format error codes
  scoring.py      answer normalization, EM, F1
  reward.py       trajectory-level reward
  episode.py      state machine for one task, shared by training, data building and eval
  llm.py          model backends used outside verl
  runner.py       runs tasks concurrently, can resume
  retrieval/      corpus, E5 + FAISS, HTTP service, client, toy corpus
  data/           download, task composition, pass-rate filter, teacher trajectories, SFT and RL data
  eval/           eval sets, evaluation, comparison tables, failure analysis
  verl_ext/       verl search tool and the two agent loops
configs/          verl tool config and agent loop registry
scripts/          00 to 41 run in order, plus CPU and GPU smoke tests
tests/            CPU tests
docs/GPU_RUNBOOK.md   steps for running on a GPU (Chinese)
```

## References

- [verl](https://github.com/volcengine/verl): training framework
- [MEM1](https://arxiv.org/abs/2506.15841) ([code](https://github.com/MIT-MI/MEM1)): memory compression and multi-objective tasks
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1): RL design for search agents, and the source of the corpus and index
- [FlashRAG datasets](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets): QA data in one format
