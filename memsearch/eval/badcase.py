"""Rule-based bad-case analysis over evaluation trajectories.

    python -m memsearch.eval.badcase --trajs outputs/eval/sft_memory/scaling/k8.trajs.jsonl \
        --report outputs/badcase/sft_memory_k8.md --examples 5

对每一道答错的问题（一个任务里有 k 道，逐题归因），按下面的顺序判定失败原因。
顺序即 "证据链"：先看整条轨迹有没有正常结束，再看答案的证据有没有被检索到，
再看证据有没有被记下来、有没有一路带到最后。

  任务级（整个任务所有错题共享同一个原因）
    context_overflow   上下文超长被截断/拒绝            -> full 模式的典型失败，引出 memory
    budget_exhausted   步数用完还在搜索，没有作答        -> 步数预算 / 奖励里加效率项
    format_break       某一步没有合法动作，轨迹中断      -> SFT 数据量、格式奖励权重
  问题级
    answer_missing     给了 <answer> 但漏了这一题        -> 格式奖励（要求答满 k 行）
    no_search          整个任务一次都没搜                -> 通过率过滤没把 "靠背" 的题滤掉 / RL 探索
    retrieval_miss     搜了，但证据从未出现在检索结果里   -> query 质量（RL）、检索器、语料覆盖
    evidence_ignored   证据出现过，但下一步的 memory 没记 -> 记忆写入问题：SFT 教师轨迹质量、RL
    memory_lost        记下来过，后来的 memory 把它丢了   -> 记忆保持问题：memory 创新点直接针对的失败
    wrong_extraction   最终 memory 里有正确答案，却答错了 -> 作答 / 归一化问题，常见于答案粒度不对
    near_miss          答案部分正确（F1 > 0）            -> 多为标注粒度，优先级低
    yes_no_or_reason   是非题或推理错误（无法用字符串判证据）-> 需要人工看

"证据是否出现" 用标准答案字符串是否出现在文本里来近似，这是启发式，不是精确归因；
报告末尾每类都附原始样例，结论要抽样人工核对后再写进简历 / 汇报。
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Any

from memsearch.runner import read_jsonl, write_jsonl
from memsearch.scoring import normalize_answer, text_contains_answer

CATEGORIES = ["context_overflow", "budget_exhausted", "format_break", "answer_missing", "no_search",
              "retrieval_miss", "evidence_ignored", "memory_lost", "wrong_extraction", "near_miss",
              "yes_no_or_reason"]

SUGGESTIONS = {
    "context_overflow": "上下文超出窗口。full 模式的结构性问题，用 memory 模式解决；或降低 topk / 截短文档。",
    "budget_exhausted": "步数预算用完仍未作答。检查是否在重复搜索；可调大 turns_per_question，或在奖励里加重复搜索惩罚。",
    "format_break": "输出格式崩了导致轨迹中断。增加 SFT 数据 / 轮数，或提高 format_weight。",
    "answer_missing": "漏答了某一题。教师轨迹里保证答满 k 行；格式奖励已要求答满才给分。",
    "no_search": "没有搜索直接作答。说明训练题里混入了不需要搜索的题，收紧通过率过滤上限。",
    "retrieval_miss": "证据从未被检索到。看 query 样例：是 query 写得差（RL 可优化），还是语料里没有（换检索器 / 语料）。",
    "evidence_ignored": "证据在检索结果里出现过，但没有写进 memory。属于记忆写入问题。",
    "memory_lost": "答案曾经在 memory 里，后续步骤把它丢了。属于记忆保持问题，是 memory + RL 重点要解决的失败。",
    "wrong_extraction": "最终 memory 里有正确答案，但作答时选错或格式不对。检查答案归一化和作答格式。",
    "near_miss": "答案部分正确（如多/少了修饰词）。多为标注粒度问题，可用 F1 奖励缓解。",
    "yes_no_or_reason": "是非题或比较 / 推理类错误，无法用字符串匹配定位，需要人工看样例。",
}


def classify_question(traj: dict[str, Any], qi: int) -> str | None:
    """Return the failure category of question qi, or None if it is correct."""
    s = traj["summary"]
    if s["per_question"][qi]["em"] == 1.0:
        return None
    stop = traj["stop_reason"]
    if stop == "context_overflow":
        return "context_overflow"
    if stop == "max_turns":
        return "budget_exhausted"
    if stop == "no_action":
        return "format_break"

    golds = traj["task"]["golden_answers"][qi]
    pred = traj["final_answers"][qi]
    turns = traj["turns"]
    if not pred.strip():
        return "answer_missing"
    if {normalize_answer(g) for g in golds} <= {"yes", "no"}:
        return "yes_no_or_reason"
    if s["n_search"] == 0:
        return "no_search"

    def doc_text(t: dict[str, Any]) -> str:
        return " ".join(f"{d.get('title', '')} {d.get('text', '')}" for d in t.get("docs") or [])

    seen_at = next((i for i, t in enumerate(turns) if text_contains_answer(doc_text(t), golds)), None)
    if seen_at is None:
        return "retrieval_miss"
    # the step right after the search is the one that read the result and should have written it down
    noted_at = next((i for i in range(seen_at + 1, len(turns)) if text_contains_answer(turns[i]["memory"], golds)), None)
    if noted_at is None:
        return "evidence_ignored"
    if not text_contains_answer(turns[-1]["memory"], golds):
        return "memory_lost"
    if s["per_question"][qi]["f1"] > 0:
        return "near_miss"
    return "wrong_extraction"


def analyse(trajs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cases, n_q = [], 0
    for traj in trajs:
        k = traj["summary"]["k"]
        n_q += k
        sources = traj["task"].get("sources") or ["unknown"] * k
        for qi in range(k):
            cat = classify_question(traj, qi)
            if cat is None:
                continue
            cases.append(
                {
                    "category": cat,
                    "task_id": traj["task"]["id"],
                    "k": k,
                    "source": sources[qi],
                    "question": traj["task"]["questions"][qi],
                    "golden_answers": traj["task"]["golden_answers"][qi],
                    "prediction": traj["final_answers"][qi],
                    "queries": [t["query"] for t in traj["turns"] if t["action"] == "search"],
                    "final_memory": traj["turns"][-1]["memory"] if traj["turns"] else "",
                    "n_turns": traj["summary"]["n_turns"],
                    "repeat_search": traj["summary"]["n_repeat_search"],
                    "format_error_turns": traj["summary"]["format_error_turns"],
                    "stop_reason": traj["stop_reason"],
                }
            )
    stats = {
        "n_tasks": len(trajs),
        "n_questions": n_q,
        "n_wrong": len(cases),
        "by_category": dict(Counter(c["category"] for c in cases)),
        "tasks_with_repeat_search": sum(1 for t in trajs if t["summary"]["n_repeat_search"] > 0),
        "tasks_with_format_error": sum(1 for t in trajs if t["summary"]["format_error_turns"] > 0),
    }
    return cases, stats


def render_report(cases: list[dict[str, Any]], stats: dict[str, Any], title: str, n_examples: int) -> str:
    n_wrong, n_q = stats["n_wrong"], stats["n_questions"]
    lines = [f"# Bad case report: {title}", "",
             f"- 任务数 {stats['n_tasks']}，问题数 {n_q}，答错 {n_wrong}（{100 * n_wrong / max(n_q, 1):.1f}%）",
             f"- 出现重复搜索的任务：{stats['tasks_with_repeat_search']}；出现格式错误的任务：{stats['tasks_with_format_error']}",
             "", "## 失败原因分布", "", "| 类别 | 数量 | 占错题比例 | 对应的调优方向 |", "|---|---|---|---|"]
    for cat in CATEGORIES:
        c = stats["by_category"].get(cat, 0)
        if c:
            lines.append(f"| {cat} | {c} | {100 * c / n_wrong:.1f}% | {SUGGESTIONS[cat]} |")

    by_src: dict[str, Counter] = defaultdict(Counter)
    for c in cases:
        by_src[c["source"]][c["category"]] += 1
    if len(by_src) > 1:
        lines += ["", "## 按数据集拆分", ""]
        for src, cnt in sorted(by_src.items()):
            lines.append(f"- **{src}**：" + "，".join(f"{k} {v}" for k, v in cnt.most_common()))

    lines += ["", "## 样例（每类抽样，结论需人工核对）"]
    for cat in CATEGORIES:
        items = [c for c in cases if c["category"] == cat][:n_examples]
        if not items:
            continue
        lines += ["", f"### {cat}"]
        for c in items:
            lines += ["",
                      f"- **问题**：{c['question']}",
                      f"  - 标准答案：{c['golden_answers']}；模型答案：`{c['prediction']}`；k={c['k']}，共 {c['n_turns']} 步",
                      f"  - 搜索序列：{c['queries']}",
                      f"  - 最后一步的 memory：{c['final_memory'][:400]}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajs", nargs="+", required=True)
    ap.add_argument("--report", required=True, help="markdown report path")
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()

    trajs = [t for p in args.trajs for t in read_jsonl(p)]
    cases, stats = analyse(trajs)
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(render_report(cases, stats, ", ".join(os.path.basename(p) for p in args.trajs), args.examples))
    write_jsonl(os.path.splitext(args.report)[0] + ".cases.jsonl", cases)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"report -> {args.report}")


if __name__ == "__main__":
    main()
