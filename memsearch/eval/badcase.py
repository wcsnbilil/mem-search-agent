"""Rule-based bad-case analysis over evaluation trajectories.

    python -m memsearch.eval.badcase --trajs outputs/eval/sft_memory/scaling/k8.trajs.jsonl \
        --report outputs/badcase/sft_memory_k8.md --examples 5

Each wrong answer is attributed individually (a task has k questions) by walking an
evidence chain in order: did the trajectory end normally, was the evidence ever
retrieved, was it written to memory, and was it carried through to the final step.

  Task-level (shared by every wrong question in the task)
    context_overflow   Context exceeded the window.                  -> Structural to full mode; motivates memory.
    budget_exhausted   Step budget used up, still searching.         -> Step budget, efficiency term in the reward.
    format_break       A step had no valid action; trajectory ended. -> SFT data volume, format reward weight.
  Question-level
    answer_missing     <answer> given but this question skipped.     -> Format reward (requires all k lines).
    no_search          No search in the whole task.                  -> Pass-rate filter let memorized questions through.
    retrieval_miss     Searched, but evidence never retrieved.       -> Query quality (RL), retriever, corpus coverage.
    evidence_ignored   Evidence retrieved but not written to memory. -> Memory writing: teacher data quality, RL.
    memory_lost        Written once, dropped by a later memory.      -> Memory retention; the failure memory + RL targets.
    wrong_extraction   Final memory holds the answer, answer wrong.  -> Answering / normalization, often granularity.
    near_miss          Partially correct (F1 > 0).                   -> Mostly annotation granularity; low priority.
    yes_no_or_reason   Yes/no or reasoning error.                    -> Not locatable by string match; inspect by hand.

"Evidence present" is approximated by whether a gold answer string occurs in the text.
This is a heuristic, not exact attribution: every category in the report includes raw
examples, and conclusions should be spot-checked by hand before being reported.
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
    "context_overflow": "Context exceeded the window. Structural to full mode: use memory mode, or lower topk / shorten passages.",
    "budget_exhausted": "Step budget used up without answering. Check for repeated searches; raise turns_per_question or enable the repeat penalty.",
    "format_break": "Output format collapsed and ended the trajectory. Add SFT data or epochs, or raise format_weight.",
    "answer_missing": "A question was skipped in the answer. Ensure teacher trajectories answer all k lines; the format reward already requires it.",
    "no_search": "Answered without searching. Training data contains questions that need no search; tighten the pass-rate upper bound.",
    "retrieval_miss": "Evidence was never retrieved. Inspect the queries: poor queries (RL can improve) or missing from the corpus (change retriever / corpus).",
    "evidence_ignored": "Evidence appeared in the results but was not written to memory. A memory-writing failure.",
    "memory_lost": "The answer was in memory and a later step dropped it. A memory-retention failure, the main target of memory + RL.",
    "wrong_extraction": "Final memory holds the correct answer but the answer is wrong. Check answer normalization and answer format.",
    "near_miss": "Partially correct (extra or missing modifier). Mostly annotation granularity; the F1 reward mitigates it.",
    "yes_no_or_reason": "Yes/no, comparison or reasoning error. Cannot be located by string matching; inspect examples by hand.",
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
    """Classifies every wrong answer. Returns (cases, aggregate stats)."""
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
    """Renders the markdown report: failure breakdown, per-dataset split, and sampled examples."""
    n_wrong, n_q = stats["n_wrong"], stats["n_questions"]
    lines = [f"# Bad case report: {title}", "",
             f"- Tasks: {stats['n_tasks']}, questions: {n_q}, wrong: {n_wrong} ({100 * n_wrong / max(n_q, 1):.1f}%)",
             f"- Tasks with repeated searches: {stats['tasks_with_repeat_search']}; "
             f"tasks with format errors: {stats['tasks_with_format_error']}",
             "", "## Failure breakdown", "", "| Category | Count | Share of errors | What to adjust |", "|---|---|---|---|"]
    for cat in CATEGORIES:
        c = stats["by_category"].get(cat, 0)
        if c:
            lines.append(f"| {cat} | {c} | {100 * c / n_wrong:.1f}% | {SUGGESTIONS[cat]} |")

    by_src: dict[str, Counter] = defaultdict(Counter)
    for c in cases:
        by_src[c["source"]][c["category"]] += 1
    if len(by_src) > 1:
        lines += ["", "## By dataset", ""]
        for src, cnt in sorted(by_src.items()):
            lines.append(f"- **{src}**: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))

    lines += ["", "## Examples (sampled per category; verify conclusions by hand)"]
    for cat in CATEGORIES:
        items = [c for c in cases if c["category"] == cat][:n_examples]
        if not items:
            continue
        lines += ["", f"### {cat}"]
        for c in items:
            lines += ["",
                      f"- **Question**: {c['question']}",
                      f"  - Gold: {c['golden_answers']}; predicted: `{c['prediction']}`; k={c['k']}, {c['n_turns']} steps",
                      f"  - Queries: {c['queries']}",
                      f"  - Final memory: {c['final_memory'][:400]}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entry point."""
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
