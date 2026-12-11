"""Collect metrics of several runs into markdown tables (and an optional scaling plot).

    python -m memsearch.eval.compare --out-dir outputs/eval --runs base_full sft_full sft_memory grpo_full grpo_memory \
        --report outputs/eval/report.md --plot outputs/eval/scaling.png

三张表：
  1. 主结果：各数据集单题 EM / F1
  2. 长程扩展：k = 1/4/8/16 时的 EM 和峰值上下文（创新点的核心证据）
  3. 过程指标：轮数、搜索次数、格式错误率、重复搜索率
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Any


def load(out_dir: str, runs: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    data: dict[str, dict[str, dict[str, Any]]] = {}
    for run in runs:
        data[run] = {}
        for p in glob.glob(os.path.join(out_dir, run, "*", "*.metrics.json")):
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
            data[run][f"{m['set']}/{m['file']}"] = m
    return data


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _natural(key: str) -> tuple:
    return tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", key))


def build_report(data: dict[str, dict[str, dict[str, Any]]]) -> str:
    runs = list(data)
    keys = sorted({k for r in data.values() for k in r}, key=_natural)
    single = [k for k in keys if not k.startswith("scaling/")]
    scaling = [k for k in keys if k.startswith("scaling/")]
    cell = lambda run, key, fmt: fmt(data[run][key]) if key in data[run] else "-"  # noqa: E731

    parts = ["# Evaluation report", ""]
    parts += ["## 1. Single-question benchmarks (EM / F1)", "",
              _table(["run"] + [k.split("/")[1] for k in single],
                     [[r] + [cell(r, k, lambda m: f"{100 * m['em']:.1f} / {100 * m['f1']:.1f}") for k in single]
                      for r in runs]), ""]
    if scaling:
        parts += ["## 2. Long-horizon scaling (EM, mean peak context tokens)", "",
                  _table(["run"] + [k.split("/")[1] for k in scaling],
                         [[r] + [cell(r, k, lambda m: f"{100 * m['em']:.1f} ({m['peak_context_tokens']:.0f} tok)")
                                 for k in scaling] for r in runs]), ""]
    parts += ["## 3. Process metrics (averaged over all evaluated files)", ""]
    rows = []
    for r in runs:
        ms = list(data[r].values())
        if not ms:
            continue
        avg = lambda key: sum(m[key] for m in ms) / len(ms)  # noqa: E731
        rows.append([r, f"{avg('n_turns'):.2f}", f"{avg('n_search'):.2f}", f"{avg('peak_context_tokens'):.0f}",
                     f"{100 * avg('format_error_rate'):.1f}%", f"{100 * avg('repeat_search_rate'):.1f}%",
                     f"{100 * avg('answered'):.1f}%"])
    parts += [_table(["run", "turns", "searches", "peak ctx", "format err", "repeat search", "answered"], rows), ""]
    return "\n".join(parts)


def plot(data: dict[str, dict[str, dict[str, Any]]], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run, files in data.items():
        pts = sorted((int(k.split("/k")[1]), m) for k, m in files.items() if k.startswith("scaling/k"))
        if not pts:
            continue
        ks = [k for k, _ in pts]
        axes[0].plot(ks, [100 * m["em"] for _, m in pts], marker="o", label=run)
        axes[1].plot(ks, [m["peak_context_tokens"] for _, m in pts], marker="o", label=run)
    for ax, title, ylabel in zip(axes, ["EM vs. questions per task", "Peak context vs. questions per task"],
                                 ["EM (%)", "tokens"]):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("questions per task (k)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/eval")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    data = load(args.out_dir, args.runs)
    report = build_report(data)
    print(report)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(report)
    if args.plot:
        plot(data, args.plot)


if __name__ == "__main__":
    main()
