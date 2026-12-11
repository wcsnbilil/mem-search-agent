"""Answer normalization and EM / F1 scoring (SQuAD-style), shared by reward and evaluation.

为什么单独放一个文件：训练时的奖励和评测时的指标必须用同一套归一化逻辑，
否则会出现 "训练奖励涨了但评测 EM 不涨" 的假象。
"""

from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)
_NUMBERED = re.compile(r"^\s*(\d+)\s*[.):：、]\s*(.*)$")


def normalize_answer(s: str) -> str:
    """Lowercase, strip punctuation / articles / extra whitespace."""
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: list[str]) -> float:
    p = normalize_answer(pred)
    return float(bool(p) and any(p == normalize_answer(g) for g in golds))


def cover_match(pred: str, golds: list[str]) -> float:
    """Gold answer appears inside the prediction (looser than EM)."""
    p = normalize_answer(pred)
    return float(any(normalize_answer(g) and normalize_answer(g) in p for g in golds))


def _f1_single(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if not p or not g:
        return 0.0
    # yes/no 类答案不给部分分，避免 "no" 蹭到长答案里的 token
    if (p in {"yes", "no"} or g in {"yes", "no"}) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pt), common / len(gt)
    return 2 * precision * recall / (precision + recall)


def f1_score(pred: str, golds: list[str]) -> float:
    return max((_f1_single(pred, g) for g in golds), default=0.0)


def score_question(pred: str, golds: list[str]) -> dict[str, float]:
    return {"em": exact_match(pred, golds), "f1": f1_score(pred, golds), "cem": cover_match(pred, golds)}


def parse_answers(answer_block: str | None, k: int) -> list[str]:
    """Parse the text inside <answer>...</answer> into exactly k answers.

    Expected form is a numbered list ("1. Paris\\n2. 1998"). For k == 1 a bare
    answer without numbering is accepted too. Missing answers become "".
    """
    answers = [""] * k
    if not answer_block:
        return answers
    found = False
    for line in answer_block.strip().splitlines():
        m = _NUMBERED.match(line)
        if not m:
            continue
        idx = int(m.group(1)) - 1
        if 0 <= idx < k and not answers[idx]:
            answers[idx] = m.group(2).strip()
            found = True
    if not found and k == 1:
        answers[0] = answer_block.strip()
    return answers


def text_contains_answer(text: str, golds: list[str]) -> bool:
    """Used by bad-case analysis: does this text contain any gold answer string?"""
    t = normalize_answer(text)
    return any(normalize_answer(g) and normalize_answer(g) in t for g in golds)
