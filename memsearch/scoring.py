"""Answer normalization and EM / F1 scoring (SQuAD-style), shared by reward and evaluation.

This lives in its own module because the training reward and the evaluation metrics must
share one normalization. Otherwise reward can rise while evaluation EM stays flat.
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
    """Returns 1.0 if the normalized prediction equals any normalized gold answer, else 0.0."""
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
    # No partial credit for yes/no answers; otherwise a bare "no" could match a token inside
    # a longer gold answer.
    if (p in {"yes", "no"} or g in {"yes", "no"}) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pt), common / len(gt)
    return 2 * precision * recall / (precision + recall)


def f1_score(pred: str, golds: list[str]) -> float:
    """Returns the best token-level F1 between the prediction and any gold answer."""
    return max((_f1_single(pred, g) for g in golds), default=0.0)


def score_question(pred: str, golds: list[str]) -> dict[str, float]:
    """Returns the EM, F1 and cover-EM of one prediction."""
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
