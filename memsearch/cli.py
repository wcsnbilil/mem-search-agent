"""Shared CLI flags for scripts that run episodes."""

from __future__ import annotations

import argparse

from memsearch.episode import HarnessConfig


def add_harness_args(ap: argparse.ArgumentParser, default_mode: str = "memory") -> None:
    """Registers the harness flags shared by every script that runs episodes."""
    ap.add_argument("--mode", choices=["memory", "full"], default=default_mode)
    ap.add_argument("--retriever-url", default="http://127.0.0.1:8000", help='retrieval service URL, or "toy"')
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max-doc-chars", type=int, default=600)
    ap.add_argument("--turns-per-question", type=int, default=3)
    ap.add_argument("--extra-turns", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=0, help="fixed step budget; 0 = turns_per_question * k + extra")
    ap.add_argument("--max-context-tokens", type=int, default=0, help="stop the episode when the prompt exceeds this")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="only use the first N tasks (debugging)")


def harness_config(args: argparse.Namespace) -> HarnessConfig:
    """Builds a HarnessConfig from flags registered by add_harness_args()."""
    return HarnessConfig(
        mode=args.mode,
        topk=args.topk,
        max_doc_chars=args.max_doc_chars,
        turns_per_question=args.turns_per_question,
        extra_turns=args.extra_turns,
        max_turns=args.max_turns or None,
        max_context_tokens=args.max_context_tokens or None,
    )
