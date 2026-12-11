"""Trajectory-level reward for GRPO.

    reward = (1 - w_fmt) * answer_score + w_fmt * format_score - w_rep * repeat_search_rate

- answer_score  Mean F1 over the k questions by default (EM or a mix is configurable).
                Multi-objective tasks give partial credit, so the signal is denser than 0/1.
- format_score  Awarded only when a complete <answer> is given; equals the fraction of
                well-formed steps. It keeps some signal alive if the format collapses early
                in training. Keep the weight small, or the model optimizes format alone.
- repeat penalty  Off by default (0). A knob to enable after bad-case analysis.

The result is clipped to [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RewardConfig:
    """Reward weights.

    Attributes:
        answer_metric: "f1", "em", or "mix" (the mean of the two).
        format_weight: Weight of the format score; the answer score gets the rest.
        repeat_penalty: Multiplier on the repeated-search rate, subtracted from the reward.
    """
    answer_metric: str = "f1"  # "f1" | "em" | "mix"
    format_weight: float = 0.2
    repeat_penalty: float = 0.0

    @classmethod
    def from_any(cls, cfg: Any) -> "RewardConfig":
        """Builds a config from None, a RewardConfig, or any mapping (dict, DictConfig)."""
        if cfg is None:
            return cls()
        if isinstance(cfg, cls):
            return cfg
        return cls(**{k: cfg[k] for k in ("answer_metric", "format_weight", "repeat_penalty") if k in cfg})


def compute_reward(summary: dict[str, Any], cfg: RewardConfig | None = None) -> tuple[float, dict[str, float]]:
    """summary is the output of memsearch.episode.summarize()."""
    cfg = cfg or RewardConfig()
    if cfg.answer_metric == "em":
        ans = summary["em"]
    elif cfg.answer_metric == "mix":
        ans = 0.5 * summary["em"] + 0.5 * summary["f1"]
    else:
        ans = summary["f1"]

    fmt = (1.0 - summary["format_error_rate"]) if summary["answer_complete"] else 0.0
    reward = (1 - cfg.format_weight) * ans + cfg.format_weight * fmt
    reward -= cfg.repeat_penalty * summary["repeat_search_rate"]
    reward = float(min(1.0, max(0.0, reward)))

    # Numeric fields only: verl aggregates each key into the training logs.
    info = {
        "score": reward,
        "em": float(summary["em"]),
        "f1": float(summary["f1"]),
        "all_correct": float(summary["all_correct"]),
        "format_score": float(fmt),
        "format_error_rate": float(summary["format_error_rate"]),
        "answered": float(summary["answered"]),
        "n_turns": float(summary["n_turns"]),
        "n_search": float(summary["n_search"]),
        "repeat_search_rate": float(summary["repeat_search_rate"]),
        "peak_context_tokens": float(summary["peak_context_tokens"]),
    }
    return reward, info
