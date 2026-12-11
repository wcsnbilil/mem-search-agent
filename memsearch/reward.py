"""Trajectory-level reward for GRPO.

    reward = (1 - w_fmt) * answer_score + w_fmt * format_score - w_rep * repeat_search_rate

- answer_score  k 个问题的平均 F1（默认）/ EM / 两者混合。多目标任务天然有部分分，奖励比 0/1 稠密。
- format_score  给了完整 <answer> 才有分，分值 = 格式正确的步数占比。
                作用是冷启动初期防止模型 "格式崩掉" 后拿不到任何信号；权重不能大，否则模型学会只保格式。
- repeat 惩罚   默认关闭（0），是 bad case 分析后可以打开的旋钮。

所有数值都被裁剪到 [0, 1]。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RewardConfig:
    answer_metric: str = "f1"  # "f1" | "em" | "mix"
    format_weight: float = 0.2
    repeat_penalty: float = 0.0

    @classmethod
    def from_any(cls, cfg: Any) -> "RewardConfig":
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

    # 只放数值型字段：verl 会把这些 key 逐个汇总进训练日志（wandb / console）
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
