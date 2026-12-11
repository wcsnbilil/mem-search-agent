"""Check that every hydra override in the training scripts is a valid key of verl's configs.

A typo in an override only fails after the GPU machine has been rented and the model loaded,
so this is caught here on CPU instead.
"""

import os
import re

import pytest

pytest.importorskip("verl")

from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OVERRIDE = re.compile(r"^\s+(\+?[a-z_][\w.]*)=(.*?)\s*\\?$")
_DUMMY = {"lr": "1e-6", "kl_loss_coef": "0.001", "gpu_memory_utilization": "0.5"}


def overrides_from_script(name: str, extra: list[str]) -> list[str]:
    out = []
    with open(os.path.join(ROOT, "scripts", name), encoding="utf-8") as f:
        body = f.read().split("-m verl.trainer.")[1]
    for line in body.splitlines():
        m = _OVERRIDE.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip()
        if "$" in value:  # shell variable: substitute a type-correct dummy
            leaf = key.split(".")[-1]
            value = _DUMMY.get(leaf, "/tmp/x" if any(s in leaf for s in ("path", "files", "dir")) else "1")
            if leaf in ("experiment_name", "default_agent_loop"):
                value = "x"
            if leaf == "logger":
                value = '["console","tensorboard"]'
        out.append(f"{key}={value.strip(chr(39)) if value.startswith(chr(39)) else value}")
    return out + extra


def compose_cfg(config_name: str, overrides: list[str]):
    import verl.trainer.config as cfg_pkg

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.dirname(cfg_pkg.__file__), version_base=None):
        return compose(config_name=config_name, overrides=overrides)


def test_grpo_script_overrides_are_valid():
    ov = overrides_from_script("31_train_grpo.sh", [
        "actor_rollout_ref.model.lora_rank=64", "actor_rollout_ref.model.lora_alpha=128",
        "+data.apply_chat_template_kwargs.enable_thinking=false",
    ])
    assert len(ov) > 45
    cfg = compose_cfg("ppo_trainer", ov)
    assert cfg.algorithm.adv_estimator == "grpo"
    assert cfg.actor_rollout_ref.rollout.multi_turn.max_tool_response_length == 4000
    assert cfg.actor_rollout_ref.rollout.response_length == cfg.data.max_response_length
    assert cfg.data.apply_chat_template_kwargs.enable_thinking is False
    assert "hf_model" in cfg.actor_rollout_ref.actor.checkpoint.save_contents


def test_sft_script_overrides_are_valid():
    ov = overrides_from_script("20_train_sft.sh", [
        "model.lora_rank=64", "model.lora_alpha=128", "data.enable_thinking_default=false",
    ])
    assert len(ov) > 20
    cfg = compose_cfg("sft_trainer_engine", ov)
    assert cfg.data.tools_key == "tools" and "hf_model" in cfg.checkpoint.save_contents
