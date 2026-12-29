"""Dual-LoRA PPO extending TRL GRPOTrainer for LLM RLVR."""

import importlib

_EXPORTS: dict[str, str] = {
    "DistributionalValueHead": "dual_lora_ppo.value_head",
    "DualLoRAPPOConfig": "dual_lora_ppo.config",
    "DualLoRAPPOTrainer": "dual_lora_ppo.trainer",
    "ValueHead": "dual_lora_ppo.value_head",
    "load_value_head": "dual_lora_ppo.value_head",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_path = _EXPORTS.get(name)
    if module_path is not None:
        return getattr(importlib.import_module(module_path), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
