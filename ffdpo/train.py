"""LoRA training with TRL: SFT on the chosen texts, then DPO on the pairs, starting from the SFT model."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .guard import wait_until_safe

LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "task_type": "CAUSAL_LM",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
COMMON = {"max_length": 768, "warmup_steps": 0.1, "lr_scheduler_type": "linear", "bf16": True,
          "gradient_checkpointing": True, "logging_steps": 5, "save_strategy": "no", "report_to": "none"}
# 16 examples per update in both stages. A DPO example is two texts, so its micro-batch is half as big.
SFT = {"learning_rate": 2e-4, "num_train_epochs": 3,
       "per_device_train_batch_size": 4, "gradient_accumulation_steps": 4}
DPO = {"learning_rate": 1e-4, "num_train_epochs": 3, "beta": 0.3,  # chosen on validation: reports/tuning.md
       "per_device_train_batch_size": 2, "gradient_accumulation_steps": 8,
       "precompute_ref_log_probs": True}  # the reference never changes: one pass, not one per step


def sft_trainer(model, tok, rows: list[dict], out: Path, seed: int, **params):
    """The loss covers the answer only: on prompt/completion data TRL sets the prompt labels to -100."""
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    args = SFTConfig(output_dir=str(out), seed=seed, data_seed=seed, **(COMMON | params))
    return SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows), processing_class=tok,
                      peft_config=LoraConfig(**LORA))


def dpo_trainer(model, tok, rows: list[dict], out: Path, seed: int, **params):
    """`model` is base + SFT adapter already merged. A fresh LoRA is trained on top of it, and the
    same model with that LoRA switched off is the DPO reference, so no second copy is in memory."""
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    args = DPOConfig(output_dir=str(out), seed=seed, data_seed=seed, **(COMMON | params))
    return DPOTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows), processing_class=tok,
                      peft_config=LoraConfig(**LORA))


def train(stage: str, model, tok, rows: list[dict], out: Path, seed: int, **overrides) -> None:
    import torch
    from transformers import TrainerCallback

    make, defaults = {"sft": (sft_trainer, SFT), "dpo": (dpo_trainer, DPO)}[stage]
    params = defaults | overrides
    trainer = make(model, tok, rows, out, seed, **params)

    class Guard(TrainerCallback):
        def on_step_begin(self, *args, **kwargs):
            wait_until_safe()

    trainer.add_callback(Guard())
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    trainer.save_model(str(out))
    info = {"stage": stage, "seed": seed, "examples": len(rows), **params, "steps": trainer.state.global_step,
            "train_seconds": round(time.time() - t0),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
            "log": [h for h in trainer.state.log_history if "loss" in h]}
    (out / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")  # last: marks completion
