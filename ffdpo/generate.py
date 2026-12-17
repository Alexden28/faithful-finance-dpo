"""Load a model (base, base + SFT, base + SFT + DPO) and write commentaries with it."""
from __future__ import annotations

import json
from pathlib import Path

from finllm_qa.briefs import Brief
from finllm_qa.llm import SYSTEM, prompt_for

from .guard import wait_until_safe

MAX_NEW_TOKENS = 180


def chat(b: Brief) -> list[dict]:
    """The same system and user messages finllm-qa used to test the four LLMs."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt_for(b)}]


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


def load_model(model_id: str, adapters: list[Path] = ()):
    """Base weights in bf16, with each LoRA adapter merged in, in order (SFT first, then DPO)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    # Windows moves tensors to slow system RAM before CUDA runs out of memory. With a cap just under
    # the card's size, PyTorch frees its cache instead.
    torch.cuda.set_per_process_memory_fraction(0.9)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    for path in adapters:
        model = PeftModel.from_pretrained(model, str(path)).merge_and_unload()
    return model


def generate(model, tok, briefs: list[Brief], n: int = 1, temperature: float = 0.0, seed: int = 0,
             batch_size: int = 64, repetition_penalty: float = 1.0) -> list[dict]:
    """`n` commentaries per brief; greedy when temperature is 0.

    Qwen's default repetition penalty (1.1) is off: samples must come from the plain model
    distribution, which is the one SFT and DPO change.
    """
    import torch

    torch.manual_seed(seed)
    tok.padding_side = "left"
    sampling = ({"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0} if temperature
                else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None})
    jobs = [(b, k) for b in briefs for k in range(n)]
    rows = []
    model.eval()
    model.config.use_cache = True
    for i in range(0, len(jobs), batch_size):
        wait_until_safe()
        chunk = jobs[i:i + batch_size]
        texts = [tok.apply_chat_template(chat(b), tokenize=False, add_generation_prompt=True) for b, _ in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, repetition_penalty=repetition_penalty,
                                 pad_token_id=tok.pad_token_id, **sampling)
        for (b, k), seq in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
            rows.append({"brief_id": b.id, "sample": k, "text": tok.decode(seq, skip_special_tokens=True).strip(),
                         "finished": bool((seq == tok.eos_token_id).any())})
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # a killed run never leaves a half-written file behind
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
