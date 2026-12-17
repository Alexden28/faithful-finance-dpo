"""The experiment, step by step. Every step writes one file and is skipped if the file exists,
so a run killed half-way continues where it stopped when the same command is given again."""
from __future__ import annotations

import gc
from pathlib import Path

from . import data
from .generate import generate, load_model, load_tokenizer, read_jsonl, write_jsonl
from .pairs import build_pairs, dpo_rows, sft_rows
from .train import train

MODELS = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}
SEEDS = (0, 1, 2)
ROUNDS, PER_ROUND, TEMPERATURE = 8, 4, 0.7  # 32 sampled commentaries per training brief
DPO_GRID = ({"learning_rate": 5e-5, "beta": 0.1}, {"learning_rate": 1e-4, "beta": 0.1},
            {"learning_rate": 2e-4, "beta": 0.1}, {"learning_rate": 1e-4, "beta": 0.3})
BATCH = {"0.5b": 96, "1.5b": 48}

RUNS = data.ROOT / "runs"  # samples and adapters: large, git-ignored, rebuilt by the pipeline
OUTPUTS = data.ROOT / "reports" / "outputs"  # generated commentaries: committed
PAIRS = data.ROOT / "data"


class Loaded:
    """One model on the GPU at a time; loaded only when a step really needs it."""

    def __init__(self, size: str, adapters: list[Path] = ()):
        self.size, self.adapters, self._model = size, list(adapters), None
        self.tok = load_tokenizer(MODELS[size])

    @property
    def model(self):
        if self._model is None:
            self._model = load_model(MODELS[self.size], self.adapters)
        return self._model

    def free(self) -> None:
        import torch
        self._model = None
        gc.collect()
        torch.cuda.empty_cache()


def write_split(m: Loaded, split: str, name: str, **decoding) -> Path:
    """Greedy commentaries for a whole split, e.g. reports/outputs/1.5b/test/dpo-seed0.jsonl."""
    path = OUTPUTS / m.size / split / f"{name}.jsonl"
    if not path.exists():
        write_jsonl(generate(m.model, m.tok, data.load(split), batch_size=BATCH[m.size], **decoding), path)
        print("wrote", path, flush=True)
    return path


def baseline(size: str) -> None:
    """The untrained model, with plain decoding and with the repetition penalty Qwen ships with."""
    m = Loaded(size)
    for split in ("val", "test"):
        write_split(m, split, "base")
        write_split(m, split, "base_rp", repetition_penalty=1.1)
    m.free()


def sample(size: str) -> list[dict]:
    m, rows = Loaded(size), []
    for r in range(ROUNDS):
        path = RUNS / size / "samples" / f"round{r}.jsonl"
        if not path.exists():
            write_jsonl(generate(m.model, m.tok, data.load("train"), n=PER_ROUND, temperature=TEMPERATURE,
                                 seed=r, batch_size=BATCH[size]), path)
            print("wrote", path, flush=True)
        rows += read_jsonl(path)
    m.free()
    return rows


def pairs(size: str) -> list[dict]:
    path = PAIRS / f"pairs-{size}.jsonl"
    if not path.exists():
        write_jsonl(build_pairs(sample(size), data.load("train")), path)
        print("wrote", path, flush=True)
    return read_jsonl(path)


def sft(size: str, seed: int, name: str | None = None, **overrides) -> Path:
    out = RUNS / size / (name or f"sft-seed{seed}")
    if not (out / "training.json").exists():
        m = Loaded(size)
        briefs = {b.id: b for b in data.load("train")}
        train("sft", m.model, m.tok, sft_rows(pairs(size), briefs), out, seed, **overrides)
        m.free()
    return out


def dpo(size: str, seed: int, sft_adapter: Path, name: str | None = None, **overrides) -> Path:
    out = RUNS / size / (name or f"dpo-seed{seed}")
    if not (out / "training.json").exists():
        m = Loaded(size, [sft_adapter])
        briefs = {b.id: b for b in data.load("train")}
        train("dpo", m.model, m.tok, dpo_rows(pairs(size), briefs), out, seed, **overrides)
        m.free()
    return out


def tune(size: str) -> None:
    """DPO settings compared on the validation set only, with one seed. The choice is in train.DPO."""
    sft_adapter = sft(size, 0)
    m = Loaded(size, [sft_adapter])
    write_split(m, "val", "sft-seed0")
    m.free()
    for cfg in DPO_GRID:
        name = "tune-" + "-".join(f"{k}{v}" for k, v in cfg.items())
        m = Loaded(size, [sft_adapter, dpo(size, 0, sft_adapter, name, **cfg)])
        write_split(m, "val", name)
        m.free()


def run(size: str, seeds=SEEDS) -> None:
    """Baseline, pairs, then SFT and DPO for each seed, each evaluated on validation and test."""
    baseline(size)
    pairs(size)
    for seed in seeds:
        sft_adapter = sft(size, seed)
        dpo_adapter = dpo(size, seed, sft_adapter)
        for stage, adapters in (("sft", [sft_adapter]), ("dpo", [sft_adapter, dpo_adapter])):
            m = Loaded(size, adapters)
            for split in ("val", "test"):
                write_split(m, split, f"{stage}-seed{seed}")
            m.free()
