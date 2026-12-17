"""What the trainers really optimise, checked on a tiny random model (CPU, no weights needed).
Skipped where the Qwen tokenizer is not in the Hugging Face cache, or where TRL is not installed."""
import pytest

pytest.importorskip("trl")
import torch  # noqa: E402
from finllm_qa.briefs import Brief  # noqa: E402
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from ffdpo.pairs import dpo_rows, sft_rows  # noqa: E402
from ffdpo.train import dpo_trainer, sft_trainer  # noqa: E402

CPU = {"use_cpu": True, "bf16": False, "gradient_checkpointing": False, "max_steps": 3, "logging_steps": 1}
OIL = Brief("US-oil-2024-12", "oil", "US economy", "2024-12", "2024-11", {"oil": (70.12, 69.95)})
PAIR = {"brief_id": OIL.id, "chosen": "WTI crude rose to USD 70.12 from USD 69.95.",
        "rejected": "WTI crude fell to USD 70.12 from USD 69.95."}


@pytest.fixture(scope="module")
def tok():
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer not in the local cache")


def tiny(tok):
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2))


def test_sft_loss_covers_the_answer_only(tok, tmp_path):
    trainer = sft_trainer(tiny(tok), tok, sft_rows([PAIR] * 4, {OIL.id: OIL}), tmp_path, 0, **CPU)
    batch = next(iter(trainer.get_train_dataloader()))
    row, labels = batch["input_ids"][0], batch["labels"][0]
    assert tok.decode(row[labels != -100]) == PAIR["chosen"] + "<|im_end|>\n"
    prompt = tok.decode(row[labels == -100])
    assert "USD 70.12 per barrel" in prompt and prompt.endswith("<|im_start|>assistant\n")


def test_dpo_starts_from_the_sft_model_and_trains_only_the_new_adapter(tok, tmp_path):
    model = tiny(tok)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = dpo_trainer(model, tok, dpo_rows([PAIR] * 8, {OIL.id: OIL}), tmp_path, 0, learning_rate=1e-2, **CPU)
    assert trainer.ref_model is None  # the reference is the same model with the adapter off
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert losses[0] == pytest.approx(0.6931, abs=1e-3)  # log 2: at the start policy and reference agree
    assert losses[-1] < losses[0]
    after = trainer.model.state_dict()
    for k, v in before.items():  # frozen weights are untouched
        new = next(w for n, w in after.items() if n.replace("base_model.model.", "").replace(".base_layer", "") == k)
        assert torch.equal(v, new)
    assert any("lora_B" in n and w.abs().sum() > 0 for n, w in after.items())
