"""Exercise the single-device SFT loop on a random CPU Qwen2 and synthetic examples."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import torch

from efficient_r1.data.sft import SFTExample
from efficient_r1.models.lora import attach_lora
from efficient_r1.trainers.sft_loop import SFTLoop
from efficient_r1.utils.config import read_yaml_mapping
from efficient_r1.utils.rng import seed_everything


def check_loop(settings: dict, lora: dict) -> dict:
    import peft
    import transformers

    seed_everything(settings["seed"])
    config = transformers.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
        eos_token_id=1, pad_token_id=0, use_cache=False,
    )
    model = attach_lora(transformers.Qwen2ForCausalLM(config), lora)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    examples = [SFTExample(f"toy-{i}", (2, i + 3, 23) + (24 + i,) * (1 + i % 4) + (1,), 3)
                for i in range(19)]
    loop = SFTLoop(model, examples, 0, settings)
    records = list(loop.run())
    expected_tokens = sum(len(x.input_ids) - x.prompt_length for x in examples) * settings["epochs"]
    if (len(records) != loop.total_steps
            or sum(x["examples"] for x in records) != len(examples) * settings["epochs"]
            or sum(x["supervised_tokens"] for x in records) != expected_tokens):
        raise RuntimeError("SFT step, example or token count mismatch")
    changed = 0
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all():
            raise FloatingPointError(f"Non-finite parameter: {name}")
        if not torch.equal(p, before[name]):
            if not p.requires_grad:
                raise RuntimeError(f"Frozen parameter changed: {name}")
            changed += 1
    if not changed:
        raise RuntimeError("No adapter tensors changed")
    return {"scope": "synthetic_cpu", "torch": torch.__version__, "peft": peft.__version__,
            "transformers": transformers.__version__, "settings": settings, "lora": lora,
            "steps": records, "supervised_tokens": expected_tokens, "changed_adapter_tensors": changed,
            "next_lr": loop.optimizer.param_groups[0]["lr"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_loop.yaml"))
    parser.add_argument("--lora", type=Path, default=Path("configs/lora.yaml"))
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      WANDB_MODE="disabled")
    torch.set_num_threads(1)
    report = check_loop(read_yaml_mapping(args.config), read_yaml_mapping(args.lora)["lora"])
    root = Path("artifacts/sft-loop")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix="check-")) / "report.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report))
    print(f"report={output}")
    print("sft_loop=PASS")


if __name__ == "__main__":
    main()
