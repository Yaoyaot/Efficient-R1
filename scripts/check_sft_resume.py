"""Compare uninterrupted CPU SFT with a new Python process resuming an adapter."""

import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from efficient_r1.data.sft import SFTExample
from efficient_r1.models.lora import attach_lora
from efficient_r1.trainers.sft_loop import SFTLoop
from efficient_r1.utils.config import read_yaml_mapping
from efficient_r1.utils.rng import seed_everything
from efficient_r1.utils.sft_checkpoint import restore_checkpoint, save_checkpoint


def tiny_loop() -> tuple[SFTLoop, str]:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    train = dict(read_yaml_mapping(Path("configs/sft_loop.yaml")), epochs=2)
    seed_everything(train["seed"])
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
        eos_token_id=1, pad_token_id=0, use_cache=False,
    ))
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p.detach().numpy().tobytes())
    # Only this fixture uses dropout, so a forgotten RNG restore changes later gradients.
    lora = dict(read_yaml_mapping(Path("configs/lora.yaml"))["lora"], dropout=0.1)
    rows = [SFTExample(f"toy-{i}", (2, i + 3, 23) + (24 + i,) * (1 + i % 4) + (1,), 3)
            for i in range(19)]
    return SFTLoop(attach_lora(model, lora), rows, 0, train), digest.hexdigest()


def trace(loop: SFTLoop):
    for record in loop.run():
        yield dict(record, ids=loop.last_question_ids, rng=[random.random(), float(np.random.rand()),
                                                          torch.rand(()).item()])


def snapshot(loop: SFTLoop, records: list) -> dict:
    return {"records": records, "supervised_tokens": loop.supervised_tokens,
            "adapter": {k: v.detach().clone() for k, v in loop.model.named_parameters() if v.requires_grad},
            "optimizer": loop.optimizer.state_dict(), "scheduler": loop.scheduler.state_dict()}


def _resume_worker(root: Path) -> None:
    torch.set_num_threads(1)
    loop, base = tiny_loop()
    seed_everything(12345)
    restore_checkpoint(loop, root, base_sha256=base)
    records = list(trace(loop))
    torch.save(snapshot(loop, records), root / "comparison.pt")


def main() -> None:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      WANDB_MODE="disabled")
    torch.set_num_threads(1)
    parent = Path("artifacts/sft-resume")
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=parent, prefix="check-")).resolve()
    print(f"run_dir={root}", flush=True)
    continuous, base = tiny_loop()
    reference = list(trace(continuous))
    interrupted, fingerprint = tiny_loop()
    first = next(trace(interrupted))
    if first != reference[0] or fingerprint != base:
        raise RuntimeError("CPU control and interrupted run differ before checkpointing")
    path = save_checkpoint(interrupted, root, base_sha256=base)
    process = multiprocessing.get_context("spawn").Process(target=_resume_worker, args=(root,))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"Resume worker exited with {process.exitcode}")
    actual = torch.load(root / "comparison.pt", map_location="cpu", weights_only=True)
    expected = snapshot(continuous, reference[1:])
    if actual["records"] != expected["records"]:
        raise RuntimeError("Resumed order, RNG probes or step metrics differ")
    torch.testing.assert_close(actual["adapter"], expected["adapter"], rtol=0, atol=0)
    torch.testing.assert_close(actual["optimizer"], expected["optimizer"], rtol=0, atol=0)
    if (actual["scheduler"] != expected["scheduler"]
            or actual["supervised_tokens"] != expected["supervised_tokens"]):
        raise RuntimeError("Resumed scheduler or token counter differs")
    report = {"scope": "synthetic_cpu", "torch": str(torch.__version__), "checkpoint": path.name,
              "resumed_steps": [s["step"] for s in actual["records"]],
              "examples_seen": sum(s["examples"] for s in reference),
              "supervised_tokens": continuous.supervised_tokens, "exact_match": True}
    (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    print("sft_resume=PASS")


if __name__ == "__main__":
    main()
