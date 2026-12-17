"""Bounded, offline LoRA smoke on one allocated GPU. No model files are written."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter

import torch
import yaml

from efficient_r1.data.schema import read_split
from efficient_r1.data.sft import SFTExample, encode_sft
from efficient_r1.models.lora import attach_lora
from efficient_r1.trainers.sft_loop import SFTLoop
from efficient_r1.utils.config import load_config, read_yaml_mapping
from efficient_r1.utils.logging import create_run
from efficient_r1.utils.rng import seed_everything
from scripts.prepare_assets import verify_model


TASKS = ("countdown", "gsm8k")
WINDOW = 16
STEPS = 2


def smoke_config(microbatch_size: int | None) -> dict:
    mask = read_yaml_mapping(Path("configs/sft_mask.yaml"))
    evaluation = load_config(Path(mask["evaluation"]))
    adapter = read_yaml_mapping(Path("configs/lora.yaml"))
    train = read_yaml_mapping(Path("configs/sft_loop.yaml"))
    if adapter["model"] != evaluation["model"] or adapter["assets"] != evaluation["assets"]:
        raise ValueError("Expected identical M0 and LoRA model settings")
    if microbatch_size is not None:
        if microbatch_size not in (1, 2):
            raise ValueError("Smoke microbatch size must be 1 or 2")
        train.update(microbatch_size=microbatch_size, accumulation_steps=WINDOW // microbatch_size)
    if (train["epochs"] != 1 or train["microbatch_size"] not in (1, 2)
            or train["microbatch_size"] * train["accumulation_steps"] != WINDOW):
        raise ValueError("SFT smoke requires one epoch and 16 examples per update")
    return {"data": {"task": "sft_smoke"}, "algorithm": {"name": "lora"},
            "sampler": {"name": "longest_train"}, "train": train, "mask": mask,
            "evaluation": evaluation, "adapter": adapter, "steps_per_task": STEPS}


def longest_train(task: str, config: dict, tokenizer) -> list[SFTExample]:
    """Select by actual rendered length, using question ID to break ties."""
    if task not in TASKS:
        raise ValueError("Unknown training task")
    evaluation, mask = config["evaluation"], config["mask"]
    manifest = Path(evaluation["data"][task]["manifest"])
    meta = json.loads(manifest.read_bytes())
    if meta["task"] != task or meta["splits"]["train"]["sha256"] != mask["train_sha256"][task]:
        raise ValueError(f"{task}: unexpected training manifest")
    rows = read_split(manifest, "train")
    if len(rows) < WINDOW * STEPS:
        raise ValueError(f"{task}: insufficient training rows for smoke")
    examples = [encode_sft(row, tokenizer, evaluation["system_prompt"],
                           max_length=mask["max_sequence_tokens"]) for row in rows]
    examples.sort(key=lambda x: (-len(x.input_ids), x.question_id))
    return examples[:WINDOW * STEPS]


def _adapter_vector(model: torch.nn.Module) -> torch.Tensor:
    # Keep diagnostic snapshots off the GPU and outside autograd.
    return torch.cat([p.detach().flatten().cpu() for p in model.parameters() if p.requires_grad])


def check_updates(model: torch.nn.Module, examples: list[SFTExample], pad_id: int,
                  settings: dict) -> list[dict]:
    loop = SFTLoop(model, examples, pad_id, settings)
    if loop.total_steps != STEPS or loop.window_size != WINDOW or len(examples) != STEPS * WINDOW:
        raise ValueError("Expected exactly two complete 16-example windows")
    before = _adapter_vector(model)
    if not torch.isfinite(before).all():
        raise FloatingPointError("Non-finite initial LoRA weights")
    records = []
    for step in loop.run():
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("Frozen backbone received gradients")
        after = _adapter_vector(model)
        delta = torch.linalg.vector_norm(after - before).item()
        if not math.isfinite(delta) or delta <= 0 or step["grad_norm_before_clip"] <= 0:
            raise FloatingPointError(f"Invalid LoRA update at step {step['step']}: delta={delta}")
        step["adapter_delta_l2"] = delta
        if loop.device.type == "cuda":
            step["allocated_after_step_bytes"] = torch.cuda.memory_allocated(loop.device)
            step["peak_allocated_so_far_bytes"] = torch.cuda.max_memory_allocated(loop.device)
        records.append(step)
        before = after
    expected = sum(len(x.input_ids) - x.prompt_length for x in examples)
    if len(records) != STEPS or sum(s["supervised_tokens"] for s in records) != expected:
        raise RuntimeError("Step or token accounting mismatch")
    return records


def load_adapter_model(directory: Path, device: torch.device, lora: dict) -> torch.nn.Module:
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.bfloat16,
    ).to(device)
    model = attach_lora(base, lora)
    if any(p.device != device or p.dtype != (torch.float32 if p.requires_grad else torch.bfloat16)
           for p in model.parameters()):
        raise RuntimeError("Expected BF16 backbone and FP32 adapter on the assigned device")
    return model


def run_task(config: dict, directory: Path, device: torch.device,
             examples: list[SFTExample], pad_id: int) -> dict:
    seed_everything(config["train"]["seed"])
    torch.cuda.reset_peak_memory_stats(device)
    free, capacity = torch.cuda.mem_get_info(device)
    model = load_adapter_model(directory, device, config["adapter"]["lora"])
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    torch.cuda.synchronize(device)
    start = perf_counter()
    steps = check_updates(model, examples, pad_id, config["train"])
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    tokens = sum(s["supervised_tokens"] for s in steps)
    return {
        "trainable_parameters": trainable, "examples": len(examples),
        "max_sequence_tokens": max(len(x.input_ids) for x in examples),
        "max_target_tokens": max(len(x.input_ids) - x.prompt_length for x in examples),
        "supervised_tokens": tokens, "steps": steps, "update_seconds": elapsed,
        "supervised_tokens_per_second": tokens / elapsed,
        "free_before_load_bytes": free, "device_capacity_bytes": capacity,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def _save(directory: Path, report: dict) -> None:
    staging = directory / "report.json.tmp"
    staging.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(directory / "report.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--microbatch-size", type=int, choices=(1, 2),
                        help="Keep 16 examples per optimizer step, adjust accumulation")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    config = smoke_config(args.microbatch_size)
    run = create_run(Path("artifacts/runs"), config)
    print(f"report={run / 'report.json'}", flush=True)
    report = {"run_id": run.name, "scope": "sft_smoke", "status": "RUNNING", "tasks": {},
              "stage": "device", "train": config["train"], "lora": config["adapter"]["lora"],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    start = perf_counter()
    device = None
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available():
            raise RuntimeError("Use one Python process and an allocated CUDA device")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA support is required")
        device = torch.device("cuda", torch.cuda.current_device())
        import peft
        import transformers

        report.update(stage="snapshot", device=torch.cuda.get_device_name(device),
                      python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                      transformers=transformers.__version__, peft=peft.__version__)
        adapter = config["adapter"]
        assets = yaml.safe_load(Path(adapter["assets"]).read_bytes())
        asset, = [item for item in assets["models"] if item["id"] == adapter["model"]]
        directory = Path(asset["path"]).expanduser()
        report["snapshot"] = verify_model(asset, directory)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False)
        for task in TASKS:
            report["stage"] = f"{task}_prepare"
            _save(run, report)
            examples = longest_train(task, config, tokenizer)
            (run / f"{task}_ids.json").write_text(json.dumps([x.question_id for x in examples]),
                                                  encoding="utf-8")
            # Release the previous task's model and allocator cache before measuring again.
            gc.collect()
            torch.cuda.empty_cache()
            report["stage"] = f"{task}_update"
            _save(run, report)
            stats = run_task(config, directory, device, examples, tokenizer.pad_token_id)
            stats["train_sha256"] = config["mask"]["train_sha256"][task]
            report["tasks"][task] = stats
            _save(run, report)
            print(task, json.dumps(stats), flush=True)
        report.update(status="PASS", stage="finished")
    except (RuntimeError, ValueError, TypeError, OSError, KeyError, FloatingPointError,
            ImportError, yaml.YAMLError) as exc:
        report.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        if device is not None and isinstance(exc, torch.cuda.OutOfMemoryError):
            report.update(oom=True, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        raise
    finally:
        if report["status"] == "RUNNING":
            report.update(status="FAILED", error="Interrupted before smoke completed")
        report["elapsed_seconds"] = perf_counter() - start
        _save(run, report)
    print("sft_smoke=PASS")


if __name__ == "__main__":
    main()
