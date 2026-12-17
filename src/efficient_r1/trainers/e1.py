"""Train one independent adapter per task, then evaluate its saved final update."""

from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import platform
import signal
import tempfile
from time import perf_counter

import torch
import yaml

from ..data.schema import read_split
from ..data.sft import encode_sft
from ..evaluation.evaluator import _check_protocol, _evaluate_task, encode_prompts, validation_data
from ..rewards.verifier import VERSION
from ..utils.config import load_config, read_yaml_mapping
from ..utils.logging import create_run, open_run
from ..utils.rng import seed_everything
from ..utils.sft_checkpoint import restore_checkpoint, save_checkpoint
from .sft_loop import SFTLoop


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(config: dict) -> dict:
    """Include the referenced settings in the run's immutable configuration."""
    mask = read_yaml_mapping(Path(config["mask"]))
    evaluation = load_config(Path(mask["evaluation"]))
    _check_protocol(evaluation)
    adapter = read_yaml_mapping(Path(config["adapter"]))
    train = dict(read_yaml_mapping(Path(config["loop"])), seed=config["train"]["seed"])
    if (config["data"]["task"] != "e1" or config["sampler"]["name"] != "shuffle"
            or train["epochs"] != 1 or train["microbatch_size"] * train["accumulation_steps"] != 16
            or type(config["save_every"]) is not int or config["save_every"] <= 0
            or any(adapter[k] != evaluation[k] for k in ("model", "assets"))):
        raise ValueError("E1 requires one epoch, 16 examples per update and the M0 base")
    return dict(config, train=train, mask=mask, adapter=adapter, evaluation=evaluation,
                baseline_sha256=_sha(Path(config["baseline"])))


def check_baseline(config: dict, m0: dict, snapshot: dict) -> None:
    ev = config["evaluation"]
    if (m0["scope"] != "full_val" or m0["verifier"] != VERSION or m0["model"] != snapshot
            or m0["generation"] != ev["generation"] or m0["system_prompt"] != ev["system_prompt"]
            or m0["seed"] != ev["train"]["seed"]):
        raise ValueError("Incompatible M0 model, scope, verifier or evaluation protocol")
    for task in ("countdown", "gsm8k"):
        stats = m0["tasks"][task]
        if (stats["questions"] != 500 or sum(stats["sampled"]["groups_by_correct_count"]) != 500
                or stats["val_sha256"] != ev["data"][task]["val_sha256"]):
            raise ValueError(f"{task}: incompatible M0 validation data")


def select_start(task: str, m0: dict, m1: dict) -> dict:
    """Apply the pre-registered E1 rule in docs/experiment_protocol.md."""
    if m0["questions"] != m1["questions"] or m0["val_sha256"] != m1["val_sha256"]:
        raise ValueError("Different M0 and M1 validation sets")
    old, new = m0["sampled"], m1["sampled"]
    before, after = m0["greedy"]["accuracy"], m1["greedy"]["accuracy"]
    if task == "countdown" and new["all_correct_rate"] >= 0.95:
        choice, reason = "M0", "countdown_saturated"
    elif new["mixed_rate"] <= 0 or new["mixed_rate"] < 0.5 * old["mixed_rate"]:
        choice, reason = "M0", "insufficient_mixed_groups"
    elif (after, new["mixed_rate"]) > (before, old["mixed_rate"]):
        choice, reason = "M1", "higher_accuracy" if after > before else "more_mixed_groups"
    else:
        choice, reason = "M0", "no_gain"
    return {"choice": choice, "reason": reason, "greedy_m0": before, "greedy_m1": after,
            "groups_m0": old["groups_by_correct_count"], "groups_m1": new["groups_by_correct_count"],
            "mixed_m0": old["mixed_rate"], "mixed_m1": new["mixed_rate"]}


def _fit(loop: SFTLoop, root: Path, base: str, interval: int, log: Path, stopping) -> Path:
    if (root / "refs.json").exists():
        path = restore_checkpoint(loop, root, base_sha256=base)
        print(f"restored={path}", flush=True)
        if loop.completed_steps == loop.total_steps:
            return path
    with log.open("x", encoding="utf-8") as stream:
        for row in loop.run():
            step = row["step"]
            row["clipped"] = row["grad_norm_before_clip"] > loop.settings["max_grad_norm"]
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if step == 1 or step % 25 == 0 or step == loop.total_steps:
                print(f"{root.parent.name} step={step}/{loop.total_steps} loss={row['loss']:.5f} "
                      f"lr={row['lr']:.4g}", flush=True)
            stop = stopping()
            if step % interval == 0 or step == loop.total_steps or stop:
                path = save_checkpoint(loop, root, base_sha256=base)
                print(f"checkpoint={path}", flush=True)
            if stop:
                raise InterruptedError("Stop requested during training")
    return path


def _examples(task: str, config: dict, tokenizer) -> list:
    ev, mask = config["evaluation"], config["mask"]
    manifest = Path(ev["data"][task]["manifest"])
    meta = json.loads(manifest.read_bytes())
    if meta["task"] != task or meta["splits"]["train"]["sha256"] != mask["train_sha256"][task]:
        raise ValueError(f"{task}: wrong training split")
    return [encode_sft(row, tokenizer, ev["system_prompt"], max_length=mask["max_sequence_tokens"])
            for row in read_split(manifest, "train")]


def _new_loop(config, directory, device, examples, pad_id) -> SFTLoop:
    from scripts.smoke_sft import load_adapter_model

    seed_everything(config["train"]["seed"])
    model = load_adapter_model(directory, device, config["adapter"]["lora"])
    return SFTLoop(model, examples, pad_id, config["train"])


@contextmanager
def _measure(attempt: Path, device: torch.device, label: str):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    try:
        yield
    finally:
        _write(attempt / f"{label}.cost.json", {
            "seconds": perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        })


def _run_tasks(config: dict, run: Path, attempt: Path, device: torch.device,
               stopping) -> dict:
    from scripts.prepare_assets import verify_model
    import peft
    import transformers

    ev = config["evaluation"]
    assets = yaml.safe_load(Path(ev["assets"]).read_bytes())
    asset, = [item for item in assets["models"] if item["id"] == ev["model"]]
    directory = Path(asset["path"]).expanduser()
    snapshot = verify_model(asset, directory)
    base = snapshot["files"]["model.safetensors"]["sha256"]
    m0 = json.loads(Path(config["baseline"]).read_bytes())
    check_baseline(config, m0, snapshot)
    data = validation_data(ev)
    tokenizer = transformers.AutoTokenizer.from_pretrained(directory, local_files_only=True,
                                                          trust_remote_code=False)
    tokenizer.padding_side = "left"
    summary = {"run_id": run.name, "scope": "full_val", "model": snapshot, "verifier": VERSION,
               "baseline_run": m0["run_id"], "generation": ev["generation"],
               "seed": ev["train"]["seed"], "train_seed": config["train"]["seed"],
               "system_prompt": ev["system_prompt"], "tasks": {}, "training": {}, "selection": {},
               "python": platform.python_version(), "torch": str(torch.__version__),
               "transformers": transformers.__version__, "peft": peft.__version__,
               "device": torch.cuda.get_device_name(device), "cuda": torch.version.cuda}
    for task, rows in data.items():
        if stopping():
            raise InterruptedError("Stop requested before next task")
        work = run / task
        work.mkdir(exist_ok=True)
        root = work / "checkpoints"
        result = work / "validation.json"
        with _measure(attempt, device, f"{task}_train"):
            examples = _examples(task, config, tokenizer)
            loop = _new_loop(config, directory, device, examples, tokenizer.pad_token_id)
            path = _fit(loop, root, base, config["save_every"], attempt / f"{task}.jsonl", stopping)
            if (loop.completed_steps != loop.total_steps or
                    loop.supervised_tokens != sum(len(x.input_ids) - x.prompt_length for x in examples)):
                raise RuntimeError(f"{task}: incomplete SFT")
            adapter_hash = _sha(path / "adapter_model.safetensors")
            summary["training"][task] = {
                "train_sha256": config["mask"]["train_sha256"][task],
                "examples": len(examples), "supervised_tokens": loop.supervised_tokens,
                "steps": loop.completed_steps, "checkpoint": path.relative_to(run).as_posix(),
                "adapter_sha256": adapter_hash,
            }
            del loop
        if stopping():
            raise InterruptedError("Stop requested before validation")
        if result.exists():
            cached = json.loads(result.read_bytes())
            stats = cached["stats"]
            if (cached["adapter_sha256"] != adapter_hash or
                    _sha(run / cached["predictions"]) != stats["predictions_sha256"]):
                raise ValueError("Saved predictions or adapter changed")
        else:
            with _measure(attempt, device, f"{task}_eval"):
                # Verify the actual on-disk adapter before spending a full validation pass.
                loop = _new_loop(config, directory, device, examples, tokenizer.pad_token_id)
                if restore_checkpoint(loop, root, base_sha256=base) != path:
                    raise RuntimeError("Unexpected validation checkpoint")
                model = loop.model.eval()
                del loop
                eos = model.generation_config.eos_token_id
                eos = {eos} if isinstance(eos, int) else set(eos or [])
                if sorted(eos) != m0["eos_ids"] or tokenizer.pad_token_id != m0["pad_id"]:
                    raise ValueError("M0 and M1 token boundaries differ")
                prompts = encode_prompts(rows, tokenizer, ev)
                outputs = attempt / "predictions"
                outputs.mkdir(exist_ok=True)
                stats = _evaluate_task(dict(ev, scope="full_val"), outputs, task, rows,
                                       prompts, tokenizer, model, eos, stopping=stopping)
                del model
                _write(result, {"adapter_sha256": adapter_hash, "stats": stats,
                                "predictions": (outputs / f"{task}.jsonl").relative_to(run).as_posix()})
        summary["tasks"][task] = stats
        choice = select_start(task, m0["tasks"][task], stats)
        choice.update(base_sha256=base, adapter_sha256=adapter_hash if choice["choice"] == "M1" else None)
        summary["selection"][task] = choice
        print(task, json.dumps(choice), flush=True)
    return summary


def run_e1(config: dict, root: Path, resume: str | None = None) -> Path:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("E1 requires an allocated BF16 CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    config = resolve(config)
    if resume is not None:
        if open_run(root, resume) != config:
            raise ValueError("E1 resume settings or M0 summary changed")
        run = root / resume
        if (run / "summary.json").exists():
            raise ValueError("This E1 run already finished")
    else:
        run = create_run(root, config)
    print(f"run_dir={run}", flush=True)
    attempt = Path(tempfile.mkdtemp(dir=run.resolve(), prefix="attempt-"))
    run = run.resolve()
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGTERM, signal.SIGINT)}
    start = perf_counter()
    status = {"status": "RUNNING"}
    _write(attempt / "status.json", status)
    try:
        summary = _run_tasks(config, run, attempt, device, lambda: stop)
        costs = {str(p.relative_to(run)): json.loads(p.read_bytes())
                 for p in sorted(run.glob("attempt-*/*.cost.json"))}
        summary["costs"] = costs
        for phase in ("train", "eval"):
            summary[f"{phase}_gpu_hours"] = sum(
                c["seconds"] for k, c in costs.items() if k.endswith(f"_{phase}.cost.json")) / 3600
        _write(run / "summary.json", summary)
        status["status"] = "PASS"
    except BaseException as exc:
        status.update(status="STOPPED" if isinstance(exc, InterruptedError) else "FAILED",
                      error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for s, previous in handlers.items():
            signal.signal(s, previous)
        status["elapsed_seconds"] = perf_counter() - start
        _write(attempt / "status.json", status)
    print(f"summary={run / 'summary.json'}")
    print("e1=PASS")
    return run
