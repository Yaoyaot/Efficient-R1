"""Single-device offline evaluation on the two pinned validation splits."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import torch
import yaml

from ..data.schema import read_split, rl_prompt
from ..rewards.verifier import VERSION, verify
from ..utils.logging import create_run
from ..utils.rng import seed_everything
from .metrics import summarize


def validation_data(config: dict) -> dict[str, list[dict]]:
    data = {}
    for task in ("countdown", "gsm8k"):
        spec = config["data"][task]
        path = Path(spec["manifest"])
        manifest = json.loads(path.read_bytes())
        if manifest["task"] != task or manifest["splits"]["val"]["sha256"] != spec["val_sha256"]:
            raise ValueError(f"{task}: expected the pinned validation split")
        rows = read_split(path, "val")
        if len(rows) != 500:
            raise ValueError(f"{task}: expected 500 validation questions")
        data[task] = rows
    return data


def encode_prompts(rows: list[dict], tokenizer, config: dict) -> list[list[int]]:
    """Preflight every prompt before generating, including for smoke runs."""
    prompts = []
    limit = config["generation"]["max_prompt_tokens"]
    for row in rows:
        question = rl_prompt(row)
        messages = [{"role": "system", "content": config["system_prompt"]},
                    {"role": "user", "content": question["prompt"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if not 0 < len(ids) <= limit:
            raise ValueError(f"{question['id']}: prompt_tokens={len(ids)}, limit={limit}, no truncation")
        prompts.append(ids)
    return prompts


def score_tokens(row: dict, ids: list[int], tokenizer, eos: set[int], limit: int) -> dict:
    """Count the first EOS but exclude it and all subsequent padding from scoring."""
    if not 0 < len(ids) <= limit:
        raise ValueError("Unexpected completion length")
    end = next((i for i, token in enumerate(ids) if token in eos), None)
    if end is None and len(ids) != limit:
        raise ValueError("Generation stopped without EOS before the token limit")
    text = tokenizer.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    result = verify(row, text, finish_reason="length" if end is None else "eos")
    count = len(ids) if end is None else end + 1
    return dict(asdict(result), completion=text, generated_tokens=count, token_ids=ids[:count])


@torch.inference_mode()
def evaluate_batch(rows: list[dict], prompts: list[list[int]], tokenizer, model,
                   gen: dict, eos: set[int]) -> list[dict]:
    """Generate only from prompt IDs. Match consecutive sampled sequences to each row."""
    if model.training or tokenizer.padding_side != "left" or len(prompts) != len(rows):
        raise ValueError("Expected matching left-padded inputs and an eval-mode model")
    batch = tokenizer.pad({"input_ids": prompts}, padding=True, return_attention_mask=True,
                          return_tensors="pt")
    inputs = batch["input_ids"].to(model.device)
    mask = batch["attention_mask"].to(model.device)
    records = [{"id": row["id"], "task": row["task"], "difficulty_bin": row["difficulty_bin"],
                "prompt_tokens": len(ids)} for row, ids in zip(rows, prompts)]
    for mode, n in (("greedy", 1), ("samples", gen["samples"])):
        sampling = mode == "samples"
        sequences = model.generate(
            input_ids=inputs, attention_mask=mask, do_sample=sampling, num_return_sequences=n,
            max_new_tokens=gen["max_new_tokens"], num_beams=1, use_cache=True,
            temperature=gen["temperature"] if sampling else 1.0,
            top_p=gen["top_p"], top_k=gen["top_k"], repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=sorted(eos),
            return_dict_in_generate=False,
        )
        width = inputs.shape[1]
        if not torch.equal(sequences[:, :width], inputs.repeat_interleave(n, dim=0)):
            raise ValueError("Unexpected generation prefix or sequence order")
        tails = sequences[:, width:].tolist()
        for i, row in enumerate(rows):
            answers = [score_tokens(row, ids, tokenizer, eos, gen["max_new_tokens"])
                       for ids in tails[i * n:(i + 1) * n]]
            records[i][mode] = answers if sampling else answers[0]
    return records


def check_eval_settings(config: dict) -> None:
    gen = config["generation"]
    if (config["model"] != "Qwen/Qwen2.5-1.5B-Instruct" or config["algorithm"]["name"] != "m0"
            or config["data"]["task"] != "validation"
            or config["sampler"]["name"] != "greedy_and_sampled"
            or not isinstance(config["system_prompt"], str) or not config["system_prompt"].strip()):
        raise ValueError("Expected the M0 validation protocol")
    for key in ("batch_size", "samples", "max_prompt_tokens", "max_new_tokens"):
        if type(gen[key]) is not int or gen[key] <= 0:
            raise ValueError(f"Expected a positive integer for {key}")
    if (gen["samples"] != 4 or type(gen["temperature"]) is not float or gen["temperature"] <= 0
            or gen["top_p"] != 1.0 or type(gen["top_k"]) is not int or gen["top_k"] != 0):
        raise ValueError("Expected four samples, positive float temperature, top_p=1 and top_k=0")


def _check_protocol(config: dict) -> None:
    check_eval_settings(config)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Launch evaluation with one Python process")


def _evaluate_task(config: dict, directory: Path, task: str, rows: list[dict],
                   encoded: list[list[int]], tokenizer, model, eos: set[int], *, stopping=None) -> dict:
    gen = config["generation"]
    size = 2 if config["scope"] == "smoke" else len(rows)
    seed_everything(config["train"]["seed"])
    records = []
    output = directory / f"{task}.jsonl"
    start = perf_counter()
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for i in range(0, size, gen["batch_size"]):
            if stopping is not None and stopping():
                raise InterruptedError("Stop requested during validation")
            stop = min(i + gen["batch_size"], size)
            batch = evaluate_batch(rows[i:stop], encoded[i:stop], tokenizer, model, gen, eos)
            for record in batch:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            records.extend(batch)
            if stop % 20 == 0 or stop == size:
                print(f"{task} evaluated={stop}/{size}", flush=True)
    elapsed = perf_counter() - start
    if [r["id"] for r in records] != [row["id"] for row in rows[:size]] or len(records) != size:
        raise ValueError(f"{task}: incomplete or reordered predictions")
    stats = summarize(records)
    stats.update(val_sha256=config["data"][task]["val_sha256"],
                 predictions_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                 max_val_prompt_tokens=max(map(len, encoded)), questions_truncated=0,
                 evaluation_seconds=elapsed)
    return stats


def _run(config: dict, directory: Path, start: float) -> dict:
    # The existing standalone asset verifier also rejects unpinned adapters and templates.
    from scripts.prepare_assets import verify_model

    data = validation_data(config)
    assets = yaml.safe_load(Path(config["assets"]).read_bytes())
    asset, = [item for item in assets["models"] if item["id"] == config["model"]]
    path = Path(asset["path"]).expanduser()
    snapshot = verify_model(asset, path)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("M0 requires an allocated BF16 CUDA device")
    import transformers

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                           trust_remote_code=False)
    tokenizer.padding_side = "left"
    prompts = {task: encode_prompts(rows, tokenizer, config) for task, rows in data.items()}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16,
    ).to(device).eval()
    end = model.generation_config.eos_token_id
    eos = {end} if isinstance(end, int) else set(end or [])
    if not eos or tokenizer.eos_token_id not in eos or tokenizer.pad_token_id is None:
        raise ValueError("Missing or inconsistent tokenizer/model EOS and padding IDs")
    gen = config["generation"]
    if gen["max_prompt_tokens"] + gen["max_new_tokens"] > model.config.max_position_embeddings:
        raise ValueError("Generation would exceed the model context")
    summary = {
        "run_id": directory.name, "scope": config["scope"], "verifier": VERSION, "model": snapshot,
        "seed": config["train"]["seed"], "generation": gen, "system_prompt": config["system_prompt"],
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device), "dtype": str(model.dtype),
        "eos_ids": sorted(eos), "pad_id": tokenizer.pad_token_id, "tasks": {},
    }
    for task, rows in data.items():
        summary["tasks"][task] = _evaluate_task(config, directory, task, rows, prompts[task],
                                                tokenizer, model, eos)
    elapsed = perf_counter() - start
    summary.update(elapsed_seconds=elapsed, gpu_hours=elapsed / 3600,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                   finished_utc=datetime.now(timezone.utc).isoformat())
    return summary


def evaluate(config: dict, root: Path, *, smoke: bool) -> Path:
    _check_protocol(config)
    config = dict(config, scope="smoke" if smoke else "full_val")
    directory = create_run(root, config)
    print(f"run_dir={directory} scope={config['scope']}", flush=True)
    start = perf_counter()
    try:
        summary = _run(config, directory, start)
        staging = directory / "summary.json.tmp"
        staging.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        staging.replace(directory / "summary.json")
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, yaml.YAMLError) as error:
        (directory / "error.txt").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
        raise
    for task, stats in summary["tasks"].items():
        keys = ("questions", "greedy", "sampled", "max_val_prompt_tokens", "evaluation_seconds")
        print(task, json.dumps({k: stats[k] for k in keys}))
    print(f"elapsed_seconds={summary['elapsed_seconds']:.2f} "
          f"peak_allocated_bytes={summary['peak_allocated_bytes']} "
          f"peak_reserved_bytes={summary['peak_reserved_bytes']}")
    print(f"summary={directory / 'summary.json'}")
    print("m0_smoke=PASS" if smoke else "m0_evaluation=PASS")
    return directory
