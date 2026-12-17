"""One resumable main-v1 test matrix. No training, model selection or partial scores."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter
import uuid

import torch
import torch.distributed as dist

from ..data.schema import read_split
from ..trainers.ddp import _adapter_digest
from ..trainers.online_loop import _load, _peaks, _write
from ..utils.checkpoint import read_last, stop_requests
from ..utils.logging import _source_hash
from ..utils.rng import seed_everything
from ..utils.sft_checkpoint import _capture_rng, _restore_rng
from .bootstrap import compare
from .error_analysis import candidates
from .evaluator import encode_prompts, evaluate_batch
from .training_stats import PINS, adapter, inputs, preflight

WORLD = 4
CHUNK = 20  # Ten intact batches per rank, except at the split tail.


def _save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(sha256(data).hexdigest().encode() + b"\n" + data)
    tmp.replace(path)


def _read(path):
    digest, data = path.read_bytes().split(b"\n", 1)
    if sha256(data).hexdigest().encode() != digest:
        raise ValueError(f"Corrupt final artifact: {path}")
    return json.loads(data)


def _rng(device):
    state = _capture_rng(device)
    for key in ("cpu", "cuda"):
        if state[key] is not None:
            state[key] = state[key].tolist()
    return state


def _restore(state, device):
    v, keys, cached = state["python"]
    state["python"] = (v, tuple(keys), cached)
    for key in ("cpu", "cuda"):
        if state[key] is not None:
            state[key] = torch.tensor(state[key], dtype=torch.uint8)
    _restore_rng(state, device)


def _chunks(root, job, rows, rank):
    local = rows[rank::WORLD]
    for start in range(0, (len(rows) + WORLD - 1) // WORLD, CHUNK):
        label = f"{job}/rank-{rank}/{start:04d}"
        yield root / (label + ".chunk"), label, local[start:start + CHUNK]


def _verified(path, label, rows):
    payload = _read(path)
    if (payload["label"] != label or [(r["id"], r["task"], r["difficulty_bin"]) for r in payload["records"]]
            != [(r["id"], r["task"], r["difficulty_bin"]) for r in rows]):
        raise ValueError(f"Wrong held-out shard: {path}")
    return payload


def _process(root, job, rows, rank, device, cfg, actor, tokenizer, eos, pause):
    seed_everything(cfg["eval_seed"] + rank)
    gen = cfg["eval_generation"]
    size = gen["batch_size"]
    for path, label, part in _chunks(root, job, rows, rank):
        if path.exists():
            _restore(_verified(path, label, part)["rng"], device)
        else:
            prompts = encode_prompts(part, tokenizer, cfg)
            records = []
            for i in range(0, len(part), size):
                records.extend(evaluate_batch(part[i:i+size], prompts[i:i+size], tokenizer, actor, gen, eos))
            _save(path, dict(label=label, records=records, rng=_rng(device)))
            if rank == 0:
                print(f"completed={label}", flush=True)
        if pause():
            return False
    return True


def _install(actor, root, expected):
    path, manifest = read_last(root)
    params = {k: p for k, p in actor.named_parameters() if p.requires_grad}
    if list(params) != manifest["parameters"]:
        raise ValueError(f"LoRA parameter order changed: {root}")
    state = adapter(path, list(params), expected)
    with torch.no_grad():
        for name, p in params.items():
            if state[name].shape != p.shape or state[name].dtype != p.dtype:
                raise ValueError(f"LoRA shape or dtype changed: {name}")
            p.copy_(state[name])
        if _adapter_digest(actor) != expected:
            raise ValueError(f"Loaded LoRA differs from validation: {root}")
    actor.eval()


def _evaluate_task(root, task, cfg, report, rank, device, pause):
    model, = cfg["models"]
    actor, reference, tokenizer = _load(dict(model, files=dict(model["files"])), cfg, device, root.parent)
    del reference
    tokenizer.padding_side = "left"
    end = actor.generation_config.eos_token_id
    eos = {end} if isinstance(end, int) else set(end)
    if tokenizer.eos_token_id not in eos or tokenizer.pad_token_id is None:
        raise ValueError("Incompatible tokenizer")
    data = {s: read_split(Path(cfg["manifest"]), s) for s in PINS[task]["splits"]}
    for key, arm in report["methods"].items():
        _install(actor, root.parent / report["run_id"] / key, arm["final_adapter_sha256"])
        for split, rows in data.items():
            if not _process(root, f"{task}/{key}/{split}", rows, rank, device, cfg,
                            actor, tokenizer, eos, pause):
                return False
    return True


def _collect(root, job, rows):
    records = []
    for rank in range(WORLD):
        for path, label, part in _chunks(root, job, rows, rank):
            for r in _verified(path, label, part)["records"]:
                for answer in [r["greedy"], *r["samples"]]:
                    if answer["generated_tokens"] != len(answer.pop("token_ids")):
                        raise ValueError(f"Invalid output length: {label}")
                records.append(r)
    return records


def aggregate(root: Path, plans: dict) -> dict:
    """Read-only with respect to predictions. Publish only after the entire matrix passes."""
    if not (root / "generated").is_file():
        raise ValueError("Final predictions incomplete. Continue with --evaluate --resume.")
    _read(root / "generated")
    identity = _read(root / "identity")
    training = _read(root / "training")
    results, cases = {}, []
    for task, (cfg, report) in plans.items():
        for split in PINS[task]["splits"]:
            rows = read_split(Path(cfg["manifest"]), split)
            arms = {key: _collect(root, f"{task}/{key}/{split}", rows) for key in report["methods"]}
            stats = compare(arms, cfg["methods"], cfg["seeds"], cfg["eval_seed"])
            review = candidates(arms, training[task], cfg["seeds"], split)
            results[f"{task}/{split}"] = dict(**stats, review=review)
            for item in review["cases"]:
                seed = item["arm"].split("-")[1]
                pair = {}
                for method in ("s0", "s3"):
                    record = next(r for r in arms[f"{method}-{seed}"] if r["id"] == item["id"])
                    pair[method] = dict(greedy=record["greedy"], samples=record["samples"])
                cases.append(dict(task=task, split=split, **item, **pair))
    metrics = [arm for entry in results.values() for arm in entry["methods"].values()]
    sessions = [json.loads(p.read_bytes()) for p in sorted((root / "sessions").glob("*.json"))]
    tokens = sum(x[mode]["generated_tokens"] for x in metrics for mode in ("greedy", "sampled"))
    summary = dict(status="PASS", **identity, training=training, results=results, sessions=sessions,
                   question_runs=sum(x["questions"] for x in metrics), generated_tokens=tokens,
                   recorded_gpu_hours=sum(s["wall_s"] * WORLD / 3600 for s in sessions),
                   review_cases=len(cases))
    _write(root / "review-local.json", cases)
    _write(root / "summary.json", summary)
    print(f"summary={root / 'summary.json'}\nfinal_report=PASS", flush=True)
    return summary


def _identity(plans):
    cfg = plans["countdown"][0]
    versions = dict(torch=str(torch.__version__), transformers=version("transformers"), peft=version("peft"))
    for task, (_, report) in plans.items():
        if any(report[k] != v for k, v in versions.items()):
            raise ValueError(f"Runtime differs from {task} validation: expected "
                             f"{report['torch']}, {report['transformers']}, {report['peft']}")
    return dict(scope="final-main-v1", source_sha256=_source_hash(), inputs=PINS,
                protocol_sha256=cfg["protocol_sha256"], lock_sha256=cfg["environment_lock_sha256"],
                verifier=cfg["verifier"], eval_generation=cfg["eval_generation"], eval_seed=cfg["eval_seed"],
                world_size=WORLD, **versions, cuda=torch.version.cuda)


@contextmanager
def _lock(root, rank):
    if rank:
        yield
        return
    import fcntl

    with (root.parent / ".final-main-v1.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _worker(root, plans, device, resume, minutes):
    rank = dist.get_rank()
    started = perf_counter()
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    identity = _identity(plans)
    with _lock(root, rank), stop_requests(True) as requested:
        if rank == 0:
            if (root / "generated").exists() or (root / "summary.json").exists():
                raise ValueError("Already generated. Use CPU report only.")
            if root.exists() != resume:
                raise ValueError("Use --resume only for an existing, incomplete final-main-v1")
            print(f"run_dir={root} session_minutes={minutes} checking all 12 endpoints", flush=True)
            training = {task: preflight(root.parent, task, *plan) for task, plan in plans.items()}
            if resume:
                if _read(root / "identity") != identity or _read(root / "training") != training:
                    raise ValueError("Final run or training diagnostics changed")
            else:
                root.mkdir()
                _save(root / "identity", identity)
                _save(root / "training", training)
            (root / "sessions").mkdir(exist_ok=True)
            print("final_preflight=PASS", flush=True)
        dist.barrier()
        if _read(root / "identity") != identity:
            raise ValueError("Worker environment differs from frozen session")

        def pause():
            stop = requested() or (minutes > 0 and perf_counter() - started >= minutes * 60)
            vote = torch.tensor(int(stop), device=device)
            dist.all_reduce(vote, op=dist.ReduceOp.MAX)
            return bool(vote.item())

        try:
            complete = all(_evaluate_task(root, task, *plan, rank, device, pause) for task, plan in plans.items())
            peaks = [None] * WORLD
            dist.all_gather_object(peaks, dict(gpu=torch.cuda.get_device_name(device), **_peaks(device)))
            if rank == 0:
                status = "GENERATED" if complete else "PAUSED"
                session = dict(started_utc=now, wall_s=perf_counter() - started, session_minutes=minutes,
                               status=status, rank_peaks=peaks)
                _write(root / "sessions" / f"{now}-{uuid.uuid4().hex}.json", session)
                if complete:
                    _save(root / "generated", session)
                    aggregate(root, plans)
                else:
                    print("final_report=PAUSED", flush=True)
            dist.barrier()
        except Exception as exc:
            _write(root / f"failure-{rank}-{uuid.uuid4().hex}.json",
                   dict(error=type(exc).__name__, message=str(exc), seconds=perf_counter()-started, **_peaks(device)))
            raise


def run(runs: Path, evaluate: bool, resume: bool, minutes: int | None) -> None:
    root = runs / "final-main-v1"
    plans = {task: inputs(task, runs) for task in PINS}
    if not evaluate:
        if resume or minutes is not None:
            raise ValueError("--resume and --session-minutes require --evaluate")
        if not (root / "generated").is_file():
            raise ValueError("No complete final matrix available for reporting")
        with _lock(root, 0):
            if _read(root / "identity") != _identity(plans):
                raise ValueError("Use the frozen reporting environment")
            aggregate(root, plans)
        return
    if minutes is None:
        minutes = plans["countdown"][0]["session_minutes"]
    if minutes < 0 or int(os.environ.get("WORLD_SIZE", 0)) != WORLD or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != WORLD:
        raise ValueError("Use four local torchrun workers and a nonnegative session length")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported() or torch.cuda.device_count() < WORLD or not dist.is_nccl_available():
        raise ValueError("Final evaluation requires four visible GPUs, BF16 and NCCL")
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    try:
        _worker(root, plans, device, resume, minutes)
    finally:
        dist.destroy_process_group()
