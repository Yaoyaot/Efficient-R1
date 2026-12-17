"""CPU-only preflight of all SFT references with the pinned local Qwen tokenizer."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import yaml

from efficient_r1.data.schema import read_split
from efficient_r1.data.sft import IGNORE_INDEX, collate_sft, encode_sft
from efficient_r1.evaluation.evaluator import encode_prompts
from efficient_r1.utils.config import load_config, read_yaml_mapping
from scripts.prepare_assets import MODEL_TEXT_FILES, verify_files


def check_task(task: str, config: dict, evaluation: dict, tokenizer) -> dict:
    manifest = Path(evaluation["data"][task]["manifest"])
    meta = json.loads(manifest.read_bytes())
    expected = config["train_sha256"][task]
    if meta["task"] != task or meta["splits"]["train"]["sha256"] != expected:
        raise ValueError(f"{task}: unexpected train split")
    rows = read_split(manifest, "train")
    if not rows:
        raise ValueError(f"{task}: empty train split")
    lengths, targets = [], []
    for start in range(0, len(rows), 32):
        group = rows[start:start + 32]
        prefixes = encode_prompts(group, tokenizer, evaluation)
        examples = [encode_sft(row, tokenizer, evaluation["system_prompt"],
                               max_length=config["max_sequence_tokens"]) for row in group]
        batch = collate_sft(examples, tokenizer.pad_token_id)
        for i, (example, prefix) in enumerate(zip(examples, prefixes, strict=True)):
            size = len(example.input_ids)
            p = example.prompt_length
            target = list(example.input_ids[p:])
            width = batch["labels"].size(1)
            if (tuple(prefix) != example.input_ids[:p]
                    or batch["input_ids"][i, :size].tolist() != prefix + target
                    or batch["labels"][i].tolist() != [IGNORE_INDEX]*p + target + [IGNORE_INDEX]*(width-size)
                    or batch["attention_mask"][i].tolist() != [1]*size + [0]*(width-size)):
                raise ValueError(f"{example.question_id}: M0 prefix or batch mask mismatch")
            lengths.append(size)
            targets.append(len(target))
    return {"questions": len(rows), "train_sha256": expected, "max_sequence_tokens": max(lengths),
            "max_target_tokens": max(targets), "supervised_tokens": sum(targets),
            "targets_over_generation_limit": sum(n > evaluation["generation"]["max_new_tokens"]
                                                 for n in targets), "truncated": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_mask.yaml"))
    parser.add_argument("--tokenizer-dir", type=Path, help="Local copy of the same verified text files")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      WANDB_MODE="disabled")
    config = read_yaml_mapping(args.config)
    evaluation = load_config(Path(config["evaluation"]))
    assets = yaml.safe_load(Path(evaluation["assets"]).read_bytes())
    asset, = [x for x in assets["models"] if x["id"] == evaluation["model"]]
    path = args.tokenizer_dir or Path(asset["path"]).expanduser()
    files = {k: asset["files"][k] for k in sorted(MODEL_TEXT_FILES)}
    verify_files(dict(asset, files=files), path)
    if any(p.name not in files and (p.suffix in {".json", ".jinja", ".py"} or p.name == "chat_templates")
           and p.name != "configuration.json" for p in path.iterdir()):
        raise ValueError("Unexpected tokenizer files, use a clean snapshot")
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                           trust_remote_code=False)
    template_hash = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    report = {"model": asset["id"], "revision": asset["revision"], "transformers": transformers.__version__,
              "template_sha256": template_hash, "eos_id": tokenizer.eos_token_id,
              "pad_id": tokenizer.pad_token_id, "max_sequence_tokens": config["max_sequence_tokens"],
              "system_prompt": evaluation["system_prompt"], "tasks": {}}
    for task in ("countdown", "gsm8k"):
        stats = check_task(task, config, evaluation, tokenizer)
        report["tasks"][task] = stats
        print(task, json.dumps(stats), flush=True)
    root = Path("artifacts/sft-mask")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix="check-")) / "report.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report={output}")
    print("sft_mask=PASS")


if __name__ == "__main__":
    main()
