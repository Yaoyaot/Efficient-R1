"""Check a local Qwen snapshot and the LoRA parameter budget without GPU allocation."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
import yaml

from efficient_r1.models.lora import attach_lora, projection_shapes
from efficient_r1.utils.config import read_yaml_mapping
from scripts.prepare_assets import verify_files, verify_model


def check_checkpoint(path: Path, shapes: dict[str, tuple[int, int]]) -> None:
    """Read tensor headers only. The snapshot hash is verified separately."""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as tensors:
        keys = set(tensors.keys())
        for name, shape in shapes.items():
            key = f"{name}.weight"
            if key not in keys or tuple(tensors.get_slice(key).get_shape()) != shape:
                raise ValueError(f"{key}: missing or incorrect checkpoint shape")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lora.yaml"))
    parser.add_argument("--config-only", type=Path, metavar="DIR",
                        help="Only inspect pinned config and module shapes, without a checkpoint")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      WANDB_MODE="disabled")
    import peft
    import transformers

    cfg = read_yaml_mapping(args.config)
    settings = cfg["lora"]
    models = yaml.safe_load(Path(cfg["assets"]).read_bytes())["models"]
    asset, = [m for m in models if m["id"] == cfg["model"]]
    directory = args.config_only or Path(asset["path"]).expanduser()
    if args.config_only:
        verify_files(dict(asset, files={"config.json": asset["files"]["config.json"]}), directory)
    else:
        verify_model(asset, directory)
    config = transformers.Qwen2Config.from_json_file(str(directory / "config.json"))
    # Meta tensors expose the full shapes without materializing 1.5B weights.
    with torch.device("meta"):
        model = transformers.Qwen2ForCausalLM(config)
        shapes = projection_shapes(model, settings["target_modules"])
        base = sum(p.numel() for p in model.parameters())
        wrapped = attach_lora(model, settings)
    if not args.config_only:
        check_checkpoint(directory / "model.safetensors", shapes)
    actual = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
    expected = sum(settings["rank"] * (out_dim + in_dim) for out_dim, in_dim in shapes.values())
    total = sum(p.numel() for p in wrapped.parameters())
    if actual != expected or total != base + expected:
        raise RuntimeError("Analytical and injected parameter counts differ")
    report = {
        "model": asset["id"], "revision": asset["revision"], "lora": settings,
        "checkpoint_checked": args.config_only is None, "torch": torch.__version__,
        "peft": peft.__version__, "transformers": transformers.__version__,
        "layers": config.num_hidden_layers, "projections": len(shapes),
        "base_parameters": base, "trainable_parameters": actual, "total_parameters": total,
        "trainable_percent": 100 * actual / total,
    }
    print(json.dumps(report))
    report["weight_shapes_out_in"] = shapes
    root = Path("artifacts/lora")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix="check-")) / "report.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report={output}")
    print("lora_config=PASS" if args.config_only else "lora_check=PASS")


if __name__ == "__main__":
    main()
