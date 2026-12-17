"""Run the stage 0.5 BF16 and local model checks on one allocated CUDA device."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def check_round_trip(device: torch.device, checkpoint: Path) -> list:
    left = torch.ones((2, 3), dtype=torch.bfloat16).to(device)
    right = torch.ones((3, 2), dtype=torch.bfloat16).to(device)
    product = left @ right
    expected = torch.full((2, 2), 3, dtype=torch.bfloat16)
    torch.testing.assert_close(product, expected.to(device), atol=0, rtol=0)
    torch.testing.assert_close(product.cpu(), expected, atol=0, rtol=0)

    torch.save({"product": product}, checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)["product"]
    torch.testing.assert_close(saved, expected, atol=0, rtol=0)
    torch.testing.assert_close(saved.to(device), product, atol=0, rtol=0)
    return saved.tolist()


@torch.inference_mode()
def check_local_forward(directory: Path, prompt: str, device: torch.device) -> dict:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      WANDB_MODE="disabled")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not directory.is_dir():
        raise FileNotFoundError(f"Local model directory from assets config is missing: {directory}")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True)["input_ids"]
    if ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("Expected a nonempty [1,T] int64 input from the chat template")
    if tokenizer(rendered, add_special_tokens=False)["input_ids"] != ids[0].tolist():
        raise ValueError("Rendered chat encodes differently from apply_chat_template")

    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16, use_safetensors=True,
                                                local_files_only=True, trust_remote_code=False)
    model.to(device).eval()
    first_weight = next(model.parameters())
    if first_weight.device != device or first_weight.dtype != torch.bfloat16:
        raise RuntimeError("Model weights did not reach the requested BF16 device")
    ids = ids.to(device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    expected_shape = (1, ids.shape[1], model.config.vocab_size)
    if logits.shape != expected_shape or logits.device != device or logits.requires_grad:
        raise RuntimeError(f"Unexpected logits: shape={list(logits.shape)}, device={logits.device}, "
                           f"requires_grad={logits.requires_grad}, expected shape={expected_shape} on {device}")
    if not logits.is_floating_point() or not torch.isfinite(logits).all().item():
        raise ValueError("Logits must be finite floating-point values")
    return {"input_shape": list(ids.shape), "logits_shape": list(logits.shape),
            "weight_dtype": str(first_weight.dtype), "logits_dtype": str(logits.dtype),
            "device": str(device), "finite": True}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/env.yaml")
    args = parser.parse_args(argv)
    output = ROOT / "artifacts" / "device-smoke"
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=output, prefix="run-"))
    report_path = run / "report.json"
    report = {"status": "FAILED", "stage": "config", "torch": str(torch.__version__),
              "cuda_build": torch.version.cuda}
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        assets = yaml.safe_load((ROOT / config["assets_config"]).read_text(encoding="utf-8"))
        matches = [model for model in assets["models"] if model["id"] == config["smoke_model"]]
        if len(matches) != 1:
            raise ValueError(f"Expected one local entry for {config['smoke_model']} in the asset config")
        asset = matches[0]
        report.update(model=asset["id"], configured_revision=asset["revision"])
        report["stage"] = "cuda"
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run in the allocated GPU session with qwen-grpo active.")
        device = torch.device("cuda", torch.cuda.current_device())
        report.update(device=str(device), gpu=torch.cuda.get_device_name(device),
                      visible_count=torch.cuda.device_count(),
                      native_bf16=torch.cuda.is_bf16_supported(including_emulation=False))
        report["stage"] = "matmul_checkpoint"
        report["product"] = check_round_trip(device, run / "round_trip.pt")
        report["stage"] = "local_forward"
        directory = ROOT / Path(asset["path"]).expanduser()
        report["forward"] = check_local_forward(directory, config["prompt"], device)
        torch.cuda.synchronize(device)
        report.update(stage="complete", status="PASS")
    except Exception as error:
        # Keep the failing stage and complete traceback for the operator.
        report["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()

    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report={report_path}")
    print(f"device_smoke={report['status']}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
