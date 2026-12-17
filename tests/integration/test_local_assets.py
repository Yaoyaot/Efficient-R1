"""Stage 0.5 acceptance using the real local 0.5B snapshot and one allocated GPU."""

import json
from pathlib import Path
import socket

import torch


ROOT = Path(__file__).resolve().parents[2]


def test_local_assets(monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    attempts = []

    def offline(original):
        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                attempts.append(sock.family)
                raise RuntimeError("The stage 0.5 forward must run offline")
            return original(sock, address)
        return connect

    for method in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, method, offline(getattr(socket.socket, method)))
    from scripts.smoke_device import main

    code = main(["--config", str(ROOT / "configs/env.yaml")])
    captured = capsys.readouterr()
    print(captured.out, end="")
    assert code == 0, captured.err
    assert not attempts
    report_line, = [line for line in captured.out.splitlines() if line.startswith("report=")]
    report_path = Path(report_line.removeprefix("report="))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert report["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    saved = torch.load(report_path.with_name("round_trip.pt"), map_location="cpu", weights_only=True)
    torch.testing.assert_close(saved["product"], torch.full((2, 2), 3, dtype=torch.bfloat16), atol=0, rtol=0)
    forward = report["forward"]
    assert forward["device"].startswith("cuda:")
    assert forward["weight_dtype"] == "torch.bfloat16"
    assert forward["input_shape"][0] == 1
    assert forward["logits_shape"][:2] == forward["input_shape"]
    assert forward["logits_shape"][2] > 1 and forward["finite"]
