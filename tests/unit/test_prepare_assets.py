import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


PROJECT = Path(__file__).resolve().parents[2]


class AssetVerifierTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        (self.root / "scripts").mkdir()
        self.script = self.root / "scripts" / "prepare_assets.py"
        shutil.copyfile(PROJECT / "scripts" / self.script.name, self.script)
        self.config = yaml.safe_load((PROJECT / "configs/assets.yaml").read_text(encoding="utf-8"))
        self.config["gsm8k"]["splits"] = {"train": 1, "test": 1}
        fixture = {
            "config.json": b'{"model_type":"qwen2"}',
            "tokenizer_config.json": b'{"chat_template":"{{ messages }}"}',
            "train.jsonl": b'{"question":"q1","answer":"a1"}\n',
            "test.jsonl": b'{"question":"q2","answer":"a2"}\n',
        }
        for asset in [self.config["gsm8k"], *self.config["models"]]:
            folder = self.root / asset["path"]
            folder.mkdir(parents=True)
            for name in asset["files"]:
                data = fixture.get(name, name.encode())
                (folder / name).write_bytes(data)
                asset["files"][name] = hashlib.sha256(data).hexdigest()

    def verify(self, *args):
        config = self.root / "assets.yaml"
        config.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        return subprocess.run([sys.executable, "-B", str(self.script), "--verify", "--config", str(config), *args],
                              capture_output=True, text=True, timeout=30)

    def test_manifest_covers_both_models_and_splits(self):
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest, = self.root.glob("artifacts/manifests/*/assets.json")
        dataset, small, large = json.loads(manifest.read_text())["assets"]
        self.assertEqual(dataset["split_rows"], {"train": 1, "test": 1})
        for record in (small, large):
            self.assertEqual(record["chat_template_sha256"], hashlib.sha256(b"{{ messages }}").hexdigest())
            self.assertIn("model.safetensors", record["files"])
            self.assertIn("LICENSE", record["files"])

    def test_bad_weights_and_missing_files_never_publish_a_manifest(self):
        small, large = [self.root / item["path"] for item in self.config["models"]]
        (small / "model.safetensors").write_bytes(b"git lfs pointer or damaged bytes")
        (large / "tokenizer.json").unlink()
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA256 mismatch", result.stderr)
        self.assertIn("tokenizer.json", result.stderr)
        self.assertFalse((self.root / "artifacts").exists())

    def test_lf_restoration_is_opt_in_backed_up_and_repeatable(self):
        licenses = []
        lf = b"\nlicense text\nlast line"
        crlf = lf.replace(b"\n", b"\r\n")
        for model in self.config["models"]:
            model["files"]["LICENSE"] = hashlib.sha256(lf).hexdigest()
            path = self.root / model["path"] / "LICENSE"
            path.write_bytes(crlf)
            licenses.append(path)
        linked = self.root / "original-license"
        linked.hardlink_to(licenses[0])

        self.assertNotEqual(self.verify().returncode, 0)
        self.assertEqual(licenses[0].read_bytes(), crlf)
        result = self.verify("--restore-text-lf")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("restored_lf="), 2)
        self.assertEqual(linked.read_bytes(), crlf)
        for path in licenses:
            self.assertEqual(path.read_bytes(), lf)
            backup, = path.parent.glob("LICENSE.*.bak")
            self.assertEqual(backup.read_bytes(), crlf)
        self.assertEqual(self.verify().returncode, 0)
        repeated = self.verify("--restore-text-lf")
        self.assertEqual(repeated.returncode, 0)
        self.assertNotIn("restored_lf=", repeated.stdout)
        self.assertEqual(len(list(self.root.rglob("*.bak"))), 2)

    def test_restoration_leaves_other_mismatches_and_binary_files_intact(self):
        small, large = self.config["models"]
        dataset = self.config["gsm8k"]
        files = [(small, "LICENSE"), (large, "model.safetensors"), (dataset, "train.jsonl")]
        for asset, name in files:
            asset["files"][name] = hashlib.sha256(b"correct\n").hexdigest()
            raw = b"other\r\n" if name == "LICENSE" else b"correct\r\n"
            (self.root / asset["path"] / name).write_bytes(raw)
        result = self.verify("--restore-text-lf")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stderr.count("SHA256 mismatch"), 3)
        for asset, name in files:
            self.assertTrue((self.root / asset["path"] / name).read_bytes().endswith(b"\r\n"))
        self.assertFalse(list(self.root.rglob("*.bak")))
        self.assertFalse((self.root / "artifacts").exists())

    def test_schema_and_split_counts_are_verified_after_hashes(self):
        asset = self.config["gsm8k"]
        asset["splits"]["test"] = 2
        self.assertIn("expected 2 rows, got 1", self.verify().stderr)
        data = b'{"question":"q2"}\n'
        (self.root / asset["path"] / "test.jsonl").write_bytes(data)
        asset["files"]["test.jsonl"] = hashlib.sha256(data).hexdigest()
        self.assertIn("expected nonempty question and answer", self.verify().stderr)

    def test_extra_chat_template_is_reported(self):
        folder = self.root / self.config["models"][0]["path"]
        (folder / "chat_template.jinja").write_bytes(b"alternate template")
        self.assertIn("unexpected model or tokenizer file", self.verify().stderr)
