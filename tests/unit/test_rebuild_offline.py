"""Exercise offline locking with two tiny wheels and a real isolated pip install."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.rebuild_offline import install_locked, latest_audit, publish_lock, read_selection


class OfflineRebuildTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.audit = self.root / "offline-check.good"
        self.audit.mkdir()
        (self.root / "offline-check.failed").mkdir()
        self.requirements = self.root / "requirements.in"
        self.requirements.write_text("demo-core==1.0+test\n", encoding="utf-8")
        self.entries = []
        self.hashes = {}
        for name, version, dependency in (("demo_core", "1.0+test", "Requires-Dist: demo-dep==2.0\n"),
                                          ("demo_dep", "2.0", "")):
            folder = self.root / f"wheels {name}"
            folder.mkdir()
            wheel = folder / f"{name}-{version}-py3-none-any.whl"
            info = f"{name}-{version}.dist-info"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr(f"{name}.py", "value = 42\n")
                archive.writestr(f"{info}/METADATA",
                                 f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{dependency}")
                archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
                archive.writestr(f"{info}/RECORD", "")
            self.entries.append({"download_info": {"url": wheel.as_uri()},
                                 "metadata": {"name": name, "version": version}})
            self.hashes[str(wheel)] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        self.save_audit()
        env = patch.dict(os.environ, PIP_CONFIG_FILE=os.devnull, PYTHONPATH="", PYTHONNOUSERSITE="1")
        env.start()
        self.addCleanup(env.stop)

    def save_audit(self):
        (self.audit / "resolution.json").write_text(json.dumps({"install": self.entries}), encoding="utf-8")
        (self.audit / "wheel-hashes.json").write_text(json.dumps(self.hashes), encoding="utf-8")

    def test_isolated_install_and_lock(self):
        self.assertEqual(latest_audit(self.root), self.audit)
        lock, directories = read_selection(self.audit, self.requirements)
        self.assertTrue(lock.startswith("demo-core==1.0+test --hash=sha256:"))
        self.assertIn("demo-dep==2.0 --hash=sha256:", lock)
        candidate = self.root / "candidate.txt"
        candidate.write_bytes(lock.encode())
        python = install_locked(self.root, candidate, directories)
        result = subprocess.check_output([python, "-I", "-B", "-c",
                                          "import demo_core, demo_dep; print(demo_core.value + demo_dep.value)"])
        self.assertEqual(result.strip(), b"84")
        self.assertIn("demo", (self.root / "pip-freeze.txt").read_text())
        destination = self.root / "requirements.lock.txt"
        publish_lock(candidate, destination)
        publish_lock(candidate, destination)
        other = self.root / "other.txt"
        other.write_bytes(b"different")
        with self.assertRaises(ValueError):
            publish_lock(other, destination)
        candidate.write_bytes(b"modified later")
        self.assertEqual(destination.read_bytes(), lock.encode())

    def test_missing_transitive_wheel_fails_pip_check(self):
        self.entries.pop()
        self.hashes.popitem()
        self.save_audit()
        lock, directories = read_selection(self.audit, self.requirements)
        candidate = self.root / "candidate.txt"
        candidate.write_bytes(lock.encode())
        with self.assertRaisesRegex(RuntimeError, "pip-check exited"):
            install_locked(self.root, candidate, directories)
        self.assertIn("demo-dep", (self.root / "pip-check.log").read_text().lower())

    def test_changed_wheel_fails_installation(self):
        lock, directories = read_selection(self.audit, self.requirements)
        candidate = self.root / "candidate.txt"
        candidate.write_bytes(lock.encode())
        with Path(next(iter(self.hashes))).open("ab") as stream:
            stream.write(b"changed after audit")
        with self.assertRaisesRegex(RuntimeError, "install exited"):
            install_locked(self.root, candidate, directories)
        self.assertIn("hashes", (self.root / "install.log").read_text().lower())

    def test_rejects_stale_incomplete_or_remote_selections(self):
        self.requirements.write_text("demo-core==3.0\n")
        with self.assertRaisesRegex(ValueError, "requirements.in"):
            read_selection(self.audit, self.requirements)
        self.hashes.clear()
        self.save_audit()
        with self.assertRaisesRegex(ValueError, "audit hash"):
            read_selection(self.audit, self.requirements)
        self.entries[0]["download_info"]["url"] = "https://example.invalid/wheel.whl"
        self.save_audit()
        with self.assertRaisesRegex(ValueError, "local wheels"):
            read_selection(self.audit, self.requirements)
