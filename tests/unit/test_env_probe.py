"""Exercise the inventory CLI on CPU with deterministic command responses."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROBE = Path(__file__).resolve().parents[2] / "scripts" / "probe_env.sh"


class EnvironmentProbeTest(unittest.TestCase):
    def test_partial_inventory_and_report_preservation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            work = Path(temp_dir)
            project = work / "fixture project"
            probe = project / "scripts" / "probe_env.sh"
            probe.parent.mkdir(parents=True)
            probe.write_bytes(PROBE.read_bytes())
            commands = work / "bin"
            commands.mkdir()
            fixtures = {
                "uname": "echo Linux",
                "lscpu": "echo fixture-cpu",
                "free": "echo fixture-ram",
                "df": "echo fixture-disk",
                "nvidia-smi": (
                    'if [ "$1" = topo ] && [ "$TEST_TOPOLOGY_ERROR" = yes ]; then\n'
                    '  echo fixture-topology-error >&2\n  exit 19\nfi\n'
                    "echo fixture-gpu-inventory"
                ),
                "python": 'exec "$TEST_PYTHON" -S "$@"',
                "nvcc": "exit 127",
                "conda": "echo fixture-conda",
            }
            for name, body in fixtures.items():
                command = commands / name
                command.write_bytes(("#!/bin/sh\n" + body + "\n").encode())
                command.chmod(0o755)

            def run_probe(output, topology_error):
                env = {
                    **os.environ,
                    "TEST_TOPOLOGY_ERROR": topology_error,
                    "TEST_PYTHON": Path(sys.executable).as_posix(),
                    "HTTP_PROXY": "private-probe-test-marker",
                    "PYTHONPATH": "",
                    "CONDA_EXE": "",
                    "CUDA_VISIBLE_DEVICES": "",
                }
                options = [] if output is None else ["--output", output]
                # Add fixture executables after Bash has constructed its own PATH.
                return subprocess.run(
                    [env.get("PROBE_TEST_BASH", "bash"), "-c",
                     'export PATH="$PWD/bin:$PATH"; exec bash "$@"',
                     "probe-test", probe.as_posix(), *options],
                    cwd=work, env=env, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=45,
                )

            full = run_probe(None, "no")
            self.assertEqual(full.returncode, 0, full.stdout + full.stderr)
            first = project / "artifacts" / "env_probe.txt"
            original = first.read_bytes()
            self.assertIn(b"PyTorch is absent from this interpreter.", original)
            self.assertIn(b"check.torch=MISSING exit=127", original)
            self.assertIn(b"probe_status=COLLECTED", original)
            self.assertNotIn(b"private-probe-test-marker", original)

            partial = run_probe("partial report.txt", "yes")
            self.assertEqual(partial.returncode, 1, partial.stdout + partial.stderr)
            report = (work / "partial report.txt").read_text(encoding="utf-8")
            self.assertIn("fixture-topology-error", report)
            self.assertIn("check.topology=FAILED exit=19", report)
            self.assertIn("check.gpu_table=OK", report)
            self.assertIn("required_issues=1", report)
            self.assertTrue(report.rstrip().endswith("probe_status=PARTIAL"))

            repeat = run_probe(None, "yes")
            self.assertEqual(repeat.returncode, 2, repeat.stdout + repeat.stderr)
            self.assertEqual(first.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
