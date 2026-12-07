"""Every script in `examples/` runs to exit 0 on CPU with its defaults: `vit-tiny-random` on synthetic slides."""

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).parents[2] / "examples").glob("[!_]*.py"))


def test_examples_found():
    assert len(EXAMPLES) == 5


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(script, tmp_path):
    cmd = [sys.executable, script.name, "--device", "cpu", "--workdir", str(tmp_path)]
    run = subprocess.run(cmd, cwd=script.parent, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
