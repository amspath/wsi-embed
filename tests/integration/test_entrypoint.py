"""The installed `wsi-embed` console script runs."""

import shutil
import subprocess


def test_console_script():
    exe = shutil.which("wsi-embed")
    assert exe
    out = subprocess.run([exe, "--help"], capture_output=True, text=True, check=True).stdout
    assert all(c in out for c in ("run", "status", "verify", "inspect", "list-encoders", "download"))
