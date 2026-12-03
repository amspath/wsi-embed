"""The installed `wsi-embed` console script runs."""

import shutil
import subprocess

import wsi_embed


def test_console_script():
    exe = shutil.which("wsi-embed")
    assert exe
    out = subprocess.run([exe], capture_output=True, text=True, check=True).stdout
    assert out.strip() == f"wsi-embed {wsi_embed.__version__}"
