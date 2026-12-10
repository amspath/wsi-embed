"""Print the environment wsi-embed runs in. Exits 0 unless an item named in --require is missing."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

REPOS = (
    "MahmoodLab/UNI2-h",
    "paige-ai/Virchow2",
    "bioptimus/H-optimus-1",
    "MahmoodLab/conchv1_5",
    "MahmoodLab/TITAN",
    "SchuefflerLab/Pathryoshka-B",
    "timm/resnet50.tv_in1k",
)
PACKAGES = ("torch", "timm", "cupy-cuda12x", "wsi-patching", "wsi-embed")
REQUIRABLE = ("gpu", "hf")


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "missing"


GPU_PROBE = """
import torch
for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
    p = torch.cuda.get_device_properties(i)
    print(f"{p.name} ({p.total_memory / 2**30:.1f} GiB)")
"""


def gpus() -> list[str]:
    """GPU names with memory. Runs in a subprocess so a crashing CUDA runtime raises instead of killing us."""
    r = subprocess.run([sys.executable, "-c", GPU_PROBE], capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise RuntimeError(f"gpu probe exited {r.returncode}")
    return r.stdout.splitlines()


def safe_gpus() -> tuple[list[str], str]:
    try:
        devices = gpus()
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        return [], f"error ({e})"
    return devices, "yes" if devices else "no"


def hf_token() -> bool:
    from huggingface_hub import get_token

    return get_token() is not None


def repo_status(repo: str) -> str:
    from huggingface_hub import auth_check, scan_cache_dir
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        auth_check(repo)
        status = "ok"
    except (GatedRepoError, RepositoryNotFoundError):
        status = f"no access, request it at https://huggingface.co/{repo}"
    except Exception:
        status = "unknown"
    try:
        cached = any(r.repo_id == repo for r in scan_cache_dir().repos)
    except Exception:
        cached = False
    if not cached:
        return status
    return "cached" if status == "unknown" else f"{status}, cached"


def found() -> dict[str, bool]:
    return {"gpu": bool(safe_gpus()[0]), "hf": hf_token()}


def report() -> list[str]:
    devices, cuda = safe_gpus()
    lines = [f"python: {platform.python_version()}"]
    lines += [f"{p}: {package_version(p)}" for p in PACKAGES]
    lines += [f"cuda: {cuda}"]
    lines += [f"gpu {i}: {g}" for i, g in enumerate(devices)]
    lines += [f"HF_TOKEN present: {'yes' if hf_token() else 'no'}"]
    lines += [f"hub {r}: {repo_status(r)}" for r in REPOS]
    return lines


def missing(required: list[str], have: dict[str, bool]) -> list[str]:
    return [r for r in required if not have[r]]


def parse_require(value: str) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    if bad := sorted(set(items) - set(REQUIRABLE)):
        raise argparse.ArgumentTypeError(f"unknown items {bad}, choose from {list(REQUIRABLE)}")
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", type=parse_require, default=[], help=f"comma list of {','.join(REQUIRABLE)}")
    args = parser.parse_args(argv)
    print("\n".join(report()))
    if not args.require:
        return 0
    if lack := missing(args.require, found()):
        print(f"missing required: {', '.join(lack)}")
        return 1
    print(f"required ok: {', '.join(args.require)}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    raise SystemExit(main())
