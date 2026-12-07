"""Check docs/traceability.md: every row names a collected test or says `untested:` with a reason."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
TABLE = ROOT / "docs" / "traceability.md"
TEST_ID = re.compile(r"`(\w[\w/]*\.py::\w+)`")


def collected(dirs: set[str]) -> set[str]:
    """Test function ids under each top-level test dir, without parameters. Each dir is its own pytest session."""
    ids = set()
    for d in sorted(dirs):
        cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=--strict-markers", f"tests/{d}"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if p.returncode:
            sys.exit(f"collecting tests/{d} failed:\n{p.stdout}{p.stderr}")
        ids |= {line.split("[")[0].removeprefix("tests/") for line in p.stdout.splitlines() if "::" in line}
    return ids


def proves(cell: str) -> bool:
    return bool(TEST_ID.search(cell)) or bool(re.fullmatch(r"\s*untested: \S.*", cell))


def main() -> None:
    rows = [r for r in TABLE.read_text().splitlines() if re.match(r"\| \d+ \|", r)]
    named = {i for r in rows for i in TEST_ID.findall(r.split("|")[4])}
    errors = [f"row {r.split('|')[1].strip()}: no test and no reason" for r in rows if not proves(r.split("|")[4])]
    have = collected({i.split("/")[0] for i in named})
    errors += [f"{i}: not collected" for i in sorted(named - have)]
    print("\n".join(errors) or f"ok: {len(rows)} rows, {len(named)} tests")
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
