"""`profile=True` prints wsi-patching stage rows plus `patching`, `preprocess`, `model:<encoder>` and `write` rows."""

import re

import pytest

from wsi_embed import Embedder


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_profile_table_has_all_row_kinds(cohort, tmp_path, capsys, device):
    emb = Embedder("vit-tiny-random", device=device, batch_size=13, progress=False, profile=True)
    emb.to_disk(cohort[:2], tmp_path, num_workers=2)
    table = capsys.readouterr().out
    for row in ("RegionReadAndBatch", "preprocess", "model:vit-tiny-random", "write", "patching"):
        m = re.search(rf"^{re.escape(row)}\s+(\d+)\s+([\d.]+)", table, re.M)
        assert m and int(m[1]) > 0 and float(m[2]) > 0, f"{row} missing or zero in:\n{table}"
        assert emb.timings[row][0] > 0
