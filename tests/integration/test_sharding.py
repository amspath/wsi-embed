"""Two shard processes at once split the slides, each with its own manifest, and match a single-shard run."""

import json
from pathlib import Path

import numpy as np
from to_disk_driver import BATCH, spawn

from wsi_embed import Embedder
from wsi_embed.io._h5 import h5_path, read_h5
from wsi_embed.io.manifest import manifest_path, read_manifest

ENC = "vit-tiny-random"


def ids(manifest: Path) -> list[str]:
    return [json.loads(line)["wsi_id"] for line in manifest.read_text().splitlines()]


def test_two_shards_split_and_match_single_run(cohort, tmp_path):
    sharded, single = tmp_path / "sharded", tmp_path / "single"
    procs = [spawn(sharded, cohort, "0/2"), spawn(sharded, cohort, RANK="1", WORLD_SIZE="2")]
    assert [p.wait() for p in procs] == [0, 0]
    Embedder(ENC, device="cpu", batch_size=BATCH, progress=False).to_disk(cohort, single, num_workers=2)

    every = sorted(Path(s).stem for s in cohort)
    a, b = (sorted(ids(manifest_path(sharded / ENC, i))) for i in (0, 1))
    assert a == every[0::2] and b == every[1::2]
    assert set(read_manifest(sharded / ENC)) == set(every)
    for w in every:
        x, y = read_h5(h5_path(sharded / ENC, w)), read_h5(h5_path(single / ENC, w))
        np.testing.assert_array_equal(x.coords, y.coords)
        np.testing.assert_array_equal(x.features, y.features)
