"""Embed a cohort to disk, then run again to show that resume skips finished slides."""

import time

from _common import check_failed, parser, setup

from wsi_embed import Embedder, FeatureDataset
from wsi_embed.io.manifest import read_manifest

args = parser(__doc__).parse_args()
slides, work = setup(args)
emb = Embedder(args.encoder, device=args.device, batch_size=64, progress=False)
out = work / "features"

for attempt in ("first run", "rerun"):
    t = time.perf_counter()
    emb.to_disk(slides, out, num_workers=2)
    print(f"{attempt}: {time.perf_counter() - t:.1f} s")
    check_failed(emb.failed)

rows = read_manifest(out / args.encoder)
for wsi_id, row in sorted(rows.items()):
    print(f"{wsi_id}: {row.n_patches} patches")
print(f"{len(FeatureDataset(out / args.encoder))} slides in {out / args.encoder}")
