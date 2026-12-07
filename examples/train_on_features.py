"""Embed a cohort to disk, then train a toy attention-MIL head on it with `FeatureDataset`."""

from pathlib import Path

import torch
from _common import AttentionMIL, check_failed, parser, setup
from torch.utils.data import DataLoader

from wsi_embed import Embedder, FeatureDataset

args = parser(__doc__).parse_args()
slides, work = setup(args, n=6)
emb = Embedder(args.encoder, device=args.device, batch_size=64, progress=False)
out = emb.to_disk(slides, work / "features")
check_failed(emb.failed)

ds = FeatureDataset(out / args.encoder, labels={Path(s).stem: i % 2 for i, s in enumerate(slides)})
loader = DataLoader(ds, batch_size=None, shuffle=True)
model = AttentionMIL(ds[0][0].shape[1])
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5):
    total = 0.0
    for features, _coords, _wsi_id, label in loader:
        loss = torch.nn.functional.cross_entropy(model(features.float()), torch.tensor(label))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    print(f"epoch {epoch}: loss {total / len(ds):.4f}")
