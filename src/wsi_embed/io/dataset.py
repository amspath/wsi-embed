"""`FeatureDataset`: one item per slide of stored features, for training."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from wsi_embed.io._h5 import h5_attrs, h5_path, read_h5
from wsi_embed.io.manifest import read_manifest


class FeatureDataset(Dataset):
    """Finished slides of one encoder dir, sorted by id. Items are `(features, coords, wsi_id)`, plus `label`.

    `labels` maps `wsi_id` to a label and must cover every slide. `dim` keeps the first `dim` features, read
    from disk without loading the rest. It must be the spec's `embed_dim` or one of its `nested_dims`.
    """

    def __init__(self, encoder_dir: str | Path, labels: Mapping[str, Any] | None = None, dim: int | None = None):
        self.dir, self.labels, self.dim = Path(encoder_dir), labels, dim
        self.ids = sorted(w for w, r in read_manifest(self.dir).items() if r.status == "success")
        if labels is not None and (missing := [w for w in self.ids if w not in labels]):
            raise KeyError(f"no label for {len(missing)} slides: {missing[:5]}")
        if dim is not None and self.ids:
            spec = h5_attrs(h5_path(self.dir, self.ids[0]))["spec"]
            if dim not in (dims := [spec["embed_dim"], *spec["nested_dims"]]):
                raise ValueError(f"dim {dim} is not one of {dims} for encoder {spec['name']!r}")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple:
        w = self.ids[index]
        s = read_h5(h5_path(self.dir, w), self.dim)
        item = (torch.from_numpy(s.features), torch.from_numpy(s.coords), w)
        return item if self.labels is None else (*item, self.labels[w])
