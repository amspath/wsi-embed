"""Tissue segmentation on the tile plan, so background tiles are never read."""

import warnings
from collections.abc import Iterable
from copy import copy
from dataclasses import replace

import numpy as np
from PIL import Image
from wsi_patching.backends.fastslide import read_thumbnail
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import TilePlan
from wsi_patching.filtering.tissue_segmentation_filter import (
    DEFAULT_MODEL,
    TissueSegmentationFilter,
    box_fractions,
    summed_area_table,
)


def colour_mask(thumbnail: np.ndarray, size: tuple[int, int], min_saturation: float = 0.05) -> np.ndarray:
    """(H, W) bool at `size`: pixels with HSV saturation above `min_saturation`, so anything stained, not glass."""
    x = np.asarray(Image.fromarray(thumbnail[..., :3]).resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    hi = x.max(-1)
    return (hi - x.min(-1)) > min_saturation * np.maximum(hi, 1)


def dark_mask(thumbnail: np.ndarray, size: tuple[int, int], margin: int = 4) -> np.ndarray:
    """(H, W) bool at `size`: pixels `margin` grey levels darker than the glass (the commonest bright level)."""
    g = np.asarray(Image.fromarray(thumbnail[..., :3]).resize(size, Image.Resampling.BILINEAR).convert("L"))
    return g < 128 + np.argmax(np.bincount(g.ravel(), minlength=256)[128:255]) - margin


class PlanTissueFilter(Stage):
    """`TissueSegmentationFilter` on the tile plan: same mask and threshold, but it drops tiles before they are read.

    The segmenter misses most tissue on some slides, such as IHC or images with no glass in view. When its mask covers
    less than `min_coverage` of the stained area, the stage warns and also keeps the stained area and everything darker
    than the glass, which catches pale IHC tissue with little colour.
    """

    def __init__(
        self,
        *,
        min_tissue_fraction: float = 0.5,
        thumbnail_min_side: int = 1024,
        model_file_path: str = DEFAULT_MODEL,
        min_coverage: float = 0.5,
    ) -> None:
        self.min_tissue_fraction = min_tissue_fraction
        self.thumbnail_min_side = thumbnail_min_side
        self.model_file_path = model_file_path
        self.min_coverage = min_coverage
        self._mask_sat: np.ndarray | None = None

    def for_slide(self, slide_path: str) -> "PlanTissueFilter":
        return copy(self)

    def segment(self, thumbnail: np.ndarray) -> np.ndarray:
        seg = TissueSegmentationFilter(thumbnail_min_side=self.thumbnail_min_side, model_file_path=self.model_file_path)
        seg.attach_context(self.ctx)
        return seg.segment(thumbnail)

    def mask(self, path: str) -> np.ndarray:
        thumbnail = read_thumbnail(path, self.thumbnail_min_side)
        seg = self.segment(thumbnail)
        stained = colour_mask(thumbnail, seg.shape[::-1])
        if seg.sum() >= self.min_coverage * stained.sum():
            return seg
        warnings.warn(
            f"tissue segmenter covers {seg.mean():.1%} of {path}, but {stained.mean():.1%} is stained; "
            "adding stained and dark areas",
            stacklevel=2,
        )
        return seg | stained | dark_mask(thumbnail, seg.shape[::-1])

    def __call__(self, it: Iterable[TilePlan]) -> Iterable[TilePlan]:
        tile = int(self.ctx["tile_size"])
        for plan in it:
            if self._mask_sat is None:
                self._mask_sat = summed_area_table(self.mask(plan.wsi_path))
            tiles = np.asarray(plan.tiles)
            keep = box_fractions(self._mask_sat, tiles, tile, plan.dims) >= self.min_tissue_fraction
            if keep.any():
                yield replace(plan, tiles=[tuple(t) for t in tiles[keep].tolist()])
