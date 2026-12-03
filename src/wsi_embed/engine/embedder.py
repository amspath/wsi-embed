"""`Embedder` and the default patching pipeline built from an encoder spec."""

from __future__ import annotations

import time
import warnings
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import version
from os import PathLike
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import numpy as np
import torch
import yaml
from torch import Tensor
from tqdm.auto import tqdm
from wsi_patching import LowContrastBackgroundFilter, OtsuFilter, PatchExtractor, PenArtifactFilter, WSIGrid
from wsi_patching.core.pipeline import Pipeline
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.core.types.util_types import MetaColStorage
from wsi_patching.utils.meta_typing import PipelineContext

from wsi_embed.config import Precision, config_hash, describe_pipeline, parse_shard
from wsi_embed.encoders.preprocess import as_nchw
from wsi_embed.encoders.registry import load_encoder
from wsi_embed.encoders.spec import Encoder, EncoderSpec
from wsi_embed.engine.batcher import Batch, Batcher, Reassembler, SlideResult
from wsi_embed.engine.runtime import AsyncD2H, forward, pick_device, precision_plan, prepare, warmup
from wsi_embed.engine.signals import EXIT_REQUEUE, GracefulExit
from wsi_embed.engine.sink import Sink, SlideEnd, SlideFailed
from wsi_embed.io._h5 import cleanup_stale_tmp
from wsi_embed.io.manifest import ManifestRow, append_row, manifest_path, plan_work, write_yaml
from wsi_embed.io.writer import WriterThread, save_slide

DEFAULT_BATCH_SIZE = 256
Slide = str | PathLike[str]
PatchingFactory = Callable[[list[str]], Pipeline]
"""Slide paths -> an unsealed wsi-patching pipeline. wsi-embed adds the sink."""
T = TypeVar("T")


@dataclass
class SlideEmbedding:
    wsi_id: str
    encoder: str
    features: Tensor
    """(N, D) float32 on the host, one row per patch."""
    coords: np.ndarray
    """(N, 2) int64 level-0 pixel coords of each patch's top-left corner, in wsi-patching order."""
    patch_size_level0: int
    """Patch side in level-0 pixels. 0 for a slide with no patches."""
    meta: dict[str, Any] = field(default_factory=dict)
    """Spec, patching and versions. With `keep_meta`, also `columns`: per-patch metadata from the pipeline."""


def default_pipeline(slides: Sequence[str], spec: EncoderSpec, use_gpu: bool = True) -> Pipeline:
    """Unsealed default patching for `spec`: read at spec mpp, grid of spec tiles, drop glass, background and pen."""
    return (
        WSIGrid(list(slides), resolution=spec.mpp, unit="mpp", fallback_mode="resample", use_gpu=use_gpu)
        .then(PatchExtractor(tile_size=spec.tile_size, stride=spec.tile_size))
        .then(LowContrastBackgroundFilter())
        .then(OtsuFilter())
        .then(PenArtifactFilter())
    )


def check_patching(pipe: Pipeline, spec: EncoderSpec) -> None:
    """Warn when `pipe` reads at another mpp or tile size than `spec` expects."""
    ctx = PipelineContext()
    for s in pipe.stages:
        s.export_context(ctx)
    mpp = ctx.get("resolution") if ctx.get("unit") == "mpp" else None
    for what, got, want in (("mpp", mpp, spec.mpp), ("tile size", ctx.get("tile_size"), spec.tile_size)):
        if got is not None and got != want:
            warnings.warn(f"patching {what} is {got}, but encoder {spec.name!r} expects {want}", stacklevel=4)


def slide_ids(slides: Sequence[str]) -> list[str]:
    """`wsi_id` of each slide: the file stem. Raises ValueError on duplicates."""
    ids = [Path(s).stem for s in slides]
    if dup := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"slide ids must be unique, and these file stems repeat: {dup}")
    return ids


def in_order(items: Iterable[T], ids: Sequence[str]) -> Iterator[T]:
    """Yield `items`, each with a `wsi_id`, in the order of `ids`. Early items wait in a buffer."""
    ready: dict[str, T] = {}
    i = 0
    for x in items:
        ready[getattr(x, "wsi_id")] = x
        while i < len(ids) and ids[i] in ready:
            yield ready.pop(ids[i])
            i += 1


def columns(parts: list[MetaColStorage]) -> dict[str, np.ndarray]:
    return {c: np.concatenate([np.asarray(p[c]) for p in parts]) for c in (parts[0].columns() if parts else [])}


def versions() -> dict[str, str]:
    return {p: version(p) for p in ("wsi-embed", "wsi-patching", "torch", "timm")}


class Embedder:
    """Patches slides and embeds every patch with one encoder.

    `batch_size` is an int or a dict by encoder name. `patching` is an optional `PatchingFactory`; the default reads
    at the spec mpp and tile size. After `embed()`, `failed` maps each failed slide id to its error.
    """

    def __init__(
        self,
        encoder: str | Encoder,
        *,
        device: str | torch.device | None = None,
        batch_size: int | Mapping[str, int] = DEFAULT_BATCH_SIZE,
        precision: Precision = "auto",
        patching: PatchingFactory | None = None,
        keep_meta: bool = False,
        progress: bool = True,
    ) -> None:
        self.encoder = load_encoder(encoder) if isinstance(encoder, str) else encoder
        self.spec = self.encoder.spec
        self.device = pick_device(device)
        self.batch_size = (
            batch_size if isinstance(batch_size, int) else batch_size.get(self.spec.name, DEFAULT_BATCH_SIZE)
        )
        self.precision, self.plan = precision, precision_plan(self.spec, precision)
        self.patching, self.keep_meta, self.progress = patching, keep_meta, progress
        self.failed: dict[str, str] = {}
        self._warm = False
        prepare(self.encoder, self.device, self.plan)

    def pipeline(self, slides: Sequence[Slide]) -> Pipeline:
        """The unsealed patching pipeline for `slides`. `dry_run()` on it shows what `embed()` reads."""
        slides = [str(s) for s in slides]
        if self.patching is None:
            return default_pipeline(slides, self.spec, use_gpu=self.device.type == "cuda")
        pipe = self.patching(slides)
        if pipe.writer is not None:
            raise ValueError("patching must return a pipeline without a writer. wsi-embed adds its own.")
        check_patching(pipe, self.spec)
        return pipe

    def embed(self, slides: Sequence[Slide], num_workers: int = 4, ordered: bool = False) -> Iterator[SlideEmbedding]:
        """One `SlideEmbedding` per slide, in completion order, or input order with `ordered`. Skips failed slides."""
        slides = [str(s) for s in slides]
        ids = slide_ids(slides)
        self.failed = {}
        items = self._run(slides, num_workers)
        for x in tqdm(in_order(items, ids) if ordered else items, total=len(ids), disable=not self.progress):
            if isinstance(x, SlideFailed):
                self.failed[str(x.wsi_id)] = x.error
            else:
                yield x

    def embed_slide(self, slide: Slide) -> SlideEmbedding:
        """Embed one slide. Raises RuntimeError if it fails."""
        (x,) = self._run([str(slide)], num_workers=1)
        if isinstance(x, SlideFailed):
            raise RuntimeError(f"slide {x.wsi_id!r} failed: {x.error}")
        return x

    def to_disk(
        self,
        slides: Sequence[Slide] | Mapping[str, Slide],
        out_dir: str | PathLike[str] = "features",
        num_workers: int = 4,
        *,
        shard: str | tuple[int, int] | None = None,
        retry_failed: bool = False,
        dtype: Literal["float16", "float32"] = "float16",
        compression: Literal["none", "lzf"] = "none",
    ) -> Path:
        """Embed the slides still missing into `out_dir/<encoder>/`, resumable. Returns the encoder dir.

        `slides` is a list of paths, each named by its file stem, or a mapping of `wsi_id` to path.
        `shard` is `(i, n)`, `"i/n"`, or None for RANK and WORLD_SIZE from the environment. This process takes
        `sorted(wsi_ids)[i::n]` and writes `manifest.<i>.jsonl`. Failed slides are skipped unless `retry_failed`.
        On SIGTERM or SIGINT it reads no new slides, writes those already embedded and raises
        `SystemExit(EXIT_REQUEUE)`. A manifest row's `seconds` is the wall time since the previous slide finished.
        """
        if isinstance(slides, Mapping):
            by_id = {w: str(p) for w, p in slides.items()}
            slide_ids(list(by_id.values()))
        else:
            by_id = dict(zip(slide_ids(slides := [str(s) for s in slides]), slides))
        slides, by_stem = list(by_id.values()), {Path(p).stem: w for w, p in by_id.items()}
        i, n = parse_shard(shard)
        mine = sorted(by_id)[i::n]
        out, spec = Path(out_dir), self.spec
        enc_dir = out / spec.name
        patching = describe_pipeline(self.pipeline(slides))
        h = config_hash(spec, patching, self.precision, dtype)
        todo = plan_work(mine, {spec.name: h}, out, retry_failed)
        cleanup_stale_tmp(enc_dir / "h5", mine)
        run = out / "run.yaml"
        done = yaml.safe_load(run.read_text())["encoders"] if run.exists() else []
        write_yaml(run, {"encoders": sorted({*done, spec.name}), "shards": n, "versions": versions()})
        write_yaml(
            enc_dir / "config.yaml",
            {
                "encoder": spec.name,
                "config_hash": h,
                "precision": self.precision,
                "dtype": dtype,
                "compression": compression,
                "batch_size": self.batch_size,
                "keep_meta": self.keep_meta,
                "spec": spec.to_dict(),
                "patching": patching,
            },
        )
        self.failed = {}
        if not todo:
            return enc_dir
        rows = manifest_path(enc_dir, i)
        with GracefulExit() as sig, WriterThread() as writer:
            t = start = time.perf_counter()
            items = self._run([by_id[w] for w in todo], num_workers, lambda: sig.requested)
            bar = tqdm(items, total=len(todo), desc=spec.name, unit="slide", disable=not self.progress)
            patches = 0
            for x in bar:
                w, secs, t = by_stem[str(x.wsi_id)], time.perf_counter() - t, time.perf_counter()
                if isinstance(x, SlideFailed):
                    self.failed[w] = x.error
                    writer.put(partial(append_row, rows, ManifestRow(w, by_id[w], 0, "failed", secs, x.error)))
                else:
                    patches += len(x.coords)
                    x = replace(x, wsi_id=w)
                    writer.put(partial(save_slide, enc_dir, i, x, by_id[w], secs, dtype, compression))
                bar.set_postfix_str(f"{patches / (t - start):.0f} patches/s, {len(self.failed)} failed", refresh=False)
        if sig.requested:
            raise SystemExit(EXIT_REQUEUE)
        return enc_dir

    def _run(
        self, slides: list[str], num_workers: int, stop: Callable[[], bool] = lambda: False
    ) -> Iterator[SlideEmbedding | SlideFailed]:
        """Embeddings and failures as slides finish. Once `stop()` is true, ends without the slides still in flight."""
        enc, spec, dev, plan = self.encoder, self.spec, self.device, self.plan
        if not self._warm:
            warmup(enc, self.batch_size, dev, plan)
            self._warm = True
        pipe = self.pipeline(slides)
        meta = {"spec": spec.to_dict(), "patching": describe_pipeline(pipe), "versions": versions()}
        batcher, reasm, d2h = Batcher(self.batch_size), Reassembler(spec.embed_dim), AsyncD2H(dev)
        size: dict[str, int] = {}
        cols: defaultdict[str, list[MetaColStorage]] = defaultdict(list)
        held: deque[tuple[torch.cuda.Event, Any]] = deque()
        pending: deque[tuple[Callable[[], Tensor], list]] = deque()

        def drain(keep: int) -> Iterator[SlideResult]:
            while len(pending) > keep:
                get, slots = pending.popleft()
                yield from reasm.put(get().float(), slots)

        def model(batches: Iterable[Batch]) -> Iterator[SlideResult]:
            for b in batches:
                pending.append((d2h.copy(forward(enc, b.images, plan)), b.slots))
                yield from drain(d2h.depth - 1)

        def done(results: Iterable[SlideResult]) -> Iterator[SlideEmbedding]:
            for r in results:
                if not len(r.coords):
                    warnings.warn(f"slide {r.wsi_id!r} has no patches after patching and filtering", stacklevel=3)
                m = meta | ({"columns": columns(cols.pop(r.wsi_id, []))} if self.keep_meta else {})
                yield SlideEmbedding(r.wsi_id, spec.name, r.features, r.coords, size.pop(r.wsi_id, 0), m)

        stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
        items = cast(
            Generator, pipe.to(Sink(stream)).stream(num_workers=num_workers, gracefully_handle_producer_errors=True)
        )
        for item in items:
            if stop():
                items.close()
                return
            if isinstance(item, SlideFailed):
                wsi_id = str(item.wsi_id)
                batcher.fail(wsi_id)
                reasm.fail(wsi_id)
                size.pop(wsi_id, None)
                cols.pop(wsi_id, None)
                yield item
            elif isinstance(item, SlideEnd):
                yield from done(reasm.end(batcher.end(item.wsi_id)))
            else:
                size.setdefault(item.wsi_id, round(item.patches.shape[1] * item.level0_scale))
                if self.keep_meta:
                    cols[item.wsi_id].append(item.metadata)
                coords = np.rint(np.asarray(item.coords) * item.level0_scale).astype(np.int64)
                yield from done(model(batcher.add(item.wsi_id, self._images(item, held), coords)))
                while held and held[0][0].query():
                    held.popleft()
        yield from done(model(batcher.flush()))
        yield from done(drain(0))

    def _images(self, batch: CollatedPatchBatch, held: deque) -> Tensor:
        """uint8 (B, 3, H, W) on the device. Copies cupy patches, and holds them until the copy ran on the GPU."""
        x = as_nchw(batch.patches)
        if not x.is_cuda:
            return x.to(self.device)
        x = x.clone()
        held.append((torch.cuda.Event(), batch.patches))
        held[-1][0].record()
        return x
