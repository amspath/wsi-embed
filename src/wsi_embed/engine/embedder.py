"""`Embedder` and the default patching pipeline built from an encoder spec."""

from __future__ import annotations

import json
import sys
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
from huggingface_hub import is_offline_mode
from torch import Tensor
from tqdm.auto import tqdm
from wsi_patching import PlanTissueFilter, SlidePreview, WSIGrid
from wsi_patching.core.chunking_and_batching import ReadWindowChunker, RegionReadAndBatch, TilePlanner
from wsi_patching.core.pipeline import Pipeline
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.core.types.util_types import MetaColStorage
from wsi_patching.utils.logging_config import LogLevel
from wsi_patching.utils.meta_typing import PipelineContext

from wsi_embed.config import Precision, config_hash, describe_pipeline, parse_shard
from wsi_embed.encoders.preprocess import as_nchw
from wsi_embed.encoders.registry import load_encoder, missing_weights
from wsi_embed.encoders.spec import Encoder, EncoderSpec
from wsi_embed.engine.batcher import Batch, Batcher, Reassembler, SlideResult, Slot
from wsi_embed.engine.runtime import (
    AsyncD2H,
    Model,
    Plan,
    Timings,
    compiled,
    forward,
    pick_device,
    precision_plan,
    prepare,
    table,
    warmup,
)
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
    """Unsealed default patching for `spec`: grid of spec tiles at spec mpp, keep the segmented tissue.

    The tissue mask comes from a thumbnail, so background tiles are dropped from the plan and never read.
    """
    t = spec.tile_size
    return (
        WSIGrid(list(slides), resolution=spec.mpp, unit="mpp", fallback_mode="resample", use_gpu=use_gpu)
        .then(TilePlanner(tile_size=t, stride=t))
        .then(PlanTissueFilter(fallback=True))
        .then(ReadWindowChunker(max_window_size=5000 // t * t))
        .then(RegionReadAndBatch())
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


def in_order(items: Iterable[T], keys: Sequence[tuple[str, str]]) -> Iterator[T]:
    """Yield `items`, each with a `wsi_id` and `encoder`, in the order of `keys`. Early items wait in a buffer."""
    ready: dict[tuple[str, str], T] = {}
    i = 0
    for x in items:
        ready[getattr(x, "wsi_id"), getattr(x, "encoder")] = x
        while i < len(keys) and keys[i] in ready:
            yield ready.pop(keys[i])
            i += 1


def group_by_patching(specs: Iterable[EncoderSpec]) -> list[list[str]]:
    """Encoder names grouped by their default patching (mpp, tile size, pipeline), in first-seen order."""
    groups: dict[str, list[str]] = {}
    for s in specs:
        groups.setdefault(json.dumps(describe_pipeline(default_pipeline([], s, use_gpu=False))), []).append(s.name)
    return list(groups.values())


def columns(parts: list[MetaColStorage]) -> dict[str, np.ndarray]:
    return {c: np.concatenate([np.asarray(p[c]) for p in parts]) for c in (parts[0].columns() if parts else [])}


def versions() -> dict[str, str]:
    return {p: version(p) for p in ("wsi-embed", "wsi-patching", "torch", "timm")}


@dataclass(frozen=True)
class Failure:
    """Slide `wsi_id` failed, so `encoder` has no features for it."""

    wsi_id: str
    encoder: str
    error: str


class Lane:
    """One encoder in a read pass: its batches, model calls, async copies and per-slide reassembly."""

    def __init__(
        self, enc: Encoder, model: Model, batch_size: int, plan: Plan, device: torch.device, timings: Timings
    ) -> None:
        self.enc, self.model, self.plan, self.timings = enc, model, plan, timings
        self.batcher, self.reasm, self.d2h = Batcher(batch_size), Reassembler(enc.spec.embed_dim), AsyncD2H(device)
        self.pending: deque[tuple[Callable[[], Tensor], list[Slot]]] = deque()

    def add(self, wsi_id: str, images: Tensor, coords: np.ndarray) -> Iterator[SlideResult]:
        return self._model(self.batcher.add(wsi_id, images, coords))

    def end(self, wsi_id: str) -> Iterator[SlideResult]:
        return self.reasm.end(self.batcher.end(wsi_id))

    def fail(self, wsi_id: str) -> None:
        self.batcher.fail(wsi_id)
        self.reasm.fail(wsi_id)

    def flush(self) -> Iterator[SlideResult]:
        yield from self._model(self.batcher.flush())
        yield from self._drain(0)

    def _model(self, batches: Iterable[Batch]) -> Iterator[SlideResult]:
        for b in batches:
            y = forward(self.enc, b.images, self.plan, self.timings, self.model)
            self.pending.append((self.d2h.copy(y), b.slots))
            yield from self._drain(self.d2h.depth - 1)

    def _drain(self, keep: int) -> Iterator[SlideResult]:
        while len(self.pending) > keep:
            get, slots = self.pending.popleft()
            yield from self.reasm.put(get().float(), slots)


class Embedder:
    """Patches slides and embeds every patch with one or more encoders.

    Encoders with the same patching (mpp, tile size, pipeline) form a group in `groups`. Each group is one read pass,
    and groups run in sequence. Only the running group's encoders sit on the device, all warmed up before the first
    read. `batch_size` is an int or a dict by encoder name. `patching` is an optional `PatchingFactory` for every
    encoder, so they all form one group; the default reads at each spec's mpp and tile size.

    `compile` runs each encoder under `torch.compile` at its fixed batch shape, compiled during warmup.
    `cuda_graphs` also replays each forward pass as a CUDA graph, and implies `compile`.

    After a run, `failed` maps each failed slide id to its error, and `timings` maps each row to `(seconds, calls)`:
    `patching` (waiting for patch batches), `preprocess`, `model:<encoder>`, `write`, and with `profile` any stage
    rows the wsi-patching profiler reports. With `profile`, the table is printed at the end of each run.
    `verbosity_level` is the wsi-patching log level.

    `preview` is a path template such as `"previews/{group}/{slide_id}.png"`. When set, each read pass writes a PNG
    per slide of the tiles kept and dropped. `{group}` is the group's encoder names joined by `+`, and it must be in
    the path when there are several groups. Previews do not change the config hash.
    """

    def __init__(
        self,
        encoders: str | Encoder | Sequence[str | Encoder],
        *,
        device: str | torch.device | None = None,
        batch_size: int | Mapping[str, int] = DEFAULT_BATCH_SIZE,
        precision: Precision = "auto",
        patching: PatchingFactory | None = None,
        keep_meta: bool = False,
        preview: str | None = None,
        progress: bool = True,
        profile: bool = False,
        compile: bool = False,
        cuda_graphs: bool = False,
        verbosity_level: LogLevel = "WARNING",
    ) -> None:
        items = list(encoders) if isinstance(encoders, (list, tuple)) else [encoders]
        if is_offline_mode() and (missing := missing_weights([e for e in items if isinstance(e, str)])):
            raise ValueError(
                f"HF_HUB_OFFLINE is set and these weights are not cached: {', '.join(missing)}. "
                f"Run this with network access first: wsi-embed download {' '.join(missing)}"
            )
        loaded = [load_encoder(e) if isinstance(e, str) else e for e in items]
        self.encoders: dict[str, Encoder] = {e.spec.name: e for e in loaded}
        if len(self.encoders) < len(loaded):
            raise ValueError(f"encoder names must be unique, got {[e.spec.name for e in loaded]}")
        self.device = pick_device(device)
        self.batch_size = {
            n: batch_size if isinstance(batch_size, int) else batch_size.get(n, DEFAULT_BATCH_SIZE)
            for n in self.encoders
        }
        self.precision = precision
        self.plans = {n: precision_plan(e.spec, precision) for n, e in self.encoders.items()}
        self.compile = compile or cuda_graphs
        self.models = {n: compiled(e, cuda_graphs) if self.compile else e for n, e in self.encoders.items()}
        self._warmup_calls = 3 if cuda_graphs else 1
        self.groups = [list(self.encoders)] if patching else group_by_patching(e.spec for e in loaded)
        if preview and len(self.groups) > 1 and "{group}" not in preview:
            raise ValueError(f"preview needs {{group}} in the path with {len(self.groups)} groups, got {preview!r}")
        self.patching, self.keep_meta, self.progress, self.profile = patching, keep_meta, progress, profile
        self.preview = preview
        self.verbosity_level = verbosity_level
        self.failed: dict[str, str] = {}
        self.timings: dict[str, tuple[float, int]] = {}
        self._timings = Timings(self.device)
        self._on: int | None = None

    @property
    def encoder(self) -> Encoder:
        """The only encoder. Raises ValueError if there are several."""
        if len(self.encoders) > 1:
            raise ValueError(f"this Embedder has {len(self.encoders)} encoders: {list(self.encoders)}. Use .encoders")
        return next(iter(self.encoders.values()))

    @property
    def spec(self) -> EncoderSpec:
        return self.encoder.spec

    def pipeline(self, slides: Sequence[Slide], encoder: str | None = None) -> Pipeline:
        """The unsealed patching pipeline of `encoder`, or of the only encoder. `dry_run()` on it shows what is read."""
        return self._pipeline([str(s) for s in slides], [encoder or self.spec.name])

    def embed(self, slides: Sequence[Slide], num_workers: int = 4, ordered: bool = False) -> Iterator[SlideEmbedding]:
        """One `SlideEmbedding` per slide and encoder, group after group. Skips failed slides.

        Within a group, items come in completion order, or with `ordered` by input slide, then by encoder.
        """
        slides = [str(s) for s in slides]
        ids = slide_ids(slides)
        self._start()
        with tqdm(total=len(ids) * len(self.encoders), disable=not self.progress) as bar:
            for g, names in enumerate(self.groups):
                items = self._run(g, dict.fromkeys(slides, names), num_workers)
                for x in in_order(items, [(w, n) for w in ids for n in names]) if ordered else items:
                    bar.update()
                    if isinstance(x, Failure):
                        self.failed[x.wsi_id] = x.error
                    else:
                        yield x
        self._report()

    def embed_slide(self, slide: Slide) -> SlideEmbedding:
        """Embed one slide with the only encoder. Raises RuntimeError if it fails."""
        self._start()
        (x,) = self._run(0, {str(slide): [self.spec.name]}, num_workers=1)
        self._report()
        if isinstance(x, Failure):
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
        """Embed the `(slide, encoder)` pairs still missing into `out_dir/<encoder>/`, resumable. Returns `out_dir`.

        `slides` is a list of paths, each named by its file stem, or a mapping of `wsi_id` to path. Each group reads
        a slide once and runs only the encoders still missing it. `shard` is `(i, n)`, `"i/n"`, or None to read
        it from the environment: RANK and WORLD_SIZE, or the SLURM array and `srun` task. This process takes
        `sorted(wsi_ids)[i::n]` and writes `manifest.<i>.jsonl`. Failed slides are skipped unless `retry_failed`.
        On SIGTERM or SIGINT it reads no new slides, writes those already embedded and raises
        `SystemExit(EXIT_REQUEUE)`. Failures after the signal are not recorded, so they rerun. A manifest row's
        `seconds` is the wall time since the previous slide of that encoder finished.
        """
        if isinstance(slides, Mapping):
            by_id = {w: str(p) for w, p in slides.items()}
            slide_ids(list(by_id.values()))
        else:
            by_id = dict(zip(slide_ids(slides := [str(s) for s in slides]), slides))
        slides, by_stem = list(by_id.values()), {Path(p).stem: w for w, p in by_id.items()}
        i, n = parse_shard(shard)
        mine = sorted(by_id)[i::n]
        if n > 1 and self.progress:
            print(f"wsi-embed: shard {i}/{n}, {len(mine)} of {len(by_id)} slides", file=sys.stderr)
        out = Path(out_dir)
        patching: dict[str, list[dict[str, Any]]] = {}
        for names in self.groups:
            patching |= dict.fromkeys(names, describe_pipeline(self._pipeline(slides, names)))
        hashes = {k: config_hash(e.spec, patching[k], self.precision, dtype) for k, e in self.encoders.items()}
        todo = plan_work(mine, hashes, out, retry_failed)
        run = out / "run.yaml"
        old = yaml.safe_load(run.read_text()) if run.exists() else {}
        groups = [g for g in old.get("groups", []) if not {*g} & {*self.encoders}] + self.groups
        encoders = sorted({*old.get("encoders", []), *self.encoders})
        write_yaml(run, {"encoders": encoders, "groups": groups, "shards": n, "versions": versions()})
        for k, enc in self.encoders.items():
            cleanup_stale_tmp(out / k / "h5", mine)
            write_yaml(
                out / k / "config.yaml",
                {
                    "encoder": k,
                    "config_hash": hashes[k],
                    "precision": self.precision,
                    "dtype": dtype,
                    "compression": compression,
                    "batch_size": self.batch_size[k],
                    "keep_meta": self.keep_meta,
                    "spec": enc.spec.to_dict(),
                    "patching": patching[k],
                },
            )
        self._start()
        with GracefulExit() as sig, WriterThread() as writer:
            for g, names in enumerate(self.groups):
                jobs = {by_id[w]: ns for w in todo if (ns := [k for k in todo[w] if k in names])}
                if not jobs or sig.requested:
                    continue
                items = self._run(g, jobs, num_workers, lambda: sig.requested)
                total, desc = sum(map(len, jobs.values())), " + ".join(names)
                bar = tqdm(items, total=total, desc=desc, unit="slide", disable=not self.progress)
                start = time.perf_counter()
                last, patches = dict.fromkeys(names, start), 0
                for x in bar:
                    if sig.requested and isinstance(x, Failure):
                        continue
                    w, now = by_stem[x.wsi_id], time.perf_counter()
                    secs, last[x.encoder], rows = now - last[x.encoder], now, manifest_path(out / x.encoder, i)
                    if isinstance(x, Failure):
                        self.failed[w] = x.error
                        job = partial(append_row, rows, ManifestRow(w, by_id[w], 0, "failed", secs, x.error))
                    else:
                        patches += len(x.coords)
                        x = replace(x, wsi_id=w)
                        job = partial(save_slide, out / x.encoder, i, x, by_id[w], secs, dtype, compression)
                    writer.put(partial(self._timings.run, "write", job))
                    bar.set_postfix_str(f"{patches / (now - start):.0f} patches/s, {len(self.failed)} failed", False)
        self._report()
        if sig.requested:
            raise SystemExit(EXIT_REQUEUE)
        return out

    def _start(self) -> None:
        self.failed, self._timings = {}, Timings(self.device)

    def _report(self) -> None:
        self.timings = self._timings.rows()
        if self.profile:
            print(table(self.timings))

    def _pipeline(self, slides: list[str], names: Sequence[str]) -> Pipeline:
        specs = [self.encoders[k].spec for k in names]
        if self.patching is None:
            pipe = default_pipeline(slides, specs[0], use_gpu=self.device.type == "cuda")
        else:
            pipe = self.patching(slides)
            if pipe.writer is not None:
                raise ValueError("patching must return a pipeline without a writer. wsi-embed adds its own.")
            for s in specs:
                check_patching(pipe, s)
        return pipe.then(SlidePreview(self.preview.replace("{group}", "+".join(names)))) if self.preview else pipe

    def _place(self, g: int) -> None:
        """Group `g` on the device and warm, every other encoder on the CPU."""
        if self._on == g:
            return
        cpu = torch.device("cpu")
        for j, names in enumerate(self.groups):
            for k in names:
                prepare(self.encoders[k], self.device if j == g else cpu, self.plans[k])
        for k in self.groups[g]:
            warmup(self.encoders[k], self.batch_size[k], self.device, self.plans[k], self.models[k], self._warmup_calls)
        self._on = g

    def _run(
        self, g: int, jobs: Mapping[str, Sequence[str]], num_workers: int, stop: Callable[[], bool] = lambda: False
    ) -> Iterator[SlideEmbedding | Failure]:
        """Embeddings and failures of group `g` as slides finish. `jobs` maps a slide path to the encoders it needs.

        Each slide is read once. Once `stop()` is true, ends without the slides still in flight.
        """
        self._place(g)
        want = {Path(p).stem: list(ks) for p, ks in jobs.items()}
        pipe = self._pipeline(list(jobs), self.groups[g])
        info = {"patching": describe_pipeline(pipe), "versions": versions()}
        meta = {k: {"spec": self.encoders[k].spec.to_dict()} | info for k in self.groups[g]}
        lanes = {
            k: Lane(self.encoders[k], self.models[k], self.batch_size[k], self.plans[k], self.device, self._timings)
            for k in self.groups[g]
        }
        size: dict[str, int] = {}
        cols: defaultdict[str, list[MetaColStorage]] = defaultdict(list)
        left = {w: len(ks) for w, ks in want.items()}
        held: deque[tuple[torch.cuda.Event, Any]] = deque()

        def done(k: str, results: Iterable[SlideResult]) -> Iterator[SlideEmbedding]:
            for r in results:
                w = r.wsi_id
                if not len(r.coords):
                    warnings.warn(f"slide {w!r} has no patches after patching and filtering", stacklevel=3)
                m = meta[k] | ({"columns": columns(cols[w])} if self.keep_meta else {})
                yield SlideEmbedding(w, k, r.features, r.coords, size.get(w, 0), m)
                left[w] -= 1
                if not left[w]:
                    size.pop(w, None)
                    cols.pop(w, None)

        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        sealed = pipe.to(Sink(stream))
        items = cast(
            Generator,
            sealed.stream(
                num_workers=num_workers,
                profile=self.profile,
                verbosity_level=self.verbosity_level,
                gracefully_handle_producer_errors=True,
            ),
        )
        while True:
            with self._timings.host("patching"):
                item = next(items, None)
            if item is None:
                break
            if stop():
                items.close()
                return
            if isinstance(item, SlideFailed):
                w = str(item.wsi_id)
                for k in want[w]:
                    lanes[k].fail(w)
                size.pop(w, None)
                cols.pop(w, None)
                yield from (Failure(w, k, item.error) for k in want[w])
            elif isinstance(item, SlideEnd):
                for k in want[item.wsi_id]:
                    yield from done(k, lanes[k].end(item.wsi_id))
            else:
                w = item.wsi_id
                size.setdefault(w, round(item.patches.shape[1] * item.level0_scale))
                if self.keep_meta:
                    cols[w].append(item.metadata)
                coords = np.rint(np.asarray(item.coords) * item.level0_scale).astype(np.int64)
                images = self._images(item, held)
                for k in want[w]:
                    yield from done(k, lanes[k].add(w, images, coords))
                while held and held[0][0].query():
                    held.popleft()
        for k, lane in lanes.items():
            yield from done(k, lane.flush())
        for stage, s in sealed.get_profile()["by_stage"].items():
            self._timings.add(stage, s["wall_time_sec"], s["yields"])

    def _images(self, batch: CollatedPatchBatch, held: deque) -> Tensor:
        """uint8 (B, 3, H, W) on the device. Copies cupy patches, and holds them until the copy ran on the GPU."""
        x = as_nchw(batch.patches)
        if not x.is_cuda:
            return x.to(self.device)
        x = x.clone()
        held.append((torch.cuda.Event(), batch.patches))
        held[-1][0].record()
        return x
