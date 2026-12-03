# Changelog

## Unreleased

- Repo scaffold, CI and check script.
- `scripts/env_check.py` environment probe.
- Synthetic slide test fixtures.
- Depend on `wsi-patching>=0.5.6` from PyPI instead of a git commit.
- `EncoderSpec` with validation and dict round-trip, `Encoder` protocol, `wrap()`, `check_encoder()` and CPU preprocessing.
- Encoder registry with `wsi_embed.encoders` entry points, `hf-hub:` models and the test-only `vit-tiny-random`.
- `EmbedConfig` with YAML round-trip, per-encoder `config_hash` and the default patching pipeline.
- CPU reference path in `tests/oracle.py`.
- Depend on `wsi-patching>=0.6.0`: producers run on their own CUDA streams and batches carry a `ready_event`.
- The default pipeline drops glass with `LowContrastBackgroundFilter` before `OtsuFilter()`. This changes the config hash.
- Depend on `wsi-patching>=0.6.1`: writers can wait on a consumer stream instead of the host.
- Engine parts: `Sink` stream writer, cross-slide `Batcher` and `Reassembler`, DLPack `as_nchw` and `model_input`, and a runtime with device pick, precision plans, warmup with a friendly out-of-memory error, and async device-to-host copies.
- `Embedder` with `embed()`, `embed_slide()` and `pipeline()`, and `SlideEmbedding`. Failed slides go to `Embedder.failed`.
- `patching=` takes a factory for any unsealed wsi-patching pipeline, and warns when its mpp or tile size differs from the spec.
