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
