# Plan traceability

One row per concrete claim in [plan.md](https://github.com/amspath/wsi-embed/blob/v0.1.0/plan.md), with the tests that prove it. Test ids are relative to `tests/`. A row with no test says `untested:` and why. `uv run python scripts/check_traceability.py` checks that every test named here exists.

The line numbers point at plan.md as of v0.1.0.

## Goal and scope

| # | Line | Claim | Proof |
|---|---|---|---|
| 1 | 7 | Embed one or many slides in memory and hand the features on. | `integration/test_embed.py::test_embed_slide_matches_oracle`, `integration/test_embed.py::test_embed_cohort_matches_oracle` |
| 2 | 8 | Embed a cohort to disk with one or more encoders, crash-resumable and sharded. | `integration/test_groups.py::test_partial_resume_runs_only_missing_encoder`, `integration/test_signals.py::test_rerun_after_sigkill_matches_uninterrupted_run`, `integration/test_sharding.py::test_two_shards_split_and_match_single_run` |
| 3 | 12 | Built-in presets, any timm hub model and any `nn.Module` that fits the contract. | `unit/encoders/test_presets.py::test_plan_presets_are_registered`, `unit/encoders/test_registry.py::test_hf_hub_loads_timm_model_with_spec`, `unit/encoders/test_wrap.py::test_wrap_gives_b_d` |
| 4 | 14 | Patch tokens, slide encoders, multi-scale, training, ONNX and zarr are out of scope. | untested: out of scope for v1. |

## Architecture

| # | Line | Claim | Proof |
|---|---|---|---|
| 5 | 18 | Inference runs in the consumer, not in a Stage, on fixed batches across slides. | `integration/test_embed.py::test_model_sees_only_full_batches` |
| 6 | 24, 32 | The consumer waits on each batch's `ready_event` on its own stream, not on the host. | `integration/test_sink.py::test_gpu_waits_on_consumer_stream` |
| 7 | 25 | Batches are rebatched across slides to a fixed size. | `unit/engine/test_batcher.py::test_every_row_comes_back_once_in_order`, `integration/test_embed.py::test_model_sees_only_full_batches` |
| 8 | 26 | Preprocessing runs on the GPU, then the models, then an async device-to-host copy. | `unit/encoders/test_preprocess.py::test_gpu_matches_torchvision_cpu`, `unit/engine/test_runtime.py::test_gpu_d2h_matches_cpu_with_buffer_reuse`, `integration/test_embed.py::test_gpu_matches_oracle` |
| 9 | 27 | Results are reassembled per slide. | `unit/engine/test_batcher.py::test_every_row_comes_back_once_in_order` |
| 10 | 28 | The consumer yields `SlideEmbedding` objects or hands them to the writer thread. | `integration/test_embed.py::test_embed_cohort_matches_oracle`, `unit/io/test_writer_thread.py::test_save_slide_writes_h5_and_shard_row` |
| 11 | 31 | The sink yields raw `CollatedPatchBatch` objects with cupy arrays untouched. | `integration/test_sink.py::test_cpu_events_and_totals`, `integration/test_sink.py::test_gpu_waits_on_consumer_stream` |
| 12 | 33 | One thread calls the models with a fixed batch size, so `torch.compile` and CUDA graphs work. | `integration/test_embed.py::test_model_sees_only_full_batches`, `integration/test_compile.py::test_compiled_matches_eager_without_recompiles` |
| 13 | 34 | cupy to torch through DLPack is zero copy. | `unit/encoders/test_preprocess.py::test_cupy_view_shares_memory`, `unit/encoders/test_preprocess.py::test_numpy_view_shares_memory` |
| 14 | 34 | Resize, normalize, dtype and `channels_last` run on the GPU. | `unit/encoders/test_preprocess.py::test_gpu_matches_torchvision_cpu` |
| 15 | 35 | Disk writes run in a writer thread with a bounded queue, so a slow disk blocks the producer. | `unit/io/test_writer_thread.py::test_slow_writer_blocks_producer_and_runs_jobs_in_order` |

## Needed in wsi-patching

| # | Line | Claim | Proof |
|---|---|---|---|
| 16 | 39 | `EndOfStream` carries the slide id and `on_slide_end` reaches the sink. | `integration/test_sink.py::test_cpu_events_and_totals` |
| 17 | 40 | `CollatedPatchBatch` exposes the level-0 scale, so coords map to level 0. | `integration/test_embed.py::test_coords_map_to_slide_pixels`, `integration/test_groups.py::test_other_tile_size_makes_two_groups`, `integration/test_real_slide.py::test_real_slide_on_gpu` |
| 18 | 41 | `SlideFailed` reaches the consumer, so the manifest records failures. | `integration/test_sink.py::test_cpu_events_and_totals`, `integration/test_to_disk.py::test_corrupt_slide_fails_and_retries` |
| 19 | 42 | Producers run on their own CUDA streams, and each batch carries a `ready_event`. | `integration/test_sink.py::test_gpu_waits_on_consumer_stream` |
| 20 | 44 | wsi-embed needs `wsi-patching>=0.6.0`. | untested: a dependency bound in `pyproject.toml`, now `>=0.6.3`. `uv lock --check` guards it. |

## Package layout

| # | Line | Claim | Proof |
|---|---|---|---|
| 21 | 50 | `wsi_embed` exports `Embedder`, `load_encoder`, `register_encoder`, `wrap`, `EncoderSpec`, `SlideEmbedding` and `FeatureDataset`. | `unit/test_layout.py::test_public_names` |
| 22 | 51 to 68 | The modules of the layout exist, with one preset module per family. | `unit/test_layout.py::test_module_imports` |
| 23 | 74 | Tooling, Python >= 3.11, extras and dependencies. | untested: set in `pyproject.toml` and enforced by `scripts/check.sh` and CI. |

## Encoder contract

| # | Line | Claim | Proof |
|---|---|---|---|
| 24 | 82 to 99 | `EncoderSpec` has the listed fields, validates them and round-trips through a dict. | `unit/encoders/test_spec.py::test_rule`, `unit/encoders/test_spec.py::test_valid_edge_cases`, `unit/encoders/test_spec.py::test_round_trip_full` |
| 25 | 92 | `autocast_dtype=None` means fp32. | `unit/engine/test_runtime.py::test_precision_table` |
| 26 | 93 | `nested_dims` are validated on slice. | `unit/io/test_dataset.py::test_dim_slices_on_read`, `unit/encoders/test_spec.py::test_rule` |
| 27 | 95 | `hub_revision` is a pinned commit. | `unit/encoders/test_spec.py::test_rule`, `unit/encoders/test_presets.py::test_preset_is_pinned_with_full_sources` |
| 28 | 99 | `sources` maps fields to `card`, `official-code`, `trident` or `wsi-embed`. | `unit/encoders/test_spec.py::test_rule` |
| 29 | 103 | `forward` maps a preprocessed `(B,3,S,S)` batch to `(B,D)`. | `unit/encoders/test_wrap.py::test_wrap_gives_b_d`, `unit/encoders/test_wrap.py::test_check_encoder_wrong_dim` |
| 30 | 104 | `preprocess` takes uint8 `(B,3,H,W)` on the GPU and can be overridden. | `unit/encoders/test_preprocess.py::test_preprocess_override_is_honored`, `unit/encoders/test_preprocess.py::test_gpu_matches_torchvision_cpu` |
| 31 | 107 | Weights stay fp32 and the forward pass runs under the spec's autocast. | `unit/engine/test_runtime.py::test_precision_table`, `unit/engine/test_runtime.py::test_forward_runs_the_plan` |
| 32 | 107 | A global `precision=` overrides the spec, including `bf16-weights`. | `unit/engine/test_runtime.py::test_precision_table`, `unit/test_config.py::test_other_feature_inputs_change_hash` |

## Registry

| # | Line | Claim | Proof |
|---|---|---|---|
| 33 | 112 | `load_encoder(name)` loads a preset. | `integration/test_download.py::test_download_then_offline_run`, `unit/encoders/test_registry.py::test_vit_tiny_random_is_deterministic` |
| 34 | 113 | `load_encoder("hf-hub:org/model", spec=...)` loads any timm hub model, and needs a spec. | `unit/encoders/test_registry.py::test_hf_hub_loads_timm_model_with_spec`, `unit/encoders/test_registry.py::test_hf_hub_needs_spec` |
| 35 | 114 | `wrap(module, spec)` makes an encoder of any `nn.Module`. | `unit/encoders/test_wrap.py::test_wrap_gives_b_d`, `unit/encoders/test_wrap.py::test_wrap_sets_eval_mode` |
| 36 | 116 | `@register_encoder(name)` registers a factory, and a name registers once. | `unit/encoders/test_registry.py::test_duplicate_name_raises`, `unit/encoders/test_registry.py::test_registered_spec_needs_no_load` |
| 37 | 120 | Third-party packages register through the `wsi_embed.encoders` entry point. | `unit/encoders/test_registry.py::test_entry_point_registers_and_loads` |
| 38 | 120 | Variants are separate names, so the name in the output dir identifies the features. | `unit/encoders/test_presets.py::test_plan_presets_are_registered`, `unit/test_config.py::test_every_feature_field_changes_hash`, `parity/test_virchow2.py::test_cls_variant_is_first_half` |

## Presets

| # | Line | Claim | Proof |
|---|---|---|---|
| 39 | 124 | Each preset copies its reference setup, and each field records its source. | `unit/encoders/test_presets.py::test_preset_is_pinned_with_full_sources`, `integration/test_cli.py::test_list_encoders_verbose` |
| 40 | 124 | Where no source gives an mpp, the default is 0.5 mpp. | `unit/encoders/test_presets.py::test_preset_matches_plan_table` |
| 41 | 128 | `uni2-h`: 256 px, 224 bilinear, ImageNet, 1536 CLS, no autocast. fp16 since `preset_version` 2, see the steps.md deviation log. | `unit/encoders/test_presets.py::test_preset_matches_plan_table`, `parity/test_uni2_h.py::test_uni2_h_parity` |
| 42 | 129 | `virchow2`: 224 px, 224 bicubic, ImageNet, 2560 CLS + mean of patch tokens, fp16. | `unit/encoders/test_presets.py::test_preset_matches_plan_table`, `parity/test_virchow2.py::test_virchow2_parity` |
| 43 | 130 | `virchow2-cls`: as `virchow2`, 1280 CLS. | `unit/encoders/test_presets.py::test_preset_matches_plan_table`, `parity/test_virchow2.py::test_virchow2_parity`, `parity/test_virchow2.py::test_cls_variant_is_first_half` |
| 44 | 131 | `h-optimus-1`: 224 px, no resize, its own mean and std, 1536 CLS, fp16, no Bioptimus SDK. | `unit/encoders/test_presets.py::test_preset_matches_plan_table`, `parity/test_h_optimus_1.py::test_h_optimus_1_parity` |
| 45 | 132 | `conch-v1.5`: 512 px, 448 bilinear, ImageNet, 768 attentional pooler + LayerNorm, fp16, own loader. | `unit/encoders/test_presets.py::test_preset_matches_plan_table`, `parity/test_conch_v15.py::test_conch_v15_parity` |
| 46 | 133 | `pathryoshka-b`: 224 px, 224 bicubic, ImageNet, 768 CLS, nested 384/192/96/48, fp16. | `unit/encoders/test_presets.py::test_preset_matches_plan_table`, `parity/test_pathryoshka_b.py::test_pathryoshka_b_parity` |
| 47 | 134 | `resnet50-tv`: 256 px, 224 bilinear with antialias, ImageNet, 1024 layer3 + avg pool. | `unit/encoders/test_presets.py::test_preset_matches_plan_table`, `parity/test_resnet50_tv.py::test_resnet50_tv_parity` |
| 48 | 136 | Exact values are confirmed against the gated configs. | `parity/test_uni2_h.py::test_uni2_h_parity`, `parity/test_virchow2.py::test_virchow2_parity`, `parity/test_h_optimus_1.py::test_h_optimus_1_parity`, `parity/test_conch_v15.py::test_conch_v15_parity`, `parity/test_pathryoshka_b.py::test_pathryoshka_b_parity` |
| 49 | 138 | Foundation-model presets are gated and CC-BY-NC-ND, ResNet50 is BSD-3. | `unit/encoders/test_presets.py::test_preset_matches_plan_table` |
| 50 | 139 | `conch-v1.5` is checked against TITAN's `return_conch()`. | `parity/test_conch_v15.py::test_conch_v15_parity`. The loader resamples the grid once at load time, not the native grid: see the M3.5 deviation. |
| 51 | 140 | `h-optimus-1` pins the newest hub commit, after reading what changed on 2026-11-26. | `unit/encoders/test_presets.py::test_preset_is_pinned_with_full_sources`. The review of the change was a manual step in M3.4. |
| 52 | 141 | Pathryoshka's nested feature slice is `output[:, :48]`. | `parity/test_pathryoshka_b.py::test_nested_dim_is_feature_prefix`, `unit/io/test_dataset.py::test_dim_slices_on_read` |
| 53 | 143 | Hub revisions are pinned, and moving a pin or `preset_version` changes the config hash. | `unit/encoders/test_presets.py::test_preset_is_pinned_with_full_sources`, `unit/test_config.py::test_every_feature_field_changes_hash`. That such a change is a minor release with a changelog entry is release process. |

## Patching

| # | Line | Claim | Proof |
|---|---|---|---|
| 54 | 150 to 155 | The default pipeline is `WSIGrid` at the spec's mpp with `fallback_mode="resample"`, then `TilePlanner`, `PlanTissueFilter`, `ReadWindowChunker`, `RegionReadAndBatch`. | `unit/test_config.py::test_describe_pipeline_drops_paths_and_speed_knobs`, `integration/test_oracle.py::test_tissue_slide_matches_dry_run`, `integration/test_format_freeze.py::test_golden_reads_and_every_key_is_documented` |
| 55 | 157 | `PlanTissueFilter` gives the same tiles and pixels as `TissueSegmentationFilter` after the read, and the default drops noisy glass that `OtsuFilter` alone keeps. | `integration/test_tissue.py::test_same_tiles_and_pixels_as_filtering_after_the_read`, `integration/test_oracle.py::test_default_drops_noisy_glass_that_otsu_keeps`, `integration/test_oracle.py::test_blank_slide_is_empty` |
| 56 | 159 | The tissue filter is library-wide, not per model. | `unit/engine/test_grouping.py::test_presets_group_as_the_plan_says`, `unit/test_config.py::test_describe_pipeline_drops_paths_and_speed_knobs` |
| 57 | 159 | When the segmenter covers less than half of the stained area, the filter warns and also keeps the stained area and everything darker than the glass. | `integration/test_tissue.py::test_falls_back_to_stained_area_when_the_segmenter_misses`, `integration/test_tissue.py::test_fallback_keeps_pale_grey_tissue` |
| 58 | 159 | Reading at a non-native mpp uses Lanczos, recorded in `config.yaml`. | `integration/test_format_freeze.py::test_golden_reads_and_every_key_is_documented`, `integration/test_oracle.py::test_window_size_changes_resampled_patches` |
| 59 | 161 | Any unsealed wsi-patching pipeline factory works, and wsi-embed adds the sink. | `integration/test_custom_patching.py::test_roi_pipeline_embeds_only_roi_patches`, `integration/test_custom_patching.py::test_sealed_pipeline_raises` |
| 60 | 172 | wsi-embed warns when the pipeline's mpp or tile size differs from the spec. | `integration/test_custom_patching.py::test_mismatch_warns_once`, `integration/test_custom_patching.py::test_matching_factory_does_not_warn` |
| 61 | 172 | `dry_run()` and `visualize_audit()` work on the same pipeline. | `integration/test_custom_patching.py::test_roi_pipeline_embeds_only_roi_patches`, `integration/test_custom_patching.py::test_visualize_audit_on_embedder_pipeline` |

## Multi-encoder runs

| # | Line | Claim | Proof |
|---|---|---|---|
| 62 | 176 | Encoders group by patching config. Each group is one read pass, and groups run one after another. | `integration/test_groups.py::test_same_patching_shares_one_read`, `integration/test_groups.py::test_other_tile_size_makes_two_groups`, `unit/engine/test_grouping.py::test_mpp_and_tile_size_split_groups` |
| 63 | 176 | Presets group as `uni2-h` + `resnet50-tv`, `virchow2` + `h-optimus-1` + `pathryoshka-b`, and `conch-v1.5` alone. | `unit/engine/test_grouping.py::test_presets_group_as_the_plan_says` |
| 64 | 177 | All models in a group sit on the GPU together, each with its own batch size. | `integration/test_groups.py::test_same_patching_shares_one_read`. Other groups wait on the CPU: see the M3.8 deviation. |
| 65 | 177 | A warmup at full batch size runs before any slide is read. | `unit/engine/test_runtime.py::test_warmup_runs_full_batch`, `integration/test_embed.py::test_warmup_oom_fails_before_any_read` |
| 66 | 177 | Out of memory in warmup suggests a smaller batch or splitting encoders. | `unit/engine/test_runtime.py::test_warmup_oom_names_encoder_and_batch_size` |
| 67 | 178 | A `shared_grid=` override. | untested: a later option, not built. |

## Python API

| # | Line | Claim | Proof |
|---|---|---|---|
| 68 | 187 | `Embedder` takes one encoder name or a list. | `integration/test_embed.py::test_embed_slide_matches_oracle`, `integration/test_groups.py::test_same_patching_shares_one_read` |
| 69 | 189 | `embed_slide` raises on failure. | `integration/test_embed.py::test_corrupt_slide_fails` |
| 70 | 192 | `embed()` yields in completion order, or input order with `ordered=True`. | `integration/test_embed.py::test_embed_cohort_matches_oracle`, `integration/test_groups.py::test_same_patching_shares_one_read` |
| 71 | 193 | `embed()` yields one `SlideEmbedding` per slide and encoder. | `integration/test_groups.py::test_same_patching_shares_one_read` |
| 72 | 195 | `to_disk` is resumable. | `integration/test_to_disk.py::test_resume_skips_done_and_recomputes_deleted` |
| 73 | 199 to 206 | `SlideEmbedding` holds `wsi_id`, `encoder`, `features`, `coords`, `patch_size_level0` and `meta`. | `integration/test_embed.py::test_embed_slide_matches_oracle` |
| 74 | 204 | `coords` are level-0 px of the top-left corner. | `integration/test_embed.py::test_coords_map_to_slide_pixels` |
| 75 | 206 | `meta` holds the spec and versions, and metadata columns only with `keep_meta`. | `integration/test_embed.py::test_embed_slide_matches_oracle`, `integration/test_embed.py::test_embed_cohort_matches_oracle` |
| 76 | 209 | Option `device`. | `unit/engine/test_runtime.py::test_pick_device`, `integration/test_embed.py::test_gpu_matches_oracle` |
| 77 | 209 | Option `batch_size`, per encoder allowed. | `integration/test_groups.py::test_same_patching_shares_one_read` |
| 78 | 209 | Option `precision`. | `unit/engine/test_runtime.py::test_precision_table`, `unit/engine/test_runtime.py::test_forward_runs_the_plan` |
| 79 | 209 | Option `compile`. | `integration/test_compile.py::test_compiled_matches_eager_without_recompiles` |
| 80 | 209 | Option `patching`. | `integration/test_custom_patching.py::test_roi_pipeline_embeds_only_roi_patches` |
| 81 | 209 | Option `keep_meta`. | `integration/test_embed.py::test_embed_slide_matches_oracle`, `unit/io/test_h5.py::test_round_trip_is_exact` |
| 82 | 209 | Option `progress`. | `integration/test_to_disk.py::test_progress_line` |
| 83 | 209 | Failed slides in `embed()` are skipped and collected in `emb.failed`. | `integration/test_embed.py::test_corrupt_slide_fails` |

## CLI

| # | Line | Claim | Proof |
|---|---|---|---|
| 84 | 213 | Every flag is an `EmbedConfig` field, and YAML configs round-trip. | `integration/test_cli.py::test_config_file_and_flags_give_same_config`, `unit/test_config.py::test_yaml_round_trip`, `unit/test_cli_args.py::test_config_arg` |
| 85 | 216 | `run --slides --encoders --out`. | `integration/test_cli.py::test_csv_ids_and_duplicates`, `integration/test_cli.py::test_config_file_and_flags_give_same_config` |
| 86 | 217 | `run --config --shard i/n`, or `RANK` and `WORLD_SIZE` from the environment. | `unit/test_config.py::test_parse_shard`, `integration/test_sharding.py::test_two_shards_split_and_match_single_run`, `integration/test_slurm.py::test_task_runs_its_shard` |
| 87 | 218 | `run --retry-failed`. | `integration/test_to_disk.py::test_corrupt_slide_fails_and_retries`, `unit/test_config.py::test_yaml_round_trip` |
| 88 | 219 | `status`. | `integration/test_cli.py::test_status_counts` |
| 89 | 220 | `verify`. | `integration/test_cli.py::test_verify` |
| 90 | 221 | `download` prefetches weights for offline nodes. | `integration/test_download.py::test_download_then_offline_run`, `integration/test_download.py::test_download_needs_pinned_weights`, `unit/encoders/test_registry.py::test_download_fetches_only_hub_files` |
| 91 | 222 | `list-encoders --verbose` shows license, gated and field sources. | `integration/test_cli.py::test_list_encoders_verbose` |
| 92 | 223 | `inspect`. | `integration/test_cli.py::test_inspect` |
| 93 | 226 | Slides are a list, a glob, or a CSV with `slide_id,path`. | `unit/test_cli_args.py::test_read_slides_paths_globs_and_csv` |
| 94 | 226 | `wsi_id` is the file stem unless the CSV gives one. | `unit/test_cli_args.py::test_read_slides_paths_globs_and_csv`, `integration/test_cli.py::test_csv_ids_and_duplicates` |
| 95 | 226 | Duplicate ids raise at startup. | `unit/test_cli_args.py::test_read_slides_errors`, `integration/test_cli.py::test_csv_ids_and_duplicates`, `integration/test_embed.py::test_duplicate_ids_raise` |
| 96 | 226 | Missing weights in offline mode fail fast with the `download` command to run. | `integration/test_download.py::test_offline_run_fails_fast` |
| 97 | 228 | One progress line: slides done / total, patches/s, ETA, failures. | `integration/test_to_disk.py::test_progress_line` |
| 98 | 228 | Logging follows wsi-patching's `verbosity_level`. | `integration/test_embed.py::test_verbosity_level_reaches_wsi_patching`, `unit/test_config.py::test_yaml_round_trip` |
| 99 | 228 | The run ends with per-encoder timings. | `integration/test_cli.py::test_config_file_and_flags_give_same_config` |
| 100 | 228 | `profile=True` prints the profiler table. | `integration/test_profile.py::test_profile_table_has_all_row_kinds` |

## Training side

| # | Line | Claim | Proof |
|---|---|---|---|
| 101 | 233 | `FeatureDataset(dir, labels=, dim=)` yields `(features, coords, wsi_id[, label])` per slide. | `unit/io/test_dataset.py::test_items_match_manifest`, `unit/io/test_dataset.py::test_labels_attach_by_id`, `unit/io/test_dataset.py::test_dim_slices_on_read` |
| 102 | 236 | No patch sampling, caching or collate logic. | untested: a scope statement, not behavior. |

## Output and resume

| # | Line | Claim | Proof |
|---|---|---|---|
| 103 | 242 | `run.yaml` holds encoders, groups, shards and package versions. | `integration/test_groups.py::test_partial_resume_runs_only_missing_encoder`, `integration/test_format_freeze.py::test_golden_reads_and_every_key_is_documented` |
| 104 | 244 | `config.yaml` holds the resolved config, preset version, hub revision, license and config hash. | `integration/test_to_disk.py::test_layout_and_equal_to_embed_slide`, `integration/test_format_freeze.py::test_golden_reads_and_every_key_is_documented` |
| 105 | 245 | `manifest.<shard>.jsonl` has one line per finished or failed slide with `wsi_id`, `path`, `n_patches`, `status`, `seconds`, `error`. | `unit/io/test_manifest.py::test_rows_round_trip_and_merge_shards`, `integration/test_format_freeze.py::test_golden_reads_and_every_key_is_documented` |
| 106 | 246 | `h5/<wsi_id>.h5` holds `features` (N,D), `coords` (N,2) int32, and attrs spec, mpp, `patch_size_level0`. | `unit/io/test_h5.py::test_round_trip_is_exact`, `integration/test_format_freeze.py::test_golden_reads_and_every_key_is_documented` |
| 107 | 251 | The unit of completion is one `(slide, encoder)` pair, written to a temp file, then renamed. The file existing means done. | `unit/io/test_h5.py::test_failed_write_leaves_no_file`, `unit/io/test_h5.py::test_failed_write_keeps_old_file`, `unit/io/test_manifest.py::test_deleted_file_is_redone` |
| 108 | 252 | CLAM / TRIDENT naming, float16 by default, `--dtype float32` optional. | `unit/io/test_h5.py::test_round_trip_is_exact`, `integration/test_cli.py::test_inspect`, `integration/test_format_freeze.py::test_golden_reads_and_every_key_is_documented` |
| 109 | 252 | No compression by default, `lzf` optional. | `unit/io/test_h5.py::test_round_trip_is_exact` |
| 110 | 252 | Metadata columns only with `keep_meta=True`. | `integration/test_embed.py::test_embed_cohort_matches_oracle`, `integration/test_format_freeze.py::test_golden_reads_and_every_key_is_documented` |
| 111 | 253 | Nested dims are never truncated on disk, only sliced at read time. | `unit/io/test_dataset.py::test_dim_slices_on_read` |
| 112 | 254 | Resume reads each slide once and runs only the missing encoders. Slides done for every encoder are skipped. | `integration/test_groups.py::test_partial_resume_runs_only_missing_encoder`, `integration/test_to_disk.py::test_resume_skips_done_and_recomputes_deleted`, `unit/io/test_manifest.py::test_partial_dir`, `unit/io/test_manifest.py::test_all_done` |
| 113 | 254 | A changed config hash refuses to write into that encoder's dir. | `integration/test_to_disk.py::test_changed_config_raises`, `unit/io/test_manifest.py::test_mismatched_hash_names_encoder_and_both_hashes` |
| 114 | 255 | SIGTERM / SIGINT stop new slides, finish fully embedded slides, drop partial ones and flush manifests. | `unit/engine/test_signals.py::test_first_signal_sets_flag_and_handlers_come_back`, `integration/test_signals.py::test_sigterm_writes_finished_slides_and_exits_requeue`, `integration/test_to_disk.py::test_failure_after_a_signal_is_not_recorded` |
| 115 | 255 | The exit code is distinct, for SLURM requeue. | `integration/test_signals.py::test_sigterm_writes_finished_slides_and_exits_requeue`, `integration/test_signals.py::test_second_signal_exits_at_once`, `integration/test_slurm.py::test_exit_75_requeues` |
| 116 | 255 | Hard kills are safe through atomic renames. | `integration/test_signals.py::test_rerun_after_sigkill_matches_uninterrupted_run` |
| 117 | 255 | Each start removes stale temp files. | `unit/io/test_h5.py::test_cleanup_stale_tmp`, `integration/test_signals.py::test_rerun_after_sigkill_matches_uninterrupted_run` |
| 118 | 255 | Nothing is checkpointed within a slide. | `integration/test_signals.py::test_sigterm_writes_finished_slides_and_exits_requeue` |
| 119 | 256 | Failed slides are recorded and skipped, and `--retry-failed` reruns them. | `integration/test_to_disk.py::test_corrupt_slide_fails_and_retries`, `unit/io/test_manifest.py::test_failed_skipped_unless_retry` |
| 120 | 256 | A slide with zero patches is a success with an empty file and a warning. | `integration/test_to_disk.py::test_blank_slide_gives_empty_file`, `integration/test_embed.py::test_blank_slide_is_empty_and_warns` |
| 121 | 257 | `verify` checks that every done file opens and matches its manifest row count. | `integration/test_cli.py::test_verify` |

## Performance

| # | Line | Claim | Proof |
|---|---|---|---|
| 122 | 261 | Reading and filtering stay in wsi-patching. | `integration/test_sink.py::test_cpu_events_and_totals` |
| 123 | 262 | Fixed batch size across slide boundaries, last batch padded. | `integration/test_embed.py::test_model_sees_only_full_batches`, `unit/engine/test_batcher.py::test_padding_is_marked` |
| 124 | 263 | Per-preset autocast and `channels_last`. | `unit/engine/test_runtime.py::test_precision_table`, `unit/encoders/test_preprocess.py::test_cpu_matches_torchvision` |
| 125 | 263 | Optional `torch.compile` and CUDA graphs. | `integration/test_compile.py::test_compiled_matches_eager_without_recompiles` |
| 126 | 264 | Async device-to-host copies on a side stream into pinned host buffers. | `unit/engine/test_runtime.py::test_gpu_d2h_matches_cpu_with_buffer_reuse` |
| 127 | 265 | Multi-GPU is one process per GPU with sharded slides, each shard with its own manifest. | `integration/test_sharding.py::test_two_shards_split_and_match_single_run`, `integration/test_slurm.py::test_task_runs_its_shard` |
| 128 | 266 | The profiler adds `preprocess`, `model:<encoder>` and `write` rows to wsi-patching's. | `integration/test_profile.py::test_profile_table_has_all_row_kinds` |
| 129 | 270 | Benchmark: patches/s per preset and batch size. | `benchmarks/test_throughput.py::test_preset_throughput` |
| 130 | 271 | Benchmark: multi-GPU scaling on 1, 2 and 4 GPUs, from local NVMe and network storage. | `benchmarks/test_scaling.py::test_scaling`. Ran on 2 MIG slices from local disk only: no 4-GPU node or network storage was available (M4.4). |
| 131 | 271 | Revisit in-process multi-GPU only if scaling drops below about 90% of linear. | untested: a decision rule. M4.4 measured scaling on 2 MIG slices. |
| 132 | 272 | Benchmark: multi-encoder group vs separate runs. | `benchmarks/test_throughput.py::test_group_vs_separate` |
| 133 | 273 | Target: GPU busy > 90% for a ViT-L at batch 512 on local NVMe. | `benchmarks/test_throughput.py::test_vit_l_gpu_busy`. The target is missed: amspath/wsi-embed#12. |

## Testing

| # | Line | Claim | Proof |
|---|---|---|---|
| 134 | 277 | Unit tests for spec validation, registry and entry points, config hash, batcher reassembly, manifest resume and signal handling. | `unit/encoders/test_spec.py::test_rule`, `unit/encoders/test_registry.py::test_entry_point_registers_and_loads`, `unit/test_config.py::test_golden_hash`, `unit/engine/test_batcher.py::test_every_row_comes_back_once_in_order`, `unit/io/test_manifest.py::test_partial_dir`, `unit/engine/test_signals.py::test_first_signal_sets_flag_and_handlers_come_back` |
| 135 | 278 | `embed_slide` equals `to_disk` output on a synthetic TIFF with `vit-tiny-random` on CPU. | `integration/test_to_disk.py::test_layout_and_equal_to_embed_slide` |
| 136 | 278 | Resume after a killed run gives identical files. | `integration/test_signals.py::test_rerun_after_sigkill_matches_uninterrupted_run` |
| 137 | 278 | Partial multi-encoder resume runs only missing encoders. | `integration/test_groups.py::test_partial_resume_runs_only_missing_encoder` |
| 138 | 278 | Coords map back to the right tissue. | `integration/test_embed.py::test_coords_map_to_slide_pixels` |
| 139 | 279 | Parity: each preset's preprocessing and forward vs its reference, cosine >= 0.999. | `parity/test_resnet50_tv.py::test_resnet50_tv_parity`, `parity/test_uni2_h.py::test_uni2_h_parity`, `parity/test_virchow2.py::test_virchow2_parity`, `parity/test_h_optimus_1.py::test_h_optimus_1_parity`, `parity/test_conch_v15.py::test_conch_v15_parity`, `parity/test_pathryoshka_b.py::test_pathryoshka_b_parity` |
| 140 | 279 | Parity runs locally behind a marker before each release. A GPU runner can come later. | untested: release process. The `gated` marker is registered in `pyproject.toml`. |
| 141 | 280 | GPU tests run behind a marker. | untested: the `gpu` marker is enforced by `--strict-markers`, and `tests/conftest.py` skips it without CUDA. |

## Milestones

| # | Line | Claim | Proof |
|---|---|---|---|
| 142 | 284 to 289 | Milestones M0 to M4 and Later. | untested: a schedule, tracked in `steps.md`. |
