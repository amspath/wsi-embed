"""Manifest append and merge, and the resume planner."""

import pytest
import yaml

from wsi_embed.io._h5 import h5_path, write_h5
from wsi_embed.io.manifest import ManifestRow, append_row, manifest_path, plan_work, read_manifest

ENCODERS = {"enc-a": "hash-a", "enc-b": "hash-b"}
SLIDES = ["s1", "s2", "s3"]


def ok(w, n=3):
    return ManifestRow(w, f"/data/{w}.svs", n, "success", 1.5)


def failed(w):
    return ManifestRow(w, f"/data/{w}.svs", 0, "failed", 0.1, "boom")


def finish(out, enc, w, make_emb, shard=0):
    write_h5(h5_path(out / enc, w), make_emb(w))
    append_row(manifest_path(out / enc, shard), ok(w))


def test_rows_round_trip_and_merge_shards(tmp_path):
    append_row(manifest_path(tmp_path, 0), ok("s1"))
    append_row(manifest_path(tmp_path, 0), failed("s2"))
    append_row(manifest_path(tmp_path, 1), failed("s1"))
    append_row(manifest_path(tmp_path, 1), ok("s2"))
    append_row(manifest_path(tmp_path, 1), failed("s3"))
    assert read_manifest(tmp_path) == {"s1": ok("s1"), "s2": ok("s2"), "s3": failed("s3")}


def test_truncated_line_is_skipped_and_next_append_is_clean(tmp_path):
    p = manifest_path(tmp_path)
    append_row(p, ok("s1"))
    with open(p, "a") as f:
        f.write('{"wsi_id": "s2", "pa')
    with pytest.warns(UserWarning, match="partial line"):
        assert read_manifest(tmp_path) == {"s1": ok("s1")}
    append_row(p, ok("s3"))
    with pytest.warns(UserWarning, match="partial line"):
        assert read_manifest(tmp_path) == {"s1": ok("s1"), "s3": ok("s3")}


def test_empty_dir(tmp_path):
    assert read_manifest(tmp_path / "missing") == {}
    assert plan_work(SLIDES, ENCODERS, tmp_path) == {w: ["enc-a", "enc-b"] for w in SLIDES}


def test_partial_dir(tmp_path, make_emb):
    finish(tmp_path, "enc-a", "s1", make_emb)
    finish(tmp_path, "enc-b", "s1", make_emb)
    finish(tmp_path, "enc-b", "s2", make_emb, shard=1)
    assert plan_work(SLIDES, ENCODERS, tmp_path) == {"s2": ["enc-a"], "s3": ["enc-a", "enc-b"]}


def test_all_done(tmp_path, make_emb):
    for e in ENCODERS:
        for w in SLIDES:
            finish(tmp_path, e, w, make_emb)
    assert plan_work(SLIDES, ENCODERS, tmp_path) == {}


def test_deleted_file_is_redone(tmp_path, make_emb):
    finish(tmp_path, "enc-a", "s1", make_emb)
    h5_path(tmp_path / "enc-a", "s1").unlink()
    assert plan_work(["s1"], {"enc-a": "hash-a"}, tmp_path) == {"s1": ["enc-a"]}


def test_failed_skipped_unless_retry(tmp_path, make_emb):
    finish(tmp_path, "enc-a", "s1", make_emb)
    append_row(manifest_path(tmp_path / "enc-a"), failed("s2"))
    enc = {"enc-a": "hash-a"}
    assert plan_work(SLIDES, enc, tmp_path) == {"s3": ["enc-a"]}
    assert plan_work(SLIDES, enc, tmp_path, retry_failed=True) == {"s2": ["enc-a"], "s3": ["enc-a"]}


def test_mismatched_hash_names_encoder_and_both_hashes(tmp_path):
    (tmp_path / "enc-b").mkdir()
    (tmp_path / "enc-b" / "config.yaml").write_text(yaml.safe_dump({"config_hash": "old-hash"}))
    (tmp_path / "enc-a").mkdir()
    (tmp_path / "enc-a" / "config.yaml").write_text(yaml.safe_dump({"config_hash": "hash-a"}))
    with pytest.raises(ValueError, match=r"'enc-b'.*old-hash.*hash-b.*wsi-patching upgrade"):
        plan_work(SLIDES, ENCODERS, tmp_path)
