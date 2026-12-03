"""Slide lists for the CLI: paths, globs and CSV files."""

import pytest

from wsi_embed.cli import config_arg, read_slides


def test_read_slides_paths_globs_and_csv(tmp_path):
    for n in ("a.tif", "b.tif"):
        (tmp_path / n).touch()
    csv = tmp_path / "s.csv"
    csv.write_text("slide_id,path\ncase-9,/x/c.svs\n")
    got = read_slides([str(tmp_path / "*.tif"), "/y/d.svs", str(csv)])
    assert got == {"a": str(tmp_path / "a.tif"), "b": str(tmp_path / "b.tif"), "d": "/y/d.svs", "case-9": "/x/c.svs"}


def test_read_slides_errors(tmp_path):
    with pytest.raises(ValueError, match=r"'a': /x/a.tif and /y/a.svs"):
        read_slides(["/x/a.tif", "/y/a.svs"])
    with pytest.raises(ValueError, match="no slides match"):
        read_slides([str(tmp_path / "*.tif")])


def test_config_arg():
    assert config_arg(["run", "--config", "a.yaml"]) == config_arg(["run", "--config=a.yaml"])
    assert config_arg(["run", "--slides", "x"]) is None
