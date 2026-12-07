"""Custom patching factories: ROIs, warnings on spec mismatch, and `dry_run()` on the same factory."""

import re
import warnings
from pathlib import Path

import pytest
from wsi_patching import AttachROIs, NumpyStreamWriter, PatchExtractor, RectROIfromXMLProvider, WSIGrid
from wsi_patching.utils.wsi_thumbnail_visualization import visualize_audit

from wsi_embed import Embedder

ROI = (256, 320, 192, 128)
ASAP_XML = """<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
<Annotation Name="r" Type="Rectangle" PartOfGroup="roi"><Coordinates>
<Coordinate Order="0" X="{x0}" Y="{y0}"/><Coordinate Order="1" X="{x1}" Y="{y0}"/>
<Coordinate Order="2" X="{x1}" Y="{y1}"/><Coordinate Order="3" X="{x0}" Y="{y1}"/>
</Coordinates></Annotation>
</Annotations></ASAP_Annotations>"""


def factory(mpp=0.5, tile=64, rois=None):
    def make(slides):
        grid = WSIGrid(slides, resolution=mpp, unit="mpp", use_gpu=False)
        if rois:
            return grid.then(AttachROIs([RectROIfromXMLProvider(rois)])).then(
                PatchExtractor(tile_size=tile, stride=tile)
            )
        return grid.then(PatchExtractor(tile_size=tile, stride=tile))

    return make


def embedder(enc, patching) -> Embedder:
    return Embedder(enc, device="cpu", batch_size=8, patching=patching, progress=False)


def kept(pipe) -> int:
    return sum(len(s["kept"]) for s in pipe.dry_run(num_workers=1).get_audit()["by_slide"].values())


def test_roi_pipeline_embeds_only_roi_patches(tissue_slide, mean_rgb, tmp_path):
    x, y, w, h = ROI
    xml = tmp_path / "tissue.xml"
    xml.write_text(ASAP_XML.format(x0=x, y0=y, x1=x + w, y1=y + h))
    make = factory(rois={Path(tissue_slide).stem: str(xml)})
    emb = embedder(mean_rgb, make)
    se = emb.embed_slide(tissue_slide)
    grid = {(i, j) for i in range(x, x + w, 64) for j in range(y, y + h, 64)}
    assert {tuple(c) for c in se.coords.tolist()} == grid and len(se.coords) == len(grid)
    assert kept(make([tissue_slide])) == kept(emb.pipeline([tissue_slide])) == len(grid)


@pytest.mark.parametrize(
    "kw,match", [({"tile": 128}, "tile size is 128, .* expects 64"), ({"mpp": 1.0}, "mpp is 1.0, .* expects 0.5")]
)
def test_mismatch_warns_once(tissue_slide, mean_rgb, kw, match):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        embedder(mean_rgb, factory(**kw)).embed_slide(tissue_slide)
    msgs = [str(w.message) for w in seen if str(w.message).startswith("patching")]
    assert len(msgs) == 1 and re.search(match, msgs[0])


def test_matching_factory_does_not_warn(tissue_slide, mean_rgb):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        embedder(mean_rgb, factory()).pipeline([tissue_slide])


def test_sealed_pipeline_raises(tissue_slide, mean_rgb):
    with pytest.raises(ValueError, match="without a writer"):
        embedder(mean_rgb, lambda s: factory()(s).to(NumpyStreamWriter())).pipeline([tissue_slide])


def test_visualize_audit_on_embedder_pipeline(tissue_slide, mean_rgb, tmp_path):
    pipe = embedder(mean_rgb, factory()).pipeline([tissue_slide])
    pipe.dry_run(num_workers=1)
    visualize_audit(pipe, tissue_slide, save_path=tmp_path / "audit.html")
    assert (tmp_path / "audit.html").stat().st_size
