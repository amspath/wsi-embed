"""Embed only the patches inside a rectangle ROI, with your own wsi-patching pipeline."""

from pathlib import Path

import torch
from _common import SIZE, check_failed, parser, setup
from wsi_patching import AttachROIs, PatchExtractor, RectROIfromXMLProvider, WSIGrid

from wsi_embed import Embedder, load_encoder

ASAP_XML = """<?xml version="1.0"?>
<ASAP_Annotations><Annotations>
<Annotation Name="roi" Type="Rectangle" PartOfGroup="roi"><Coordinates>
<Coordinate Order="0" X="{a}" Y="{a}"/><Coordinate Order="1" X="{b}" Y="{a}"/>
<Coordinate Order="2" X="{b}" Y="{b}"/><Coordinate Order="3" X="{a}" Y="{b}"/>
</Coordinates></Annotation>
</Annotations></ASAP_Annotations>"""

args = parser(__doc__).parse_args()
slides, work = setup(args, n=2)
enc = load_encoder(args.encoder)
device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

rois = {}
for s in slides:
    xml = work / f"{Path(s).stem}.xml"
    xml.write_text(ASAP_XML.format(a=SIZE // 4, b=3 * SIZE // 4))
    rois[xml.stem] = str(xml)


def roi_patching(paths):
    return (
        WSIGrid(paths, resolution=enc.spec.mpp, unit="mpp", use_gpu=device.type == "cuda")
        .then(AttachROIs([RectROIfromXMLProvider(rois)]))
        .then(PatchExtractor(tile_size=enc.spec.tile_size, stride=enc.spec.tile_size))
    )


for name, patching in (("default", None), ("roi", roi_patching)):
    emb = Embedder(enc, device=device, batch_size=64, patching=patching, progress=False)
    for se in emb.embed(slides, ordered=True):
        x0, y0 = se.coords.min(0) if len(se.coords) else (0, 0)
        print(f"{name:8} {se.wsi_id}: {len(se.coords)} patches, top-left at ({x0}, {y0})")
    check_failed(emb.failed)
