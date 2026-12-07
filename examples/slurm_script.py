"""A cohort to disk with your own patching. The same script runs on one machine or as a SLURM array over many GPUs.

    python slurm_script.py --slides /data/*.svs --workdir out
    wsi-embed submit slurm_script.py --cluster helios --gpus 2g.24gb:6 --time 08:00:00 \\
        -- --slides /data/*.svs --workdir out

Each array task embeds its own shard of the slides: `to_disk` reads the task from the SLURM environment.
"""

from _common import check_failed, parser, setup
from wsi_patching import LowContrastBackgroundFilter, OtsuFilter, PatchExtractor, WSIGrid

from wsi_embed import Embedder, load_encoder

args = parser(__doc__).parse_args()
slides, work = setup(args)
enc = load_encoder(args.encoder)


def patching(paths):
    return (
        WSIGrid(paths, resolution=enc.spec.mpp, unit="mpp", use_gpu=emb.device.type == "cuda")
        .then(PatchExtractor(tile_size=enc.spec.tile_size, stride=enc.spec.tile_size // 2))
        .then(LowContrastBackgroundFilter())
        .then(OtsuFilter())
    )


emb = Embedder(enc, device=args.device, patching=patching, progress=False)
emb.to_disk(slides, work / "features", num_workers=4)
check_failed(emb.failed)
