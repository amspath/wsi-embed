"""A cohort to disk with the default patching. The same script runs on one machine or as a SLURM array over many GPUs.

    python slurm_script.py --slides /data/*.svs --workdir out
    wsi-embed submit slurm_script.py --cluster helios --gpus 2g.24gb:6 --time 08:00:00 \\
        -- --slides /data/*.svs --workdir out

Each array task embeds its own shard of the slides: `to_disk` reads the task from the SLURM environment.
"""

from _common import check_failed, parser, setup

from wsi_embed import Embedder

args = parser(__doc__).parse_args()
slides, work = setup(args)

emb = Embedder(args.encoder, device=args.device, progress=False)
emb.to_disk(slides, work / "features", num_workers=4)
check_failed(emb.failed)
