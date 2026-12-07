"""Embed slides in memory and feed each slide's features straight into a toy attention-MIL head."""

import torch
from _common import AttentionMIL, check_failed, parser, setup

from wsi_embed import Embedder

args = parser(__doc__).parse_args()
slides, _ = setup(args)
emb = Embedder(args.encoder, device=args.device, batch_size=64, progress=False)
head = AttentionMIL(emb.spec.embed_dim).eval()

with torch.no_grad():
    for se in emb.embed(slides, ordered=True):
        p = torch.softmax(head(se.features), 0)
        print(f"{se.wsi_id}: {len(se.coords)} patches, p(class 1) = {p[1]:.3f}")
check_failed(emb.failed)
