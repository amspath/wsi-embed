"""Turn your own `nn.Module` into an encoder with `wrap()`: here `--encoder` plus a 32-dim projection."""

from dataclasses import replace

from _common import parser, setup
from torch import nn

from wsi_embed import Embedder, check_encoder, load_encoder, register_encoder, wrap

args = parser(__doc__).parse_args()
slides, _ = setup(args, n=1)
backbone = load_encoder(args.encoder)
spec = replace(backbone.spec, name=f"{backbone.spec.name}-proj32", embed_dim=32, nested_dims=())
enc = wrap(nn.Sequential(backbone, nn.Linear(backbone.spec.embed_dim, 32)), spec)
check_encoder(enc)

register_encoder(spec.name, spec=spec)(lambda: enc)
se = Embedder(spec.name, device=args.device, batch_size=64, progress=False).embed_slide(slides[0])
print(f"{se.encoder} on {se.wsi_id}: features {tuple(se.features.shape)}")
