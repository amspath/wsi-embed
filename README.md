# wsi-embed

Patch whole slide images and embed the patches with pathology foundation models. Built on [wsi-patching](https://github.com/amspath/wsi-patching-pipeline).

```python
from wsi_embed import Embedder

se = Embedder("uni2-h").embed_slide("slide.svs")  # se.features (N, 1536), se.coords (N, 2)
```

```bash
wsi-embed run --slides "data/*.svs" --encoders uni2-h virchow2 --out features/
```

Work in progress. The docs live in [docs/](docs/index.md); build them with `uv run mkdocs serve`. Runnable scripts are in [examples/](examples/). Start with [docs/architecture.md](docs/architecture.md) for a short tour of the code. See [plan.md](plan.md) for the design and [steps.md](steps.md) for the build order.
