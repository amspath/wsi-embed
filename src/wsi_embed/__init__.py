"""wsi-embed: patch whole slide images and embed the patches with pathology foundation models."""

from importlib.metadata import PackageNotFoundError, version

from wsi_embed.encoders.registry import list_encoders, load_encoder, register_encoder
from wsi_embed.encoders.spec import Encoder, EncoderSpec, check_encoder, wrap
from wsi_embed.engine.embedder import Embedder, SlideEmbedding
from wsi_embed.io.dataset import FeatureDataset

try:
    __version__ = version("wsi-embed")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "Embedder",
    "Encoder",
    "EncoderSpec",
    "FeatureDataset",
    "SlideEmbedding",
    "check_encoder",
    "list_encoders",
    "load_encoder",
    "register_encoder",
    "wrap",
]
