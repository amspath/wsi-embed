"""The `wsi-embed` command line entry point."""

from wsi_embed import __version__


def main() -> None:
    print(f"wsi-embed {__version__}")
