"""The CLI entry point."""

import wsi_embed
from wsi_embed.cli import main


def test_main_prints_version(capsys):
    main()
    assert capsys.readouterr().out.strip() == f"wsi-embed {wsi_embed.__version__}"
