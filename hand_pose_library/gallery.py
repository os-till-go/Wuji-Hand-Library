"""Build a standalone, local-file-compatible index for the exported camera stills."""

import json
from pathlib import Path

from . import ARM_SIDES, ROOT, load_poses


def build(root):
    data = {side: load_poses(side, root) for side in ARM_SIDES}
    template = (ROOT / "gallery.template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    (root / "index.html").write_text(template.replace("/*POSES*/", payload), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
