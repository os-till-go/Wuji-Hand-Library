"""Export real camera frames by presentation order, including across MP4 joins."""

import argparse
from collections import defaultdict
from pathlib import Path

import av

from . import ARM_SIDES, load_poses


def export_frames(path, targets):
    # Concatenated episodes can have timestamp gaps. Seeking to frame / fps
    # would drift. Resolve each zero-based presentation index to its real PTS.
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        pts = sorted(p.pts for p in video.demux(stream) if p.pts is not None)
        if len(pts) != stream.frames or len(set(pts)) != len(pts):
            raise ValueError(f"Cannot verify presentation order: {path}")
        for index, names in sorted(targets.items()):
            target = pts[index]
            video.seek(target, stream=stream)
            frame = next((f for f in video.decode(stream) if f.pts >= target), None)
            if frame is None or frame.pts != target:
                raise ValueError(f"Frame missing: {path}/{index}")
            image = frame.to_image()
            image.thumbnail((800, 600))
            for name in names:
                image.save(name, quality=88)


def previews(data, output):
    directory = output / "previews"
    directory.mkdir(exist_ok=True)
    files = defaultdict(lambda: defaultdict(list))
    for side in ARM_SIDES:
        for name, pose in load_poses(side, output).items():
            for camera, video in pose["videos"].items():
                path = data / pose["dataset"] / video["path"]
                files[path][video["frame"]].append(directory / f"{side}_{name}_{camera}.jpg")
    for path, targets in files.items():
        export_frames(path, targets)
    print(f"Extracted previews from {len(files)} video files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    previews(args.data, args.output)
