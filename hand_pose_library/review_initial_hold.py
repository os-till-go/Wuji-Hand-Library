"""Replay the recorded 14:23 right-hand hold against the morning controls and later views."""
import json

import cv2
import numpy as np

from tools.wuji_enable_review import ROOT, RUN, POST, Tracker, VIEWS


def gaps(view, trackers, files):
    medians = []
    for path in files:
        with np.load(path) as data:
            crops = data[view + "_crop"]
            if not len(crops) or not np.all(np.diff(data[view + "_host_ns"]) > 0):
                raise ValueError(f"Check {view} frames at {path}")
            points = [[tracker.measure(frame)[0][0] for tracker in trackers] for frame in crops]
        distances = np.linalg.norm(np.diff(points, axis=1), axis=2)
        medians.append(np.median(distances, axis=0))
    return np.median(medians, axis=0)


def static_windows(folder):
    files = sorted(folder.glob("static*.npz"))
    if len(files) != 10:
        raise ValueError(f"Incomplete static recording at {folder}")
    return files


def main():
    cv2.setNumThreads(1)
    recordings = ROOT / "runs"
    check = recordings / "wuji-j2-20261230-143854/check.npz"
    passive = static_windows(recordings / "wuji-j2-20261230-144142")
    entry, first = map(json.loads, (RUN / "trace.jsonl").read_text().splitlines())
    target = np.asarray(entry["target"])
    np.testing.assert_array_equal(target, first["target_rad"])
    print("Morning align step 0 sample 1: session, max absolute error, ring J2 error (rad)")
    for path in sorted(recordings.glob("real-grasp-20261230T0[0-3]*/hold-open.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows:
            continue
        row, = (r for r in rows if (r["segment"], r["step"], r["sample"]) == ("align", 0, 1))
        error = np.subtract(row["actual_rad"], row["target_rad"])
        print(path.parent.name, round(abs(error).max(), 5), round(error[3, 1], 5))
    readings = []
    for path in passive:
        with np.load(path) as data:
            readings.extend(data["q"][:, 3, 1])
    print("14:41 ring J2, sample count and median minus hold target (rad):",
          len(readings), round(np.median(readings) - target[3, 1], 5))
    for view, (rect, seeds, _, _) in VIEWS.items():
        x, y, u, v = rect
        image = cv2.imread(str(RUN / f"{view}.png"))[y:v, x:u]
        trackers = []
        for i in range(len(seeds)):
            # Match all three features with the index search width, as in wuji_enable_review.
            tracker = Tracker(view, image)
            tracker.points = tracker.points[i:i+1]
            trackers.append(tracker)
        print(view, "index–middle and middle–ring gap medians (px)")
        for label, paths in (("pre-enable", [RUN / "check-final.npz"]), ("14:25", static_windows(POST)),
                             ("14:38", [check]), ("14:41", passive)):
            print(label, np.round(gaps(view, trackers, paths), 3))


if __name__ == "__main__":
    main()
