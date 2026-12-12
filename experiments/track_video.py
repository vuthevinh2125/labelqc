"""Experiment: QC of automatically generated tracks on a real video.

Auto-tracking is a common way to pre-label video: a detector plus a tracker
gives boxes with track ids, and people fix the mistakes. This script tracks
people in OpenCV's sample street video (vtest.avi, 795 frames) with YOLO11n +
ByteTrack, saves the tracks in MOT format, and runs labelqc's tracking checks
to show which tracks a reviewer should look at first.

Video: https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi

Usage:
    pip install ultralytics
    python experiments/track_video.py vtest.avi --out experiments/results_tracking
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelqc.tracking import check_tracks, tracks_markdown, write_mot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--out", default="experiments/results_tracking")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(args.weights)
    rows = []
    for frame, res in enumerate(model.track(args.video, classes=[0], conf=args.conf, tracker="bytetrack.yaml",
                                            stream=True, verbose=False), start=1):
        if res.boxes.id is None:
            continue
        for (x1, y1, x2, y2), tid, c in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist(),
                                            res.boxes.conf.tolist()):
            rows.append({"frame": frame, "id": tid, "bbox": [x1, y1, x2 - x1, y2 - y1], "conf": c, "cls": "person"})
    write_mot(rows, os.path.join(args.out, "tracks_mot.csv"))

    res = check_tracks(rows)
    with open(os.path.join(args.out, "tracking_check.md"), "w", encoding="utf-8") as f:
        f.write(tracks_markdown(res, os.path.basename(args.video) + " (YOLO11n + ByteTrack)"))
    with open(os.path.join(args.out, "tracking_check.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
