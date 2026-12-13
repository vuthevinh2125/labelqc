"""Experiment: polygon (segmentation) checks on real COCO labels.

COCO128-seg = the first 128 COCO train2017 images with the original human polygons,
converted to YOLO-seg by Ultralytics:
https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip

Runs the checks twice: treating each polygon as one outline, and splitting it at
"bridges" first (objects in several pieces are joined by zero-width connecting lines
in the conversion). Writes both summaries, the issue list, and a sheet of every
flagged polygon for review by eye.

Usage:
    python experiments/check_polygons.py path/to/coco128-seg --out experiments/results_polygons
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labelqc.polygon import check_images, load_yolo_seg, self_intersections, spikes, split_parts  # noqa: E402
from make_labeling_pack import COCO80  # noqa: E402


def sheet(issues, images, root, path, cols=5, tile=280):
    import cv2
    import numpy as np

    flagged = []
    for i in issues:
        if (i["file"], i["polygon"]) not in [(f, k) for f, k, _ in flagged]:
            flagged.append((i["file"], i["polygon"], i["type"]))
    tiles = []
    for n, (f, k, t) in enumerate(flagged, 1):
        im = cv2.imread(os.path.join(root, "images", "train2017", f))
        cls, pts = images[f]["polygons"][k]
        for q in split_parts(pts):
            P = np.array(q, np.int32)
            ov = im.copy()
            cv2.fillPoly(ov, [P], (0, 200, 255))
            im = cv2.addWeighted(ov, 0.35, im, 0.65, 0)
            cv2.polylines(im, [P], True, (0, 0, 255), 1, cv2.LINE_AA)
            for a, b in self_intersections(q, 50):
                for e in (a, b):
                    p1, p2 = q[e], q[(e + 1) % len(q)]
                    cv2.line(im, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (255, 0, 255), 2)
            for s in spikes(q, 10, 8):
                cv2.circle(im, (int(q[s][0]), int(q[s][1])), 6, (255, 255, 0), 2)
        x, y, w, h = cv2.boundingRect(np.array(pts, np.int32))
        pad = max(30, max(w, h) // 3)
        crop = im[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        s = tile / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST if s > 2 else cv2.INTER_AREA)
        c = np.full((tile + 26, tile, 3), 24, np.uint8)
        c[26:26 + crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(c, f"#{n} {t} {cls}", (4, 18), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(c)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 24))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    return flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="experiments/results_polygons")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    images = {i["file"]: i for i in load_yolo_seg(os.path.join(args.root, "images", "train2017"),
                                                  os.path.join(args.root, "labels", "train2017"), COCO80)}
    whole = check_images(images.values(), {"split_bridges": False})
    split = check_images(images.values())
    flagged = sheet(split["issues"], images, args.root, os.path.join(args.out, "flagged_polygons.jpg"))
    with open(os.path.join(args.out, "polygon_check.json"), "w") as f:
        json.dump({"without_splitting": whole["summary"], "with_splitting": split["summary"],
                   "issues": split["issues"], "sheet_order": flagged}, f, indent=1)
    print(json.dumps({"without_splitting": whole["summary"], "with_splitting": split["summary"]}, indent=1))


if __name__ == "__main__":
    main()
