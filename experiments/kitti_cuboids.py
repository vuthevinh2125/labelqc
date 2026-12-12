"""Experiment: 3D cuboid checks on real KITTI frames, clean and with injected errors.

Uses the three KITTI object-detection training frames (camera image, lidar
scan, calibration, labels) bundled in https://github.com/kuixu/kitti_object_vis
(data/object/training). KITTI is licensed CC BY-NC-SA 3.0.

1. Runs every check on the original human labels.
2. Injects three typical labeling mistakes into copies of those labels and
   checks that each one is flagged:
     - a car cuboid shifted 2 m sideways (box no longer on the car)
     - a pedestrian height typed as 18.9 instead of 1.89 (unit/typo)
     - a truck cuboid lifted 1 m off the road

Usage:
    python experiments/kitti_cuboids.py path/to/kitti_object_vis/data/object/training --out experiments/results_kitti
"""
import argparse
import copy
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelqc.cuboid import check_frame, load_calib, load_labels, load_velodyne, summarize  # noqa: E402


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def run(root, frames, inject=None):
    issues, stats = [], []
    for fid in frames:
        objs = load_labels(os.path.join(root, "label_2", fid + ".txt"))
        if inject:
            objs = inject(fid, copy.deepcopy(objs))
        calib = load_calib(os.path.join(root, "calib", fid + ".txt"))
        pts = load_velodyne(os.path.join(root, "velodyne", fid + ".bin"))
        size = png_size(os.path.join(root, "image_2", fid + ".png"))
        iss, st = check_frame(objs, calib, pts, size)
        issues += [dict(i, frame=fid) for i in iss]
        stats += [dict(s, frame=fid) for s in st]
    return issues, stats


def inject(fid, objs):
    for o in objs:
        if fid == "000002" and o["type"] == "Car":
            o["xyz"][0] += 2.0
            o["injected"] = "shifted 2 m"
        if fid == "000000" and o["type"] == "Pedestrian":
            o["hwl"][0] = 18.9
            o["injected"] = "height 18.9"
        if fid == "000001" and o["type"] == "Truck":
            o["xyz"][1] -= 1.0
            o["injected"] = "lifted 1 m"
    return objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="experiments/results_kitti")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frames = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(args.root, "label_2")))

    clean_issues, clean_stats = run(args.root, frames)
    inj_issues, _ = run(args.root, frames, inject)
    result = {"frames": frames, "clean": {"issues": clean_issues, "stats": clean_stats,
                                          "summary": summarize(clean_issues)},
              "injected": {"issues": inj_issues, "summary": summarize(inj_issues)}}
    with open(os.path.join(args.out, "kitti_check.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)

    lines = ["# 3D cuboid checks on real KITTI frames", "",
             f"Frames: {', '.join(frames)}; objects (DontCare excluded): {len(clean_stats)}", "",
             "## Original human labels: per-object measurements", "",
             "| frame | class | distance (m) | lidar points inside | IoU projected vs 2D box | bottom vs ground (m) |",
             "|---|---|---|---|---|---|"]
    for s in clean_stats:
        lines.append(f"| {s['frame']} | {s['class']} | {s['distance_m']} | {s.get('lidar_points')} | "
                     f"{s.get('iou_2d_3d')} | {s.get('ground_offset_m')} |")
    lines += ["", "Issues on original labels:", ""]
    lines += [f"- {i['frame']} {i['class']}: {i['type']} ({i['detail']})" for i in clean_issues] or ["- none"]
    lines += ["", "## With injected errors", "", "| frame | class | flagged as | detail |", "|---|---|---|---|"]
    clean_keys = {(i["frame"], i["object"], i["type"]) for i in clean_issues}
    for i in inj_issues:
        if (i["frame"], i["object"], i["type"]) not in clean_keys:
            lines.append(f"| {i['frame']} | {i['class']} | {i['type']} | {i['detail']} |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "kitti_check.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
