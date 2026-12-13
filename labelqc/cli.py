"""Command-line entry point.

    python -m labelqc check annotations.json [--out report]
    python -m labelqc agree annotator_a.json annotator_b.json [--iou 0.5] [--out report]
"""
import argparse
import json
import sys

from .agreement import compare
from .checks import run_checks
from .coco import CocoDataset
from .report import agreement_markdown, checks_markdown


def _write(out, result, markdown):
    if out:
        with open(out + ".json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        with open(out + ".md", "w", encoding="utf-8") as f:
            f.write(markdown)
        print(f"Wrote {out}.md and {out}.json")
    else:
        sys.stdout.write(markdown)


def _cuboids(root):
    import os
    import struct
    from .cuboid import check_frame, load_calib, load_labels, load_velodyne, summarize
    issues = []
    for name in sorted(os.listdir(os.path.join(root, "label_2"))):
        fid = os.path.splitext(name)[0]
        objs = load_labels(os.path.join(root, "label_2", name))
        calib = load_calib(os.path.join(root, "calib", fid + ".txt"))
        velo = os.path.join(root, "velodyne", fid + ".bin")
        img = os.path.join(root, "image_2", fid + ".png")
        size = None
        if os.path.exists(img):
            with open(img, "rb") as f:
                size = struct.unpack(">II", f.read(24)[16:24])
        iss, _ = check_frame(objs, calib, load_velodyne(velo) if os.path.exists(velo) else None, size)
        issues += [dict(i, frame=fid) for i in iss]
    res = {"summary": summarize(issues), "issues": issues}
    md = ["# Cuboid QC report", "", "| Frame | Class | Type | Detail |", "|---|---|---|---|"]
    md += [f"| {i['frame']} | {i['class']} | {i['type']} | {i['detail']} |" for i in issues] or ["| - | - | none | |"]
    return res, "\n".join(md) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="labelqc", description="Quality checks for COCO bounding-box labels")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="find label errors in one file")
    c.add_argument("file")
    c.add_argument("--min-box-side", type=float, default=4)
    c.add_argument("--duplicate-iou", type=float, default=0.9)
    c.add_argument("--out", help="output prefix (writes .md and .json)")
    c.add_argument("--images", help="image folder; with --viz, draws flagged boxes")
    c.add_argument("--viz", help="folder for images with flagged boxes drawn (needs opencv)")

    a = sub.add_parser("agree", help="compare two annotators, or an annotator against a gold set")
    a.add_argument("file_a")
    a.add_argument("file_b")
    a.add_argument("--iou", type=float, default=0.5)
    a.add_argument("--out")

    u = sub.add_parser("suspects", help="rank likely label errors using model predictions")
    u.add_argument("labels", help="human labels (COCO JSON)")
    u.add_argument("predictions", help="model predictions (COCO JSON, annotations with 'score')")
    u.add_argument("--out")

    g = sub.add_parser("polygons", help="check YOLO-seg polygon labels")
    g.add_argument("images_dir")
    g.add_argument("labels_dir")
    g.add_argument("--names", required=True, help="text file with one class name per line")
    g.add_argument("--no-split", action="store_true", help="don't split multi-piece polygons at bridges")
    g.add_argument("--out")

    t = sub.add_parser("tracks", help="check tracking labels (MOT-style CSV)")
    t.add_argument("file")
    t.add_argument("--min-track-len", type=int, default=5)
    t.add_argument("--size", help="frame size WxH, e.g. 640x480: also flags tracks that start or end mid-image")
    t.add_argument("--out")

    k = sub.add_parser("cuboids", help="check KITTI 3D cuboid labels (needs numpy)")
    k.add_argument("root", help="folder with label_2/, calib/ and optionally velodyne/, image_2/")
    k.add_argument("--out")

    v = sub.add_parser("convert", help="convert YOLO .txt labels to a COCO JSON file")
    v.add_argument("images_dir")
    v.add_argument("labels_dir")
    v.add_argument("--names", required=True, help="text file with one class name per line, in class-id order")
    v.add_argument("--out", required=True, help="output COCO JSON path")

    args = p.parse_args(argv)
    if args.cmd == "convert":
        from .yolo import yolo_to_coco
        with open(args.names, encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
        data = yolo_to_coco(args.images_dir, args.labels_dir, names)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        print(f"Wrote {args.out}: {len(data['images'])} images, {len(data['annotations'])} boxes")
        return 0
    if args.cmd == "suspects":
        from .coco import align_to
        from .suspects import find_suspects
        human = CocoDataset.load(args.labels)
        sus = find_suspects(human, align_to(human, CocoDataset.load(args.predictions)))
        md = ["# Likely label errors (highest score first)", "", "| # | Type | Image | Class | Score | bbox |",
              "|---|---|---|---|---|---|"]
        md += [f"| {k} | {x['type']} | {x['image_id']} | {x['class']} | {x['score']} | "
               f"{[round(v) for v in x['bbox']]} |" for k, x in enumerate(sus[:100], 1)]
        _write(args.out, {"suspects": sus}, "\n".join(md) + "\n")
        return 0
    if args.cmd == "polygons":
        from .polygon import check_images, load_yolo_seg
        with open(args.names, encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
        res = check_images(load_yolo_seg(args.images_dir, args.labels_dir, names), {"split_bridges": not args.no_split})
        sm = res["summary"]
        md = ["# Polygon QC report", "", f"- Polygons: **{sm['polygons']}** ({sm['multi_piece_polygons']} in several pieces)",
              f"- Issues: **{sm['issues']}** on **{sm['polygons_with_issues']}** polygons", "",
              "| File | Polygon | Class | Type | Detail |", "|---|---|---|---|---|"]
        md += [f"| {i['file']} | {i['polygon']} | {i['class']} | {i['type']} | {i['detail']} |" for i in res["issues"]]
        _write(args.out, res, "\n".join(md) + "\n")
        return 0
    if args.cmd == "tracks":
        from .tracking import check_tracks, load_mot, tracks_markdown
        cfg = {"min_track_len": args.min_track_len}
        if args.size:
            cfg["frame_size"] = tuple(int(v) for v in args.size.lower().split("x"))
        res = check_tracks(load_mot(args.file), cfg)
        _write(args.out, res, tracks_markdown(res, args.file))
        return 0
    if args.cmd == "cuboids":
        _write(args.out, *_cuboids(args.root))
        return 0
    if args.cmd == "check":
        ds = CocoDataset.load(args.file)
        res = run_checks(ds, {"min_box_side": args.min_box_side, "duplicate_iou": args.duplicate_iou})
        _write(args.out, res, checks_markdown(res, args.file))
        if args.viz:
            from .viz import draw_check_issues
            paths = draw_check_issues(ds, res, args.images or ".", args.viz)
            print(f"Drew {len(paths)} flagged boxes in {args.viz}")
    else:
        res = compare(CocoDataset.load(args.file_a), CocoDataset.load(args.file_b), args.iou)
        _write(args.out, res, agreement_markdown(res, args.file_a, args.file_b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
