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


def main(argv=None):
    p = argparse.ArgumentParser(prog="labelqc", description="Quality checks for COCO bounding-box labels")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="find label errors in one file")
    c.add_argument("file")
    c.add_argument("--min-box-side", type=float, default=4)
    c.add_argument("--duplicate-iou", type=float, default=0.9)
    c.add_argument("--out", help="output prefix (writes .md and .json)")

    a = sub.add_parser("agree", help="compare two annotators, or an annotator against a gold set")
    a.add_argument("file_a")
    a.add_argument("file_b")
    a.add_argument("--iou", type=float, default=0.5)
    a.add_argument("--out")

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
    if args.cmd == "check":
        ds = CocoDataset.load(args.file)
        res = run_checks(ds, {"min_box_side": args.min_box_side, "duplicate_iou": args.duplicate_iou})
        _write(args.out, res, checks_markdown(res, args.file))
    else:
        res = compare(CocoDataset.load(args.file_a), CocoDataset.load(args.file_b), args.iou)
        _write(args.out, res, agreement_markdown(res, args.file_a, args.file_b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
