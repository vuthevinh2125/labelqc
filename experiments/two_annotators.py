"""Compare two human annotators with each other and with the COCO reference.

Takes the COCO exports from Label Studio (or CVAT). Images are matched by
file name, so it does not matter that each export numbers images differently.

Usage:
    python experiments/two_annotators.py labeling_pack/coco_reference.json A.json B.json --out experiments/results_two
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelqc.agreement import compare  # noqa: E402
from labelqc.checks import run_checks  # noqa: E402
from labelqc.coco import CocoDataset, align_to  # noqa: E402
from labelqc.report import agreement_markdown, checks_markdown  # noqa: E402

CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("annotator_a")
    ap.add_argument("annotator_b")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default="experiments/results_two")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ref = CocoDataset.load(args.reference)
    a = align_to(ref, CocoDataset.load(args.annotator_a), CLASSES)
    b = align_to(ref, CocoDataset.load(args.annotator_b), CLASSES)
    for name, ds in [("A", a), ("B", b)]:
        missing = len(ref.images) - len(ds.images)
        if missing:
            print(f"warning: annotator {name} export is missing {missing} of {len(ref.images)} images")

    rows = []
    for label, x, y, fname in [("A vs B", a, b, "a_vs_b"),
                               ("COCO vs A", ref, a, "coco_vs_a"),
                               ("COCO vs B", ref, b, "coco_vs_b")]:
        res = compare(x, y, args.iou)
        with open(os.path.join(args.out, fname + ".md"), "w", encoding="utf-8") as f:
            f.write(agreement_markdown(res, label.split(" vs ")[0], label.split(" vs ")[1]))
        s = res["summary"]
        rows.append(f"| {label} | {s['boxes_a']} | {s['boxes_b']} | {s['agreed']} | {s['class_mismatch']} | "
                    f"{s['f1_agreement']} | {s['mean_iou_agreed']} |")
    for name, ds in [("a", a), ("b", b)]:
        res = run_checks(ds)
        with open(os.path.join(args.out, f"check_{name}.md"), "w", encoding="utf-8") as f:
            f.write(checks_markdown(res, f"annotator {name.upper()}"))

    table = ("| comparison | boxes (1st) | boxes (2nd) | agreed | class mismatch | F1 | mean IoU |\n"
             "|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# Two annotators (IoU ≥ {args.iou}, class must match)\n\n{table}\n")
    print(table)


if __name__ == "__main__":
    main()
