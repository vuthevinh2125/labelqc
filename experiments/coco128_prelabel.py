"""Experiment: human labels vs model pre-labels on COCO128.

COCO128 is the first 128 images of COCO train2017 with the original human
labels, converted to YOLO format by Ultralytics:
https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip

Steps:
1. Convert the human labels to COCO JSON and run `check` on them.
2. Pre-label the same images with YOLO11n (pretrained on COCO), as a
   model-assisted labeling tool would, and compare against the human labels
   with `agree` at several confidence thresholds.

Note: YOLO11n was trained on COCO train2017, which contains these images,
so its agreement here is optimistic compared with truly new images.

Usage:
    pip install ultralytics
    python experiments/coco128_prelabel.py /path/to/coco128 --out experiments/results
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelqc.agreement import compare  # noqa: E402
from labelqc.checks import run_checks  # noqa: E402
from labelqc.coco import CocoDataset  # noqa: E402
from labelqc.report import agreement_markdown, checks_markdown  # noqa: E402
from labelqc.yolo import yolo_to_coco  # noqa: E402


def predict(images_dir, gold, weights, min_conf):
    from ultralytics import YOLO

    model = YOLO(weights)
    anns, aid = [], 1
    for img in gold["images"]:
        res = model.predict(os.path.join(images_dir, img["file_name"]),
                            conf=min_conf, verbose=False)[0]
        for xyxy, cls, conf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(),
                                   res.boxes.conf.tolist()):
            x1, y1, x2, y2 = xyxy
            anns.append({"id": aid, "image_id": img["id"], "category_id": int(cls),
                         "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                         "score": round(conf, 4)})
            aid += 1
    return {"images": gold["images"], "annotations": anns, "categories": gold["categories"]}, model.names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coco128_dir")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--out", default="experiments/results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    images_dir = os.path.join(args.coco128_dir, "images", "train2017")
    labels_dir = os.path.join(args.coco128_dir, "labels", "train2017")

    from ultralytics import YOLO
    names = [YOLO(args.weights).names[i] for i in range(80)]
    gold = yolo_to_coco(images_dir, labels_dir, names)

    # 1. checks on the human labels
    chk = run_checks(CocoDataset(gold))
    with open(os.path.join(args.out, "human_labels_check.md"), "w", encoding="utf-8") as f:
        f.write(checks_markdown(chk, "COCO128 human labels"))
    with open(os.path.join(args.out, "human_labels_check.json"), "w", encoding="utf-8") as f:
        json.dump(chk, f, indent=1)

    # 2. pre-labels vs human labels
    pred, _ = predict(images_dir, gold, args.weights, min_conf=0.05)
    gold_ds = CocoDataset(gold)
    rows = []
    for t in [0.1, 0.25, 0.4, 0.5, 0.6, 0.7]:
        kept = dict(pred, annotations=[a for a in pred["annotations"] if a["score"] >= t])
        res = compare(gold_ds, CocoDataset(kept), iou_threshold=0.5)
        rows.append({"conf": t, **res["summary"]})
        if t == 0.25:
            with open(os.path.join(args.out, "human_vs_yolo11n_conf025.md"), "w", encoding="utf-8") as f:
                f.write(agreement_markdown(res, "human labels", "YOLO11n pre-labels (conf>=0.25)"))
    # recall by object size at conf >= 0.25 (COCO size buckets: small < 32², medium < 96²)
    from labelqc.geometry import greedy_match
    kept = CocoDataset(dict(pred, annotations=[a for a in pred["annotations"] if a["score"] >= 0.25]))
    buckets = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
    for image_id, hum in gold_ds.by_image.items():
        mod = kept.by_image.get(image_id, [])
        matches, _, _ = greedy_match([a["bbox"] for a in hum], [b["bbox"] for b in mod], 0.5)
        hit = {i for i, j, _ in matches if hum[i]["category_id"] == mod[j]["category_id"]}
        for i, a in enumerate(hum):
            area = a["bbox"][2] * a["bbox"][3]
            k = "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"
            buckets[k][0] += 1
            buckets[k][1] += i in hit
    size_lines = ["| size | human boxes | found by pre-labels | recall |", "|---|---|---|---|"]
    for k, (n, h) in buckets.items():
        size_lines.append(f"| {k} | {n} | {h} | {h / n:.3f} |")
    with open(os.path.join(args.out, "recall_by_size_conf025.md"), "w", encoding="utf-8") as f:
        f.write("# Recall by object size, YOLO11n conf ≥ 0.25\n\n" + "\n".join(size_lines) + "\n")
    print("\n".join(size_lines))

    with open(os.path.join(args.out, "threshold_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)

    lines = ["| conf ≥ | human boxes | pre-label boxes | agreed | precision | recall | F1 | mean IoU |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['conf']} | {r['boxes_a']} | {r['boxes_b']} | {r['agreed']} | "
                     f"{r['precision_b_vs_a']} | {r['recall_b_vs_a']} | {r['f1_agreement']} | {r['mean_iou_agreed']} |")
    table = "\n".join(lines)
    with open(os.path.join(args.out, "threshold_sweep.md"), "w", encoding="utf-8") as f:
        f.write("# YOLO11n pre-labels vs COCO128 human labels (IoU ≥ 0.5, class must match)\n\n" + table + "\n")
    print(table)
    print(json.dumps(chk["summary"]["issues_by_type"]))


if __name__ == "__main__":
    main()
