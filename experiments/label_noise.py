"""Experiment: how much do label errors hurt a model, and how many does labelqc find?

Dataset: Ultralytics medical-pills (395 train / 112 val images, one class "pill").
The validation labels are never touched, so every model is scored on clean labels.

1. Impact. Make noisy copies of the training labels with a fixed seed:
     drop20 / drop40: 20% / 40% of boxes deleted (missing labels)
     shift30:         30% of boxes moved by 30% of their size and resized by up to ±20%
   Fine-tune YOLO11n (COCO weights) on clean and on each noisy copy; score on val.
   The clean labels are also trained with a second seed, to show how much mAP moves
   between runs with nothing changed.
2. Detection with known answers. For drop20 and shift30, 2-fold cross-validation
   (train on one half, predict the other) and labelqc's `find_suspects`.
   Because the injected errors are known, precision and recall are exact:
     drop20:  a missing_label flag is correct if it overlaps a deleted box (IoU >= 0.5)
     shift30: a loose_box / spurious_label flag is correct if it is on a moved box
   Also reported for the top-k flags, as a reviewer would work down the list.
3. Repair. On drop20, a simulated reviewer goes through the missing_label flags and
   accepts only the correct ones (adding the model's box); the model is retrained.

Usage:
    pip install ultralytics
    python experiments/label_noise.py path/to/medical-pills --out experiments/results_noise
"""
import argparse
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelqc.coco import CocoDataset  # noqa: E402
from labelqc.geometry import iou  # noqa: E402
from labelqc.suspects import find_suspects  # noqa: E402
from labelqc.yolo import image_size  # noqa: E402

EPOCHS, IMGSZ = 15, 320


def read_labels(root):
    """{file: (w, h, [[x, y, w, h] in px, ...])} for the train split."""
    out = {}
    idir = os.path.join(root, "images", "train")
    for f in sorted(os.listdir(idir)):
        W, H = image_size(os.path.join(idir, f))
        boxes = []
        txt = os.path.join(root, "labels", "train", os.path.splitext(f)[0] + ".txt")
        if os.path.exists(txt):
            for line in open(txt):
                v = line.split()
                if len(v) >= 5:
                    xc, yc, bw, bh = (float(t) for t in v[1:5])
                    boxes.append([(xc - bw / 2) * W, (yc - bh / 2) * H, bw * W, bh * H])
        out[f] = (W, H, boxes)
    return out


def make_noisy(labels, kind, seed=0):
    """Returns (noisy labels, list of injected errors)."""
    rng = random.Random(seed)
    noisy, injected = {}, []
    for f, (W, H, boxes) in labels.items():
        nb = []
        for k, b in enumerate(boxes):
            if kind.startswith("drop") and rng.random() < int(kind[4:]) / 100:
                injected.append({"file": f, "box": b, "kind": "deleted"})
                continue
            if kind == "shift30" and rng.random() < 0.30:
                x, y, w, h = b
                dx, dy = rng.choice([-1, 1]) * 0.3 * w, rng.choice([-1, 1]) * 0.3 * h
                sw, sh = rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)
                nw, nh = w * sw, h * sh
                cx, cy = x + w / 2 + dx, y + h / 2 + dy
                nbx = [max(0.0, cx - nw / 2), max(0.0, cy - nh / 2)]
                nbx += [min(W, cx + nw / 2) - nbx[0], min(H, cy + nh / 2) - nbx[1]]
                injected.append({"file": f, "box": b, "moved_to": nbx, "kind": "moved"})
                nb.append(nbx)
                continue
            nb.append(b)
        noisy[f] = (W, H, nb)
    return noisy, injected


def write_split(root, labels, files, d):
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    for f in files:
        W, H, boxes = labels[f]
        os.link(os.path.join(root, "images", "train", f), os.path.join(d, "images", f))
        with open(os.path.join(d, "labels", os.path.splitext(f)[0] + ".txt"), "w") as fh:
            for x, y, w, h in boxes:
                fh.write(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")


def train(root, labels, files, work, tag, weights, seed=0):
    from ultralytics import YOLO

    d = os.path.join(work, tag)
    write_split(root, labels, files, d)
    yaml = os.path.join(work, tag + ".yaml")
    with open(yaml, "w") as fh:
        fh.write(f"path: {os.path.abspath(root)}\ntrain: {d}/images\nval: images/val\nnames:\n  0: pill\n")
    t0 = time.time()
    model = YOLO(weights)
    model.train(data=yaml, epochs=EPOCHS, imgsz=IMGSZ, batch=8, workers=0, seed=seed, deterministic=True,
                val=False, plots=False, verbose=False, project=work, name="run_" + tag, exist_ok=True, amp=False)
    m = model.val(data=yaml, imgsz=IMGSZ, batch=8, workers=0, verbose=False, plots=False)
    return model, {"map50": round(m.box.map50, 4), "map50_95": round(m.box.map, 4),
                   "boxes": sum(len(labels[f][2]) for f in files), "minutes": round((time.time() - t0) / 60, 1)}


def to_coco(labels, files, predict_with=None, root=None):
    images, anns, aid = [], [], 1
    for i, f in enumerate(files, start=1):
        W, H, boxes = labels[f]
        images.append({"id": i, "file_name": f, "width": W, "height": H})
        if predict_with is None:
            for b in boxes:
                anns.append({"id": aid, "image_id": i, "category_id": 0, "bbox": b})
                aid += 1
        else:
            res = predict_with.predict(os.path.join(root, "images", "train", f), conf=0.05, imgsz=IMGSZ, verbose=False)[0]
            for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                anns.append({"id": aid, "image_id": i, "category_id": 0, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": c})
                aid += 1
    return {"images": images, "annotations": anns, "categories": [{"id": 0, "name": "pill"}]}


def cross_val_suspects(root, labels, work, tag, weights):
    files = sorted(labels)
    random.Random(1).shuffle(files)
    halves = [files[: len(files) // 2], files[len(files) // 2:]]
    out = []
    for k in range(2):
        model, _ = train(root, labels, halves[1 - k], work, f"{tag}_cv{k}", weights)
        human = to_coco(labels, halves[k])
        pred = to_coco(labels, halves[k], predict_with=model, root=root)
        names = {i["id"]: i["file_name"] for i in human["images"]}
        out += [dict(s, file=names[s["image_id"]]) for s in find_suspects(CocoDataset(human), CocoDataset(pred))]
    out.sort(key=lambda s: -s["score"])
    return out


def score_flags(flags, injected, kinds, match):
    """Precision/recall of flags of the given kinds against injected errors."""
    fl = [s for s in flags if s["type"] in kinds]
    by_file = {}
    for e in injected:
        by_file.setdefault(e["file"], []).append(e)
    hit_err, correct = set(), []
    for s in fl:  # one flag per injected error: a second flag on the same error counts as wrong
        ok = False
        for k, e in enumerate(by_file.get(s["file"], [])):
            if (s["file"], k) not in hit_err and match(s, e):
                ok = True
                hit_err.add((s["file"], k))
                break
        correct.append(ok)
    res = {"flags": len(fl), "correct": sum(correct), "errors": len(injected), "errors_found": len(hit_err),
           "precision": round(sum(correct) / len(fl), 3) if fl else None,
           "recall": round(len(hit_err) / len(injected), 3) if injected else None, "top_k": {}}
    for k in (25, 50, 100, 200):
        if len(fl) >= k:
            res["top_k"][k] = round(sum(correct[:k]) / k, 3)
    return res, fl, correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--out", default="experiments/results_noise")
    ap.add_argument("--epochs", type=int, default=15, help="lower only for a quick smoke test")
    args = ap.parse_args()
    global EPOCHS
    EPOCHS = args.epochs
    os.makedirs(args.out, exist_ok=True)
    work = os.path.abspath(os.path.join(args.out, "_work"))
    log = os.path.join(args.out, "log.jsonl")

    def record(row):
        with open(log, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(row, flush=True)

    clean = read_labels(args.root)
    files = sorted(clean)
    noisy = {k: make_noisy(clean, k) for k in ("drop20", "drop40", "shift30")}

    # 1. impact
    for name, labels in [("clean", clean)] + [(k, v[0]) for k, v in noisy.items()]:
        _, m = train(args.root, labels, files, work, name, args.weights)
        record({"step": "impact", "labels": name, **m,
                "injected": len(noisy[name][1]) if name in noisy else 0})

    # run-to-run spread: the same clean labels with another training seed
    _, m = train(args.root, clean, files, work, "clean_seed1", args.weights, seed=1)
    record({"step": "seed_check", "labels": "clean", "seed": 1, "map50": m["map50"], "map50_95": m["map50_95"]})

    # 2. detection with known answers
    drop_labels, drop_inj = noisy["drop20"]
    sus = cross_val_suspects(args.root, drop_labels, work, "drop20", args.weights)
    det, fl, correct = score_flags(sus, drop_inj, {"missing_label"}, lambda s, e: iou(s["bbox"], e["box"]) >= 0.5)
    record({"step": "detect", "labels": "drop20", **det})

    shift_labels, shift_inj = noisy["shift30"]
    sus_s = cross_val_suspects(args.root, shift_labels, work, "shift30", args.weights)
    det_s, _, _ = score_flags(sus_s, shift_inj, {"loose_box", "spurious_label"},
                              lambda s, e: iou(s["bbox"], e["moved_to"]) >= 0.95)
    record({"step": "detect", "labels": "shift30", **det_s})

    # 3. repair: accept the correct missing_label flags, add the model's box, retrain
    repaired = {f: (W, H, list(b)) for f, (W, H, b) in drop_labels.items()}
    for s, ok in zip(fl, correct):
        if ok:
            repaired[s["file"]][2].append(s["bbox"])
    _, m = train(args.root, repaired, files, work, "drop20_repaired", args.weights)
    record({"step": "repair", "labels": "drop20_repaired", **m, "flags_reviewed": len(fl), "boxes_added": sum(correct)})

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
