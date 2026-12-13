"""Active learning experiment: which images should people label first?

Dataset: Ultralytics medical-pills (395 train / 112 val images, one class
"pill"; pills are not a COCO class, so the pretrained model starts weak).

Each round, YOLO11n (COCO-pretrained) is fine-tuned on the labeled set and
scored on the full validation set. Then 16 more images are "sent to people
for labeling" (their existing labels are revealed), chosen either:
  - random: uniformly at random, or
  - uncertainty: images where the current model is least sure. Score per image
    is the mean of 1 - |2c - 1| over its detections (c = confidence ≥ 0.05),
    so confidences near 0.5 count most; an image with no detections scores 1.

Usage:
    pip install ultralytics
    python experiments/active_learning.py /path/to/medical-pills --out experiments/results_al
"""
import argparse
import json
import os
import random
import shutil
import time


def make_split(root, names, work, tag):
    d = os.path.join(work, tag)
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    for n in names:
        stem = os.path.splitext(n)[0]
        os.link(os.path.join(root, "images", "train", n), os.path.join(d, "images", n))
        lbl = os.path.join(root, "labels", "train", stem + ".txt")
        if os.path.exists(lbl):
            os.link(lbl, os.path.join(d, "labels", stem + ".txt"))
    yaml = os.path.join(work, tag + ".yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {os.path.abspath(root)}\ntrain: {os.path.abspath(d)}/images\n"
                f"val: images/val\nnames:\n  0: pill\n")
    return yaml


def uncertainty(model, root, names, imgsz):
    scores = {}
    for n in names:  # one image per call: a list of paths is run as one batch
        res = model.predict(os.path.join(root, "images", "train", n), conf=0.05, imgsz=imgsz, verbose=False)[0]
        c = res.boxes.conf.tolist()
        scores[n] = sum(1 - abs(2 * x - 1) for x in c) / len(c) if c else 1.0
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--out", default="experiments/results_al")
    ap.add_argument("--start", type=int, default=16)
    ap.add_argument("--step", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = ap.parse_args()

    from ultralytics import YOLO

    os.makedirs(args.out, exist_ok=True)
    work = os.path.abspath(os.path.join(args.out, "_work"))
    pool_all = sorted(os.listdir(os.path.join(args.root, "images", "train")))
    log_path = os.path.join(args.out, "rounds.jsonl")

    # zero-shot baseline: COCO model, no pill labels at all
    base = YOLO(args.weights).val(data=make_split(args.root, [], work, "empty"), imgsz=args.imgsz,
                                  batch=8, workers=0, verbose=False, plots=False)
    with open(log_path, "a") as f:
        f.write(json.dumps({"strategy": "pretrained_only", "labeled": 0,
                            "map50": round(base.box.map50, 4), "map50_95": round(base.box.map, 4)}) + "\n")

    for seed in args.seeds:
        rng = random.Random(seed)
        start = rng.sample(pool_all, args.start)
        for strategy in ("random", "uncertainty"):
            labeled = list(start)
            srng = random.Random(seed * 100 + 1)
            for r in range(args.rounds + 1):
                tag = f"s{seed}_{strategy}_r{r}"
                t0 = time.time()
                yaml = make_split(args.root, labeled, work, tag)
                model = YOLO(args.weights)
                model.train(data=yaml, epochs=args.epochs, imgsz=args.imgsz, batch=8, workers=0,
                            seed=seed, deterministic=True, val=False, plots=False, verbose=False,
                            project=work, name=tag, exist_ok=True, amp=False)
                m = model.val(data=yaml, imgsz=args.imgsz, batch=8, workers=0, verbose=False, plots=False)
                n_boxes = sum(
                    len(open(os.path.join(args.root, "labels", "train", os.path.splitext(n)[0] + ".txt")).read().split())
                    // 5 for n in labeled
                    if os.path.exists(os.path.join(args.root, "labels", "train", os.path.splitext(n)[0] + ".txt")))
                row = {"seed": seed, "strategy": strategy, "round": r, "labeled": len(labeled),
                       "labeled_boxes": n_boxes, "map50": round(m.box.map50, 4),
                       "map50_95": round(m.box.map, 4), "seconds": round(time.time() - t0, 1)}
                with open(log_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(row, flush=True)
                if r == args.rounds:
                    break
                pool = [n for n in pool_all if n not in set(labeled)]
                if strategy == "random":
                    pick = srng.sample(pool, args.step)
                else:
                    sc = uncertainty(model, args.root, pool, args.imgsz)
                    pick = sorted(pool, key=lambda n: -sc[n])[:args.step]
                labeled += pick
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
