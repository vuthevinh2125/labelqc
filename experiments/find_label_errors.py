"""Experiment: use a model to find likely label errors in real datasets.

A) medical-pills (Ultralytics; 395 train + 112 val images, class "pill").
   Two-fold cross-validation on train: fine-tune YOLO11n on one half, predict
   the other half, so no image is checked by a model that saw its labels. The
   val images are checked by the fold-1 model.
B) COCO128 (human COCO labels) checked by YOLO11m. YOLO11m was trained on
   COCO train2017, which includes these images, so it has seen these labels:
   it is biased toward agreeing with them, and its flags are conservative.

Writes ranked suspects and a contact sheet of the top flags per dataset for
review by eye.

Usage:
    pip install ultralytics
    python experiments/find_label_errors.py --pills path/to/medical-pills --coco128 path/to/coco128 \\
        --out experiments/results_suspects
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labelqc.coco import CocoDataset  # noqa: E402
from labelqc.suspects import find_suspects  # noqa: E402
from labelqc.yolo import yolo_to_coco  # noqa: E402

COLORS = {"missing_label": (0, 0, 255), "spurious_label": (255, 128, 0),
          "wrong_class": (0, 220, 255), "loose_box": (255, 0, 255)}


def predict(model, images_dir, coco, imgsz, names):
    anns, aid = [], 1
    for img in coco["images"]:  # one image per call: a list of paths is run as one batch
        res = model.predict(os.path.join(images_dir, img["file_name"]), conf=0.05, imgsz=imgsz, verbose=False)[0]
        for (x1, y1, x2, y2), c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            anns.append({"id": aid, "image_id": img["id"], "category_id": int(c),
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
            aid += 1
    return {"images": coco["images"], "annotations": anns,
            "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}


def contact_sheet(suspects, coco, images_dir, human, path, n=24, cols=4, tile=360):
    import cv2
    import numpy as np

    imgs = {i["id"]: i for i in coco["images"]}
    tiles = []
    for k, s in enumerate(suspects[:n], start=1):
        img = cv2.imread(os.path.join(images_dir, imgs[s["image_id"]]["file_name"]))
        H, W = img.shape[:2]
        t = max(2, round(max(H, W) / 300))
        for h in human.by_image.get(s["image_id"], []):   # all human boxes, thin green
            x, y, w, hh = h["bbox"]
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + hh)), (0, 200, 0), max(1, t // 2))
        x, y, w, hh = s["bbox"]
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + hh)), COLORS[s["type"]], t + 1)
        img = cv2.resize(img, (tile, int(tile * H / W)) if W >= H else (int(tile * W / H), tile))
        canvas = np.full((tile + 26, tile, 3), 24, np.uint8)
        canvas[26:26 + img.shape[0], :img.shape[1]] = img
        cv2.putText(canvas, f"#{k} {s['type']} {s['class']} {s['score']:.2f}", (4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(canvas)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 24))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def pills(root, weights, out, epochs, imgsz):
    from ultralytics import YOLO

    names = ["pill"]
    train = yolo_to_coco(os.path.join(root, "images", "train"), os.path.join(root, "labels", "train"), names)
    val = yolo_to_coco(os.path.join(root, "images", "val"), os.path.join(root, "labels", "val"), names)
    files = sorted(i["file_name"] for i in train["images"])
    random.Random(0).shuffle(files)
    folds = [set(files[: len(files) // 2]), set(files[len(files) // 2:])]
    work = os.path.abspath(os.path.join(out, "_work"))
    all_suspects, models = [], []
    for k in range(2):
        tdir = os.path.join(work, f"fold{k}")
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(tdir, sub), exist_ok=True)
        for f in folds[1 - k]:          # train on the other fold
            stem = os.path.splitext(f)[0]
            os.link(os.path.join(root, "images", "train", f), os.path.join(tdir, "images", f))
            lbl = os.path.join(root, "labels", "train", stem + ".txt")
            if os.path.exists(lbl):
                os.link(lbl, os.path.join(tdir, "labels", stem + ".txt"))
        yaml = os.path.join(work, f"fold{k}.yaml")
        with open(yaml, "w") as fh:
            fh.write(f"path: {os.path.abspath(root)}\ntrain: {tdir}/images\nval: images/val\nnames:\n  0: pill\n")
        model = YOLO(weights)
        model.train(data=yaml, epochs=epochs, imgsz=imgsz, batch=8, workers=0, seed=0, deterministic=True,
                    val=False, plots=False, verbose=False, project=work, name=f"run{k}", exist_ok=True, amp=False)
        m = model.val(data=yaml, imgsz=imgsz, batch=8, workers=0, verbose=False, plots=False)
        print(f"fold {k}: mAP50 {m.box.map50:.3f}, mAP50-95 {m.box.map:.3f}", flush=True)
        models.append((model, round(m.box.map50, 4), round(m.box.map, 4)))
        part = dict(train, images=[i for i in train["images"] if i["file_name"] in folds[k]])
        ids = {i["id"] for i in part["images"]}
        part["annotations"] = [a for a in train["annotations"] if a["image_id"] in ids]
        pred = predict(model, os.path.join(root, "images", "train"), part, imgsz, names)
        sus = find_suspects(CocoDataset(part), CocoDataset(pred))
        all_suspects += [dict(s, split="train", file=next(i["file_name"] for i in part["images"] if i["id"] == s["image_id"]))
                         for s in sus]
    pred_val = predict(models[0][0], os.path.join(root, "images", "val"), val, imgsz, names)
    sus_val = find_suspects(CocoDataset(val), CocoDataset(pred_val))
    vfile = {i["id"]: i["file_name"] for i in val["images"]}
    all_suspects += [dict(s, split="val", file=vfile[s["image_id"]]) for s in sus_val]
    all_suspects.sort(key=lambda s: -s["score"])
    return train, val, all_suspects, [(m[1], m[2]) for m in models]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pills")
    ap.add_argument("--coco128")
    ap.add_argument("--pill-weights", default="yolo11n.pt")
    ap.add_argument("--coco-weights", default="yolo11m.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--out", default="experiments/results_suspects")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {}

    if args.coco128:
        from make_labeling_pack import COCO80
        from ultralytics import YOLO

        idir = os.path.join(args.coco128, "images", "train2017")
        human = yolo_to_coco(idir, os.path.join(args.coco128, "labels", "train2017"), COCO80)
        pred = predict(YOLO(args.coco_weights), idir, human, 640, COCO80)
        sus = find_suspects(CocoDataset(human), CocoDataset(pred))
        files = {i["id"]: i["file_name"] for i in human["images"]}
        sus = [dict(s, file=files[s["image_id"]]) for s in sus]
        with open(os.path.join(args.out, "coco128_suspects.json"), "w") as f:
            json.dump(sus, f, indent=1)
        contact_sheet(sus, human, idir, CocoDataset(human), os.path.join(args.out, "coco128_top24.jpg"))
        summary["coco128"] = {"images": len(human["images"]), "human_boxes": len(human["annotations"]),
                              "suspects": len(sus), "by_type": _count(sus)}

    if args.pills:
        train, val, sus, fold_maps = pills(args.pills, args.pill_weights, args.out, args.epochs, args.imgsz)
        with open(os.path.join(args.out, "pills_suspects.json"), "w") as f:
            json.dump(sus, f, indent=1)
        both = {"images": train["images"] + [dict(i, id=i["id"] + 100000) for i in val["images"]],
                "annotations": train["annotations"] + [dict(a, image_id=a["image_id"] + 100000) for a in val["annotations"]],
                "categories": train["categories"]}
        sus_sheet = [dict(s, image_id=s["image_id"] + (100000 if s["split"] == "val" else 0)) for s in sus]
        import shutil
        mixed = os.path.join(args.out, "_work", "all_images")
        os.makedirs(mixed, exist_ok=True)
        for split in ("train", "val"):
            for f in os.listdir(os.path.join(args.pills, "images", split)):
                dst = os.path.join(mixed, f)
                if not os.path.exists(dst):
                    os.link(os.path.join(args.pills, "images", split, f), dst)
        contact_sheet(sus_sheet, both, mixed, CocoDataset(both), os.path.join(args.out, "pills_top24.jpg"))
        shutil.rmtree(os.path.join(args.out, "_work"), ignore_errors=True)
        summary["pills"] = {"images": len(train["images"]) + len(val["images"]),
                            "human_boxes": len(train["annotations"]) + len(val["annotations"]),
                            "fold_map50_map50_95": fold_maps, "suspects": len(sus), "by_type": _count(sus)}

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


def _count(sus):
    out = {}
    for s in sus:
        out[s["type"]] = out.get(s["type"], 0) + 1
    return out


if __name__ == "__main__":
    main()
