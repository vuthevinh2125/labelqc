"""Build a two-annotator labeling pack from COCO128.

Picks images that contain people or vehicles, copies them into a folder for
Label Studio, writes the labeling config, and writes the original COCO human
labels for those images (6 classes only) as a reference.

Usage:
    python experiments/make_labeling_pack.py /path/to/coco128 --out labeling_pack --n 40
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelqc.yolo import yolo_to_coco  # noqa: E402

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
          "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
          "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
          "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
          "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
          "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
          "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
          "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
          "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]
CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]

CONFIG = """<View>
  <Header value="Vẽ box quanh MỌI người và phương tiện nhìn thấy được. Xem GUIDELINE.md."/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
{labels}
  </RectangleLabels>
</View>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coco128_dir")
    ap.add_argument("--out", default="labeling_pack")
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    img_dir = os.path.join(args.coco128_dir, "images", "train2017")
    gold = yolo_to_coco(img_dir, os.path.join(args.coco128_dir, "labels", "train2017"), COCO80)
    keep_ids = {c["id"] for c in gold["categories"] if c["name"] in CLASSES}

    per_image = {}
    for a in gold["annotations"]:
        if a["category_id"] in keep_ids:
            per_image.setdefault(a["image_id"], []).append(a)
    # skip crowded images so a pass takes about 30-45 minutes
    candidates = sorted(i for i, anns in per_image.items() if len(anns) <= 12)
    step = len(candidates) / args.n
    chosen = [candidates[int(k * step)] for k in range(min(args.n, len(candidates)))]

    out_img = os.path.join(args.out, "images")
    os.makedirs(out_img, exist_ok=True)
    images = [img for img in gold["images"] if img["id"] in chosen]
    for img in images:
        shutil.copy(os.path.join(img_dir, img["file_name"]), out_img)

    name_to_new = {n: i for i, n in enumerate(CLASSES)}
    old_to_name = {c["id"]: c["name"] for c in gold["categories"]}
    anns = [dict(a, category_id=name_to_new[old_to_name[a["category_id"]]])
            for i in chosen for a in per_image[i]]
    ref = {"images": images, "annotations": anns,
           "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES)]}
    with open(os.path.join(args.out, "coco_reference.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=1)

    labels = "\n".join(f'    <Label value="{n}" background="{c}"/>' for n, c in zip(CLASSES, COLORS))
    with open(os.path.join(args.out, "labeling_config.xml"), "w", encoding="utf-8") as f:
        f.write(CONFIG.format(labels=labels))
    print(f"{len(images)} images, {len(anns)} reference boxes -> {args.out}")


if __name__ == "__main__":
    main()
