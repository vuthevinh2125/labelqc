"""Generate SYNTHETIC demo data with known, injected errors.

This is not real annotation data. It exists so you can see what the tool
reports and so the tests can check that every injected error is found.

Writes:
  examples/gold.json         clean reference labels
  examples/annotator_a.json  gold + small jitter + injected errors
  examples/annotator_b.json  gold + larger jitter, missed boxes, class swaps
"""
import json
import os
import random

CATEGORIES = [{"id": 1, "name": "car"}, {"id": 2, "name": "pedestrian"},
              {"id": 3, "name": "truck"}, {"id": 4, "name": "motorbike"}]


def make_gold(rng, n_images=40):
    images, anns, aid = [], [], 1
    for i in range(1, n_images + 1):
        images.append({"id": i, "file_name": f"frame_{i:04d}.jpg", "width": 1280, "height": 720})
        for _ in range(rng.randint(2, 6)):
            w, h = rng.randint(40, 300), rng.randint(40, 250)
            x, y = rng.randint(0, 1280 - w), rng.randint(0, 720 - h)
            cat = rng.choices([1, 2, 3, 4], weights=[5, 3, 1, 2])[0]
            anns.append({"id": aid, "image_id": i, "category_id": cat, "bbox": [x, y, w, h]})
            aid += 1
    return {"images": images, "annotations": anns, "categories": CATEGORIES}


def jitter(rng, bbox, px):
    x, y, w, h = bbox
    return [max(0, x + rng.randint(-px, px)), max(0, y + rng.randint(-px, px)),
            max(5, w + rng.randint(-px, px)), max(5, h + rng.randint(-px, px))]


def make_annotator_a(rng, gold):
    """Close to gold, plus one of each error type. Returns (data, injected)."""
    anns = [dict(a, bbox=jitter(rng, a["bbox"], 3)) for a in gold["annotations"]]
    next_id = max(a["id"] for a in anns) + 1
    injected = {}

    # out of bounds: push a box past the right edge
    anns[0]["bbox"] = [1200, 100, 150, 80]
    injected["out_of_bounds"] = [anns[0]["id"]]
    # non-positive size
    anns[1]["bbox"] = [100, 100, 0, 50]
    injected["non_positive_size"] = [anns[1]["id"]]
    # tiny box
    anns[2]["bbox"] = [300, 300, 2, 40]
    injected["tiny_box"] = [anns[2]["id"]]
    # unknown category
    anns[3]["category_id"] = 99
    injected["unknown_category"] = [anns[3]["id"]]
    # duplicate of annotation 10
    src = anns[10]
    anns.append({"id": next_id, "image_id": src["image_id"], "category_id": src["category_id"],
                 "bbox": list(src["bbox"])})
    injected["duplicate"] = [next_id]
    next_id += 1
    # annotation pointing at a non-existent image
    anns.append({"id": next_id, "image_id": 9999, "category_id": 1, "bbox": [10, 10, 50, 50]})
    injected["missing_image"] = [next_id]

    # unlabeled image: drop all labels for the last image
    last = gold["images"][-1]["id"]
    anns = [a for a in anns if a["image_id"] != last]
    injected["unlabeled_image"] = [last]

    return {"images": gold["images"], "annotations": anns, "categories": CATEGORIES}, injected


def make_annotator_b(rng, gold):
    anns = []
    for a in gold["annotations"]:
        if rng.random() < 0.10:      # missed box
            continue
        b = dict(a, bbox=jitter(rng, a["bbox"], 12))
        if rng.random() < 0.08:      # class swap
            b["category_id"] = rng.choice([c["id"] for c in CATEGORIES if c["id"] != a["category_id"]])
        anns.append(b)
    return {"images": gold["images"], "annotations": anns, "categories": CATEGORIES}


def build(seed=42):
    rng = random.Random(seed)
    gold = make_gold(rng)
    a, injected = make_annotator_a(rng, gold)
    b = make_annotator_b(rng, gold)
    return gold, a, b, injected


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    gold, a, b, _ = build()
    for name, data in [("gold", gold), ("annotator_a", a), ("annotator_b", b)]:
        with open(os.path.join(here, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
    print("Wrote synthetic gold.json, annotator_a.json, annotator_b.json")
