"""Quality checks on a single annotation file."""
from collections import Counter

from .geometry import iou

DEFAULTS = {
    "min_box_side": 4,        # px; boxes thinner than this are flagged as tiny
    "duplicate_iou": 0.9,     # same class, same image, IoU above this = duplicate
    "imbalance_ratio": 10.0,  # largest class / smallest class above this = warning
}


def run_checks(ds, cfg=None):
    """Return a dict with a list of issues and summary statistics."""
    cfg = {**DEFAULTS, **(cfg or {})}
    issues = []

    def add(kind, ann=None, image_id=None, detail=""):
        issues.append({
            "type": kind,
            "annotation_id": ann.get("id") if ann else None,
            "image_id": image_id if image_id is not None else (ann.get("image_id") if ann else None),
            "detail": detail,
        })

    for ann in ds.annotations:
        img = ds.images.get(ann["image_id"])
        if img is None:
            add("missing_image", ann, detail=f"image_id {ann['image_id']} not in images")
            continue
        if ann.get("category_id") not in ds.categories:
            add("unknown_category", ann, detail=f"category_id {ann.get('category_id')}")
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            add("malformed_bbox", ann, detail=str(bbox))
            continue
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            add("non_positive_size", ann, detail=f"w={w}, h={h}")
            continue
        W, H = img["width"], img["height"]
        if x < 0 or y < 0 or x + w > W or y + h > H:
            add("out_of_bounds", ann, detail=f"bbox={bbox}, image={W}x{H}")
        if min(w, h) < cfg["min_box_side"]:
            add("tiny_box", ann, detail=f"w={w}, h={h}")

    # duplicates: same image, same class, near-identical boxes
    for image_id, anns in ds.by_image.items():
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                a, b = anns[i], anns[j]
                if a.get("category_id") != b.get("category_id"):
                    continue
                if not a.get("bbox") or not b.get("bbox"):
                    continue
                v = iou(a["bbox"], b["bbox"])
                if v >= cfg["duplicate_iou"]:
                    add("duplicate", b, detail=f"IoU {v:.2f} with annotation {a.get('id')}")

    unlabeled = [i for i in ds.images if i not in ds.by_image]
    for image_id in unlabeled:
        add("unlabeled_image", image_id=image_id)

    class_counts = Counter(ds.category_name(a.get("category_id")) for a in ds.annotations)
    for name in ds.categories.values():
        class_counts.setdefault(name, 0)
    # imbalance uses declared categories only, so one bad category_id doesn't skew it
    nonzero = [class_counts[n] for n in ds.categories.values() if class_counts[n] > 0]
    imbalance = (max(nonzero) / min(nonzero)) if nonzero else 0.0
    if imbalance > cfg["imbalance_ratio"]:
        add("class_imbalance", detail=f"max/min ratio {imbalance:.1f}")

    return {
        "summary": {
            "images": len(ds.images),
            "annotations": len(ds.annotations),
            "issues": len(issues),
            "issues_by_type": dict(Counter(i["type"] for i in issues)),
            "class_counts": dict(class_counts),
            "imbalance_ratio": round(imbalance, 2),
        },
        "issues": issues,
    }
