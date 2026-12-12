"""Agreement between two annotation files on the same images.

Use it for annotator-vs-annotator (inter-annotator agreement) or
annotator-vs-gold-set (accuracy against a reference).
"""
from collections import Counter

from .geometry import greedy_match


def compare(ds_a, ds_b, iou_threshold=0.5):
    """Match boxes per image regardless of class, then check whether classes agree.

    A pair counts as an agreement only if IoU >= threshold AND the class matches.
    """
    shared = sorted(set(ds_a.images) & set(ds_b.images))
    total_a = total_b = 0
    agreed = 0
    class_mismatch = 0
    ious = []
    confusion = Counter()
    per_image = []

    for image_id in shared:
        anns_a = ds_a.by_image.get(image_id, [])
        anns_b = ds_b.by_image.get(image_id, [])
        total_a += len(anns_a)
        total_b += len(anns_b)
        matches, un_a, un_b = greedy_match(
            [a["bbox"] for a in anns_a], [b["bbox"] for b in anns_b], iou_threshold
        )
        img_agreed = 0
        for i, j, v in matches:
            ca = ds_a.category_name(anns_a[i]["category_id"])
            cb = ds_b.category_name(anns_b[j]["category_id"])
            confusion[(ca, cb)] += 1
            if ca == cb:
                agreed += 1
                img_agreed += 1
                ious.append(v)
            else:
                class_mismatch += 1
        per_image.append({
            "image_id": image_id,
            "a": len(anns_a),
            "b": len(anns_b),
            "agreed": img_agreed,
            "only_a": len(un_a),
            "only_b": len(un_b),
        })

    # F1-style agreement: symmetric, 1.0 means identical label sets
    denom = total_a + total_b
    f1 = (2 * agreed / denom) if denom else 1.0
    return {
        "summary": {
            "shared_images": len(shared),
            "boxes_a": total_a,
            "boxes_b": total_b,
            "agreed": agreed,
            "class_mismatch": class_mismatch,
            "precision_b_vs_a": round(agreed / total_b, 4) if total_b else None,
            "recall_b_vs_a": round(agreed / total_a, 4) if total_a else None,
            "f1_agreement": round(f1, 4),
            "mean_iou_agreed": round(sum(ious) / len(ious), 4) if ious else None,
            "iou_threshold": iou_threshold,
        },
        "confusion": [{"a": a, "b": b, "count": n} for (a, b), n in sorted(confusion.items())],
        "worst_images": sorted(per_image, key=lambda r: (r["agreed"] - r["a"] - r["b"]))[:10],
    }
