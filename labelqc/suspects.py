"""Find labels that are likely wrong by comparing them with model predictions.

The idea (used in tools such as cleanlab and Datumaro): where a good model and
the human label disagree, and the model is confident, a person should look.
For a fair check, the model must not have been trained on the labels being
checked, e.g. use cross-validation (train on other folds, predict this one).

Flags per image:
  - missing_label:  model box with confidence >= `miss_conf` that overlaps no
                    human box of the same class (IoU >= `match_iou`)
  - spurious_label: human box that no model box (confidence >= `low_conf`, any
                    class) overlaps at IoU >= `match_iou`
  - wrong_class:    human box matched only by a confident model box of another class
  - loose_box:      human box whose best same-class model box (confidence >= `miss_conf`)
                    overlaps at IoU in [`match_iou`, `tight_iou`)
Each flag has a score in [0, 1] used to rank what to review first: model confidence
for missing_label and wrong_class, confidence × (1 - IoU) for loose_box, and box size
for spurious_label (0.9 at 128 px and above).
"""
from .geometry import iou

DEFAULTS = {"miss_conf": 0.6, "low_conf": 0.1, "match_iou": 0.3, "tight_iou": 0.5}


def find_suspects(human, pred, cfg=None):
    """human, pred: CocoDataset with the same image ids. pred annotations carry `score`."""
    cfg = {**DEFAULTS, **(cfg or {})}
    out = []
    for image_id in human.images:
        hs = human.by_image.get(image_id, [])
        ps = [p for p in pred.by_image.get(image_id, []) if p.get("score", 1.0) >= cfg["low_conf"]]
        hname = [human.category_name(h["category_id"]) for h in hs]
        pname = [pred.category_name(p["category_id"]) for p in ps]

        for j, p in enumerate(ps):
            if p.get("score", 1.0) < cfg["miss_conf"]:
                continue
            if not any(hname[i] == pname[j] and iou(h["bbox"], p["bbox"]) >= cfg["match_iou"]
                       for i, h in enumerate(hs)):
                # skip if it is the wrong-class case, reported below from the human side
                if any(iou(h["bbox"], p["bbox"]) >= cfg["tight_iou"] for h in hs):
                    continue
                out.append({"type": "missing_label", "image_id": image_id, "bbox": p["bbox"],
                            "class": pname[j], "score": round(p.get("score", 1.0), 4)})

        for i, h in enumerate(hs):
            overlaps = [(iou(h["bbox"], p["bbox"]), p.get("score", 1.0), pname[j]) for j, p in enumerate(ps)]
            any_hit = [o for o in overlaps if o[0] >= cfg["match_iou"]]
            if not any_hit:
                # a big human box that the model can't explain is more suspicious than a
                # tiny far-away one (small objects are where models fail most)
                side = (max(h["bbox"][2], 0) * max(h["bbox"][3], 0)) ** 0.5
                out.append({"type": "spurious_label", "image_id": image_id, "bbox": h["bbox"],
                            "class": hname[i], "annotation_id": h.get("id"),
                            "score": round(0.9 * min(1.0, side / 128), 4)})
                continue
            same = [o for o in any_hit if o[2] == hname[i]]
            other = [o for o in any_hit if o[2] != hname[i] and o[1] >= cfg["miss_conf"] and o[0] >= cfg["tight_iou"]]
            if not same and other:
                best = max(other, key=lambda o: o[1])
                out.append({"type": "wrong_class", "image_id": image_id, "bbox": h["bbox"],
                            "class": hname[i], "model_class": best[2], "annotation_id": h.get("id"),
                            "score": round(best[1], 4)})
                continue
            conf_same = [o for o in same if o[1] >= cfg["miss_conf"]]
            if conf_same:
                best_iou, conf, _ = max(conf_same)
                if best_iou < cfg["tight_iou"]:
                    out.append({"type": "loose_box", "image_id": image_id, "bbox": h["bbox"],
                                "class": hname[i], "annotation_id": h.get("id"),
                                "iou": round(best_iou, 3), "score": round(conf * (1 - best_iou), 4)})
    out.sort(key=lambda s: -s["score"])
    return out
