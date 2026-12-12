"""Minimal COCO detection-format loader."""
import json
import os
import re
from collections import defaultdict


class CocoDataset:
    def __init__(self, data):
        self.images = {img["id"]: img for img in data.get("images", [])}
        self.categories = {c["id"]: c["name"] for c in data.get("categories", [])}
        self.annotations = list(data.get("annotations", []))
        self.by_image = defaultdict(list)
        for ann in self.annotations:
            self.by_image[ann["image_id"]].append(ann)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def category_name(self, cat_id):
        return self.categories.get(cat_id, f"<unknown:{cat_id}>")


_LS_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def base_name(file_name):
    """File name without folders or the 8-hex prefix Label Studio adds to uploads."""
    name = os.path.basename(file_name.replace("\\", "/"))
    return _LS_PREFIX.sub("", name)


def align_to(ref, other, keep_classes=None):
    """Return `other` re-keyed onto `ref`'s image ids by file name.

    Exports from different tools (or different Label Studio projects) give the
    same image different ids and category ids. Agreement compares class names,
    so only image ids need remapping. Images not in `ref` are dropped, and if
    `keep_classes` is given, annotations of other classes are dropped too.
    """
    ref_ids = {base_name(img["file_name"]): img for img in ref.images.values()}
    images, id_map = [], {}
    for img in other.images.values():
        r = ref_ids.get(base_name(img["file_name"]))
        if r is not None:
            id_map[img["id"]] = r["id"]
            images.append(r)
    anns = []
    for a in other.annotations:
        if a["image_id"] not in id_map:
            continue
        if keep_classes is not None and other.category_name(a.get("category_id")) not in keep_classes:
            continue
        anns.append(dict(a, image_id=id_map[a["image_id"]]))
    cats = [{"id": i, "name": n} for i, n in other.categories.items()]
    return CocoDataset({"images": images, "annotations": anns, "categories": cats})
