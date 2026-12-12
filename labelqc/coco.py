"""Minimal COCO detection-format loader."""
import json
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
