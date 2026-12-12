"""Convert YOLO-format labels (one .txt per image) to a COCO detection dict.

YOLO line: `class_id x_center y_center width height`, all normalised to 0-1.
An optional 6th column (confidence) is kept as `score`.
"""
import os
import struct


def image_size(path):
    """Return (width, height) for a JPEG or PNG without third-party libraries."""
    with open(path, "rb") as f:
        head = f.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            return w, h
        if head[:2] != b"\xff\xd8":
            raise ValueError(f"unsupported image format: {path}")
        f.seek(2)
        while True:
            marker = f.read(2)
            if len(marker) < 2 or marker[0] != 0xFF:
                raise ValueError(f"could not read JPEG size: {path}")
            if marker[1] in (0xD8, 0x01) or 0xD0 <= marker[1] <= 0xD7:
                continue
            (length,) = struct.unpack(">H", f.read(2))
            if 0xC0 <= marker[1] <= 0xCF and marker[1] not in (0xC4, 0xC8, 0xCC):
                f.read(1)
                h, w = struct.unpack(">HH", f.read(4))
                return w, h
            f.seek(length - 2, 1)


def yolo_to_coco(images_dir, labels_dir, class_names):
    """Build a COCO dict. Images with no .txt file become images with no annotations."""
    exts = (".jpg", ".jpeg", ".png")
    files = sorted(f for f in os.listdir(images_dir) if f.lower().endswith(exts))
    images, anns, aid = [], [], 1
    for img_id, fname in enumerate(files, start=1):
        w, h = image_size(os.path.join(images_dir, fname))
        images.append({"id": img_id, "file_name": fname, "width": w, "height": h})
        txt = os.path.join(labels_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(txt):
            continue
        with open(txt, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                xc, yc, bw, bh = (float(v) for v in parts[1:5])
                ann = {
                    "id": aid,
                    "image_id": img_id,
                    "category_id": cls,
                    "bbox": [round((xc - bw / 2) * w, 2), round((yc - bh / 2) * h, 2),
                             round(bw * w, 2), round(bh * h, 2)],
                }
                if len(parts) >= 6:
                    ann["score"] = float(parts[5])
                anns.append(ann)
                aid += 1
    categories = [{"id": i, "name": n} for i, n in enumerate(class_names)]
    return {"images": images, "annotations": anns, "categories": categories}
