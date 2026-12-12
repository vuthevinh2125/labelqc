"""Draw flagged boxes on images for visual review. Needs opencv-python-headless."""
import os

from .coco import base_name

ISSUE_COLORS = {  # BGR
    "out_of_bounds": (0, 0, 255),
    "tiny_box": (0, 165, 255),
    "duplicate": (255, 0, 255),
    "unknown_category": (0, 255, 255),
    "only_a": (0, 0, 255),
    "only_b": (255, 128, 0),
    "class_mismatch": (0, 255, 255),
}


def draw(image_path, boxes, out_path, max_side=1280):
    """boxes: list of (bbox, label, color). Scales thin lines with image size."""
    import cv2

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]
    t = max(2, round(max(h, w) / 400))
    for (x, y, bw, bh), label, color in boxes:
        p1, p2 = (int(round(x)), int(round(y))), (int(round(x + bw)), int(round(y + bh)))
        cv2.rectangle(img, p1, p2, color, t, cv2.LINE_AA)
        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.25 * t, max(1, t // 2))
            ty = max(th + 4, p1[1])
            cv2.rectangle(img, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty), color, -1)
            cv2.putText(img, label, (p1[0] + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.25 * t, (0, 0, 0),
                        max(1, t // 2), cv2.LINE_AA)
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def draw_check_issues(ds, check_result, images_dir, out_dir, limit=50):
    """One image per flagged annotation (box issues only). Returns written paths."""
    by_id = {a["id"]: a for a in ds.annotations}
    written = []
    for issue in check_result["issues"]:
        ann = by_id.get(issue["annotation_id"])
        if ann is None or issue["type"] not in ISSUE_COLORS or not ann.get("bbox"):
            continue
        img = ds.images.get(ann["image_id"])
        if img is None:
            continue
        src = os.path.join(images_dir, base_name(img["file_name"]))
        out = os.path.join(out_dir, f"{issue['type']}_{ann['id']}.jpg")
        label = f"{issue['type']}: {ds.category_name(ann.get('category_id'))}"
        draw(src, [(ann["bbox"], label, ISSUE_COLORS[issue["type"]])], out)
        written.append(out)
        if len(written) >= limit:
            break
    return written
