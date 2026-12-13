"""Quality checks for polygon (instance segmentation) labels.

Polygons are lists of (x, y) points in pixels. Loaders read YOLO-seg .txt files
(`class x1 y1 x2 y2 ...`, normalised) and COCO `segmentation` polygons.

Checks:
  - too_few_points:    fewer than 3 distinct points
  - tiny_area:         area below `min_area` px²
  - out_of_bounds:     a point more than `bounds_tol` px outside the image
  - self_intersection: two non-adjacent edges cross (the outline folds over itself)
  - spike:             a point where the outline turns back on itself (angle below
                       `spike_deg`) with both edges longer than `spike_len` px
  - low_fill:          polygon area below `min_fill` of its bounding box
                       (a very thin or ragged outline)

Objects in several pieces (e.g. split by an occluder) are often stored as one
polygon whose pieces are joined by zero-width "bridges": the outline walks to the
next piece and later comes back along the same points (Ultralytics' COCO-to-YOLO
conversion does this). Bridges look like folds and spikes, so polygons are first
split into pieces at repeated points and every check runs per piece.
"""
import math
import os
from collections import Counter

DEFAULTS = {"split_bridges": True, "min_area": 16.0, "bounds_tol": 1.0, "spike_deg": 10.0, "spike_len": 8.0, "min_fill": 0.1}


def area(pts):
    s = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1, p2, p3, p4):
    """Proper crossing only (touching at an end point does not count)."""
    d1, d2 = _cross(p3, p4, p1), _cross(p3, p4, p2)
    d3, d4 = _cross(p1, p2, p3), _cross(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def self_intersections(pts, limit=5):
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    boxes = [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])) for a, b in edges]
    hits = []
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # neighbours through the closing edge
            bi, bj = boxes[i], boxes[j]
            if bi[2] < bj[0] or bj[2] < bi[0] or bi[3] < bj[1] or bj[3] < bi[1]:
                continue
            if _segments_cross(*edges[i], *edges[j]):
                hits.append((i, j))
                if len(hits) >= limit:
                    return hits
    return hits


def spikes(pts, max_deg, min_len):
    out = []
    n = len(pts)
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
        l1, l2 = math.hypot(*v1), math.hypot(*v2)
        if l1 < min_len or l2 < min_len:
            continue
        cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        if math.degrees(math.acos(cos)) < max_deg:
            out.append(i)
    return out


def split_parts(pts, tol=0.5):
    """Split a polygon into pieces at repeated points (bridges). Returns a list of point lists."""
    def key(p):
        return (round(p[0] / tol), round(p[1] / tol))

    clean = []
    for p in pts:
        if not clean or key(p) != key(clean[-1]):
            clean.append(p)
    if len(clean) > 1 and key(clean[0]) == key(clean[-1]):
        clean.pop()
    parts, cur, where = [], [], {}
    for p in clean:
        k = key(p)
        if k in where:
            j = where[k]
            loop = cur[j:]
            if len(loop) >= 3:
                parts.append(loop)
            for q in cur[j + 1:]:
                where.pop(key(q), None)
            cur = cur[:j + 1]
        else:
            where[k] = len(cur)
            cur.append(p)
    if len(cur) >= 3:
        parts.append(cur)
    return parts


def check_polygon(pts, width, height, cfg=None):
    """Return a list of (type, detail) for one polygon, checked piece by piece."""
    cfg = {**DEFAULTS, **(cfg or {})}
    if cfg["split_bridges"]:
        parts = split_parts(pts)
    else:
        one = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]  # drop repeated neighbours
        if len(one) > 1 and one[0] == one[-1]:
            one.pop()
        parts = [one] if len(one) >= 3 else []
    if not parts:
        return [("too_few_points", "fewer than 3 distinct points")]
    issues = []
    total = sum(area(q) for q in parts)
    if total < cfg["min_area"]:
        issues.append(("tiny_area", f"{total:.1f} px²"))
    for n, q in enumerate(parts):
        tag = f" (piece {n + 1} of {len(parts)})" if len(parts) > 1 else ""
        for kind, detail in _check_piece(q, width, height, cfg):
            issues.append((kind, detail + tag))
    return issues


def _check_piece(distinct, width, height, cfg):
    issues = []
    a = area(distinct)
    tol = cfg["bounds_tol"]
    if any(x < -tol or y < -tol or x > width + tol or y > height + tol for x, y in distinct):
        issues.append(("out_of_bounds", "point outside the image"))
    xs, ys = [p[0] for p in distinct], [p[1] for p in distinct]
    box = (max(xs) - min(xs)) * (max(ys) - min(ys))
    if box > 0 and a / box < cfg["min_fill"]:
        issues.append(("low_fill", f"fills {a / box:.0%} of its box"))
    x = self_intersections(distinct)
    if x:
        issues.append(("self_intersection", f"{len(x)}{'+' if len(x) >= 5 else ''} crossing edge pairs"))
    s = spikes(distinct, cfg["spike_deg"], cfg["spike_len"])
    if s:
        issues.append(("spike", f"{len(s)} sharp turn-backs"))
    return issues


def load_yolo_seg(images_dir, labels_dir, class_names):
    """Yield dicts: file, width, height, polygons [(class_name, [(x, y), ...]), ...]."""
    from .yolo import image_size

    for f in sorted(os.listdir(images_dir)):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        w, h = image_size(os.path.join(images_dir, f))
        polys = []
        txt = os.path.join(labels_dir, os.path.splitext(f)[0] + ".txt")
        if os.path.exists(txt):
            with open(txt, encoding="utf-8") as fh:
                for line in fh:
                    v = line.split()
                    if len(v) < 3:
                        continue
                    c = int(float(v[0]))
                    xy = [float(t) for t in v[1:]]
                    pts = [(xy[i] * w, xy[i + 1] * h) for i in range(0, len(xy) - 1, 2)]
                    polys.append((class_names[c] if c < len(class_names) else str(c), pts))
        yield {"file": f, "width": w, "height": h, "polygons": polys}


def check_images(images, cfg=None):
    issues, n, multi = [], 0, 0
    for img in images:
        for k, (cls, pts) in enumerate(img["polygons"]):
            n += 1
            multi += len(split_parts(pts)) > 1
            for kind, detail in check_polygon(pts, img["width"], img["height"], cfg):
                issues.append({"type": kind, "file": img["file"], "polygon": k, "class": cls,
                               "points": len(pts), "detail": detail})
    return {"summary": {"polygons": n, "multi_piece_polygons": multi, "issues": len(issues),
                        "polygons_with_issues": len({(i["file"], i["polygon"]) for i in issues}),
                        "issues_by_type": dict(Counter(i["type"] for i in issues))},
            "issues": issues}
