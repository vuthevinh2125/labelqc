"""Bounding-box helpers. COCO boxes are [x, y, width, height] in pixels."""


def iou(a, b):
    """Intersection over Union of two COCO boxes. Returns 0.0 if either box has no area."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def greedy_match(boxes_a, boxes_b, threshold=0.5):
    """Match two lists of boxes one-to-one, highest IoU first.

    Returns (matches, unmatched_a, unmatched_b) where matches is a list of
    (index_a, index_b, iou) tuples.
    """
    pairs = []
    for i, a in enumerate(boxes_a):
        for j, b in enumerate(boxes_b):
            v = iou(a, b)
            if v >= threshold:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_a, used_b, matches = set(), set(), []
    for v, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append((i, j, v))
    unmatched_a = [i for i in range(len(boxes_a)) if i not in used_a]
    unmatched_b = [j for j in range(len(boxes_b)) if j not in used_b]
    return matches, unmatched_a, unmatched_b
