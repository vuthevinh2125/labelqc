"""Quality checks for 3D cuboid labels in KITTI format (needs numpy).

KITTI label line (camera coordinates, metres; x right, y down, z forward):
    type truncated occluded alpha  x1 y1 x2 y2  h w l  x y z  rotation_y
(x, y, z) is the bottom-centre of the box. Calib gives P2, R0_rect and
Tr_velo_to_cam; velodyne .bin is float32 (x, y, z, reflectance).
"""
from collections import Counter

# Plausible (h, w, l) ranges in metres per class. Wide on purpose: they catch
# typos and unit mistakes, not unusual vehicles.
SIZE_RANGES = {
    "Car": ((1.2, 2.2), (1.4, 2.2), (3.0, 6.0)),
    "Van": ((1.6, 3.0), (1.6, 2.4), (3.5, 7.0)),
    "Truck": ((2.2, 4.5), (2.0, 3.2), (5.0, 20.0)),
    "Pedestrian": ((1.0, 2.1), (0.3, 1.1), (0.2, 1.3)),
    "Person_sitting": ((0.8, 1.6), (0.3, 1.1), (0.3, 1.5)),
    "Cyclist": ((1.2, 2.1), (0.3, 1.1), (1.2, 2.3)),
    "Tram": ((2.8, 4.2), (2.0, 3.2), (10.0, 40.0)),
}
DEFAULTS = {
    "min_points": 1,       # lidar points inside the box
    "lidar_range": 60.0,   # metres; beyond this, few points is expected, so skip that check
    "min_iou_2d": 0.7,     # projected 3D box vs labeled 2D box
    "ground_tol": 0.3,     # metres between box bottom and local ground
}


def load_labels(path):
    objs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            p = line.split()
            if not p or p[0] == "DontCare":
                continue
            v = [float(x) for x in p[1:15]]
            objs.append({"index": i, "type": p[0], "truncated": v[0], "occluded": int(v[1]),
                         "bbox2d": v[3:7], "hwl": v[7:10], "xyz": v[10:13], "ry": v[13]})
    return objs


def load_calib(path):
    import numpy as np

    c = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                c[k.strip()] = np.array([float(x) for x in v.split()])
    P2 = c["P2"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = c["R0_rect"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3, :4] = c["Tr_velo_to_cam"].reshape(3, 4)
    return {"P2": P2, "R0": R0, "Tr": Tr}


def load_velodyne(path):
    import numpy as np

    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]


def velo_to_rect(points, calib):
    import numpy as np

    homo = np.hstack([points, np.ones((len(points), 1))])
    return (calib["R0"] @ calib["Tr"] @ homo.T).T[:, :3]


def corners(obj):
    """8 corners of the cuboid in rectified camera coordinates, shape (8, 3)."""
    import numpy as np

    h, w, l = obj["hwl"]
    x = [l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2]
    y = [0, 0, 0, 0, -h, -h, -h, -h]
    z = [w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2]
    c, s = np.cos(obj["ry"]), np.sin(obj["ry"])
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return (R @ np.array([x, y, z])).T + np.array(obj["xyz"])


def project_box(obj, calib, img_w=None, img_h=None):
    """2D box [x1, y1, x2, y2] of the projected cuboid, clipped to the image if size given."""
    import numpy as np

    pts = corners(obj)
    if (pts[:, 2] <= 0.1).any():
        return None
    uv = (calib["P2"] @ np.hstack([pts, np.ones((8, 1))]).T).T
    uv = uv[:, :2] / uv[:, 2:3]
    x1, y1 = uv.min(0)
    x2, y2 = uv.max(0)
    if img_w is not None:
        x1, x2 = max(0, x1), min(img_w - 1, x2)
        y1, y2 = max(0, y1), min(img_h - 1, y2)
    return [float(x1), float(y1), float(x2), float(y2)]


def points_in_box(obj, pts_rect):
    """Boolean mask of points (rectified camera coords) inside the cuboid."""
    import numpy as np

    h, w, l = obj["hwl"]
    c, s = np.cos(obj["ry"]), np.sin(obj["ry"])
    d = pts_rect - np.array(obj["xyz"])
    # rotate into box frame (inverse of rotation about y)
    lx = c * d[:, 0] - s * d[:, 2]
    lz = s * d[:, 0] + c * d[:, 2]
    return (np.abs(lx) <= l / 2) & (np.abs(lz) <= w / 2) & (d[:, 1] <= 0) & (d[:, 1] >= -h)


def ground_offset(obj, pts_rect, ring=2.0):
    """Box bottom minus local ground height (metres, + means box is above ground).

    Ground is the 90th percentile of y (y points down) of points within `ring`
    metres around the box footprint that are not inside the box. None if too few points.
    """
    import numpy as np

    big = dict(obj, hwl=[obj["hwl"][0] + 3.0, obj["hwl"][1] + 2 * ring, obj["hwl"][2] + 2 * ring],
               xyz=[obj["xyz"][0], obj["xyz"][1] + 1.5, obj["xyz"][2]])
    near = points_in_box(big, pts_rect) & ~points_in_box(obj, pts_rect)
    if near.sum() < 20:
        return None
    ground_y = float(np.percentile(pts_rect[near, 1], 90))
    return ground_y - obj["xyz"][1]


def _iou_xyxy(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def check_frame(objs, calib, pts_velo=None, img_size=None, cfg=None):
    """Run all checks on one frame. Returns (issues, per_object_stats)."""
    import numpy as np

    cfg = {**DEFAULTS, **(cfg or {})}
    pts = velo_to_rect(pts_velo, calib) if pts_velo is not None else None
    issues, stats = [], []

    def add(kind, o, detail):
        issues.append({"type": kind, "object": o["index"], "class": o["type"], "detail": detail})

    for o in objs:
        st = {"object": o["index"], "class": o["type"],
              "distance_m": round(float(np.hypot(o["xyz"][0], o["xyz"][2])), 1)}
        h, w, l = o["hwl"]
        if min(h, w, l) <= 0:
            add("non_positive_size", o, f"h={h}, w={w}, l={l}")
        elif o["type"] in SIZE_RANGES:
            bad = [f"{n}={v} not in {r}" for n, v, r in zip("hwl", o["hwl"], SIZE_RANGES[o["type"]])
                   if not r[0] <= v <= r[1]]
            if bad:
                add("implausible_size", o, "; ".join(bad))

        if img_size is not None:
            proj = project_box(o, calib, *img_size)
            if proj is not None:
                v = _iou_xyxy(proj, o["bbox2d"])
                st["iou_2d_3d"] = round(v, 3)
                if v < cfg["min_iou_2d"] and o["truncated"] < 0.5:
                    add("box_2d_3d_mismatch", o, f"IoU {v:.2f} between projected cuboid and 2D box")

        if pts is not None:
            n = int(points_in_box(o, pts).sum())
            st["lidar_points"] = n
            if n < cfg["min_points"] and st["distance_m"] <= cfg["lidar_range"]:
                add("empty_cuboid", o, f"{n} lidar points inside, {st['distance_m']} m away")
            g = ground_offset(o, pts)
            if g is not None:
                st["ground_offset_m"] = round(g, 2)
                if abs(g) > cfg["ground_tol"]:
                    where = "above" if g > 0 else "below"
                    add("not_on_ground", o, f"bottom {abs(g):.2f} m {where} local ground")
        stats.append(st)
    return issues, stats


def summarize(all_issues):
    return dict(Counter(i["type"] for i in all_issues))
