"""Quality checks for tracking labels (one box per object per frame, with a track id).

Input is MOTChallenge-style CSV, one row per box:
    frame, track_id, x, y, w, h[, conf[, class[, visibility]]]
Frames are integers; boxes are in pixels. Class may be a number or a name.
MOT15 files have 10 columns where columns 8-10 are 3D world coordinates, not a
class; those are detected by their column count and the class is ignored.
"""
import csv
from collections import Counter, defaultdict

from .geometry import iou

DEFAULTS = {
    "min_track_len": 5,     # frames; shorter tracks are often noise or broken-off pieces
    "max_gap": 1,           # missing frames inside a track above this are a gap
    "jump_ratio": 1.0,      # center moves more than this × box size between frames
    "size_ratio": 2.5,      # area grows or shrinks by more than this between frames
    "dup_iou": 0.8,         # two tracks this overlapped ...
    "dup_frames": 3,        # ... for at least this many frames are a duplicate pair
    "frame_size": None,     # (width, height): turns on mid_image_start / mid_image_end
    "edge_margin": 0.05,    # share of width/height counted as "at the edge"
}


def load_mot(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        lines = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    mot15 = bool(lines) and all(len(r) == 10 for r in lines)
    for r in lines:
        if mot15:
            r = r[:7]
        row = {"frame": int(float(r[0])), "id": int(float(r[1])),
               "bbox": [float(v) for v in r[2:6]]}
        if len(r) > 6 and r[6] != "":
            row["conf"] = float(r[6])
        if len(r) > 7 and r[7] != "":
            row["cls"] = r[7]
        rows.append(row)
    return rows


def write_mot(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([r["frame"], r["id"], *[round(v, 2) for v in r["bbox"]],
                        round(r.get("conf", 1.0), 4), r.get("cls", "")])


def _size(b):
    return max(1e-6, (b[2] * b[3]) ** 0.5)


def _center(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def check_tracks(rows, cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    tracks = defaultdict(list)
    for r in rows:
        tracks[r["id"]].append(r)
    issues = []

    def add(kind, tid, frame=None, detail=""):
        issues.append({"type": kind, "track_id": tid, "frame": frame, "detail": detail})

    # same id twice in one frame
    seen = Counter((r["frame"], r["id"]) for r in rows)
    for (frame, tid), n in sorted(seen.items()):
        if n > 1:
            add("duplicate_id_in_frame", tid, frame, f"{n} boxes")

    lengths = {}
    for tid, rs in tracks.items():
        rs.sort(key=lambda r: r["frame"])
        lengths[tid] = len(rs)
        if len(rs) < cfg["min_track_len"]:
            add("short_track", tid, rs[0]["frame"], f"{len(rs)} frames")
        classes = {r.get("cls") for r in rs if r.get("cls") not in (None, "")}
        if len(classes) > 1:
            add("class_flip", tid, rs[0]["frame"], "classes " + ", ".join(sorted(map(str, classes))))
        for prev, cur in zip(rs, rs[1:]):
            gap = cur["frame"] - prev["frame"] - 1
            if gap > cfg["max_gap"]:
                add("gap", tid, cur["frame"], f"missing {gap} frames after frame {prev['frame']}")
                continue
            if gap < 0:
                continue
            (px, py), (cx, cy) = _center(prev["bbox"]), _center(cur["bbox"])
            step = gap + 1
            move = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 / step
            ref = max(_size(prev["bbox"]), _size(cur["bbox"]))
            if move > cfg["jump_ratio"] * ref:
                add("jump", tid, cur["frame"], f"center moved {move:.0f}px, box size {ref:.0f}px")
            a0, a1 = prev["bbox"][2] * prev["bbox"][3], cur["bbox"][2] * cur["bbox"][3]
            if min(a0, a1) > 0 and max(a0, a1) / min(a0, a1) > cfg["size_ratio"]:
                add("size_jump", tid, cur["frame"], f"area ×{max(a0, a1) / min(a0, a1):.1f}")

    # a track that starts or ends away from the image edges, and not at the first or
    # last frame, often means an id switch or a broken track (people don't appear
    # from nowhere), unless something hides them there
    if cfg["frame_size"]:
        W, H = cfg["frame_size"]
        first = min(r["frame"] for r in rows)
        last = max(r["frame"] for r in rows)
        mx, my = cfg["edge_margin"] * W, cfg["edge_margin"] * H

        def inside(b):
            return b[0] > mx and b[1] > my and b[0] + b[2] < W - mx and b[1] + b[3] < H - my

        for tid, rs in tracks.items():
            if rs[0]["frame"] > first and inside(rs[0]["bbox"]):
                add("mid_image_start", tid, rs[0]["frame"], "track starts away from the image edges")
            if rs[-1]["frame"] < last and inside(rs[-1]["bbox"]):
                add("mid_image_end", tid, rs[-1]["frame"], "track ends away from the image edges")

    # two different tracks covering the same object
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r["frame"]].append(r)
    overlap = Counter()
    for frame, rs in by_frame.items():
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                if rs[i]["id"] != rs[j]["id"] and iou(rs[i]["bbox"], rs[j]["bbox"]) >= cfg["dup_iou"]:
                    overlap[tuple(sorted((rs[i]["id"], rs[j]["id"])))] += 1
    for (t1, t2), n in sorted(overlap.items()):
        if n >= cfg["dup_frames"]:
            add("duplicate_track", t2, None, f"overlaps track {t1} (IoU ≥ {cfg['dup_iou']}) in {n} frames")

    ls = sorted(lengths.values())
    return {
        "summary": {
            "boxes": len(rows),
            "tracks": len(tracks),
            "frames": len(by_frame),
            "median_track_len": ls[len(ls) // 2] if ls else 0,
            "issues": len(issues),
            "issues_by_type": dict(Counter(i["type"] for i in issues)),
            "tracks_with_issues": len({i["track_id"] for i in issues}),
        },
        "issues": issues,
    }


def tracks_markdown(result, source):
    s = result["summary"]
    lines = [f"# Tracking QC report: `{source}`", "",
             f"- Frames: **{s['frames']}**, boxes: **{s['boxes']}**, tracks: **{s['tracks']}**",
             f"- Median track length: **{s['median_track_len']}** frames",
             f"- Issues: **{s['issues']}** across **{s['tracks_with_issues']}** tracks", "",
             "| Type | Count |", "|---|---|"]
    for k, v in sorted(s["issues_by_type"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} |")
    lines += ["", "## First 50 issues", "", "| Type | Track | Frame | Detail |", "|---|---|---|---|"]
    for i in result["issues"][:50]:
        lines.append(f"| {i['type']} | {i['track_id']} | {i['frame']} | {i['detail']} |")
    return "\n".join(lines) + "\n"
