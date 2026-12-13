"""Compare tracker output with ground-truth tracks (CLEAR MOT-style matching).

Per frame, an object keeps the track it was matched to in the previous frame if the
boxes still overlap at IoU >= threshold; the rest are matched greedily by IoU. From
the matches this records the events that make a track wrong:

  - id_switch:    an object is now followed by a different track than before
  - track_hop:    a track now follows a different object than before
  - fragment:     an object that was tracked, then lost, is tracked again
  - false_pos:    a track box that matches no object
  - miss:         an object box that no track box matches

`flag_hits` then says which labelqc tracking flags land near such an event.
"""
from collections import defaultdict

from .geometry import iou


def match(gt_rows, hyp_rows, threshold=0.5):
    gt_by, hy_by = defaultdict(list), defaultdict(list)
    for r in gt_rows:
        gt_by[r["frame"]].append(r)
    for r in hyp_rows:
        hy_by[r["frame"]].append(r)
    events = []
    last_h_of_o, last_o_of_h, prev = {}, {}, {}
    tracked_before, lost = set(), set()
    for f in sorted(set(gt_by) | set(hy_by)):
        gs, hs = gt_by.get(f, []), hy_by.get(f, [])
        pairs, used_g, used_h = [], set(), set()
        # keep last frame's pairs that still overlap
        for i, g in enumerate(gs):
            h_id = prev.get(g["id"])
            if h_id is None:
                continue
            for j, h in enumerate(hs):
                if h["id"] == h_id and j not in used_h and iou(g["bbox"], h["bbox"]) >= threshold:
                    pairs.append((i, j))
                    used_g.add(i)
                    used_h.add(j)
                    break
        cand = sorted(((iou(g["bbox"], h["bbox"]), i, j) for i, g in enumerate(gs) for j, h in enumerate(hs)
                       if i not in used_g and j not in used_h), reverse=True)
        for v, i, j in cand:
            if v < threshold or i in used_g or j in used_h:
                continue
            pairs.append((i, j))
            used_g.add(i)
            used_h.add(j)
        prev = {}
        for i, j in pairs:
            o, h = gs[i]["id"], hs[j]["id"]
            prev[o] = h
            if o in last_h_of_o and last_h_of_o[o] != h:
                events.append({"type": "id_switch", "frame": f, "object": o, "track": h, "old_track": last_h_of_o[o]})
            if h in last_o_of_h and last_o_of_h[h] != o:
                events.append({"type": "track_hop", "frame": f, "object": o, "track": h, "old_object": last_o_of_h[h]})
            if o in lost:
                events.append({"type": "fragment", "frame": f, "object": o, "track": h})
                lost.discard(o)
            last_h_of_o[o], last_o_of_h[h] = h, o
            tracked_before.add(o)
        for i, g in enumerate(gs):
            if i not in used_g:
                events.append({"type": "miss", "frame": f, "object": g["id"], "track": last_h_of_o.get(g["id"])})
                if g["id"] in tracked_before:
                    lost.add(g["id"])
        for j, h in enumerate(hs):
            if j not in used_h:
                events.append({"type": "false_pos", "frame": f, "track": h["id"]})
    return events


SERIOUS = {"id_switch", "track_hop", "fragment", "false_pos"}


def flag_hits(flags, events, window=3):
    """For each flag, the serious events on the same track within +-window frames."""
    by_track = defaultdict(list)
    for e in events:
        if e["type"] not in SERIOUS:
            continue
        for t in {e.get("track"), e.get("old_track")} - {None}:
            by_track[t].append(e)
    out = []
    for fl in flags:
        f = fl["frame"]
        near = [e for e in by_track.get(fl["track_id"], [])
                if f is None or abs(e["frame"] - f) <= window]
        out.append({**fl, "confirmed_by": sorted({e["type"] for e in near})})
    return out
