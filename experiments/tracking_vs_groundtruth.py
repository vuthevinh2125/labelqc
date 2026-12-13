"""Experiment: how often are tracking flags real errors? Checked against ground truth.

Data: the two MOT15 sequences bundled with py-motmetrics
(https://github.com/cheind/py-motmetrics/tree/develop/motmetrics/data):
TUD-Campus (71 frames) and TUD-Stadtmitte (179 frames), each with human
ground-truth tracks (gt.txt) and one tracker's output (test.txt). Frames are 640x480.

1. Run labelqc's tracking checks on the tracker output, with and without the
   mid-image start/end check.
2. Match tracker output to ground truth (labelqc.trackeval) to find the real
   errors: id switches, tracks hopping between people, broken tracks, false boxes.
3. Precision: share of flags with a real error on the same track within 3 frames.
   Recall: share of id switches, hops and fragments that have a flag within 3 frames.
4. Run the checks on the ground truth too (human labels).

Usage:
    python experiments/tracking_vs_groundtruth.py path/to/py-motmetrics/motmetrics/data \\
        --out experiments/results_tracking_gt
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labelqc.trackeval import SERIOUS, flag_hits, match  # noqa: E402
from labelqc.tracking import check_tracks, load_mot  # noqa: E402

SEQS = ["TUD-Campus", "TUD-Stadtmitte"]
SIZE = (640, 480)
WINDOW = 3


def recall(flags, events):
    keys = [e for e in events if e["type"] in {"id_switch", "track_hop", "fragment"}]
    hit = 0
    for e in keys:
        tracks = {e.get("track"), e.get("old_track")} - {None}
        if any(fl["track_id"] in tracks and fl["frame"] is not None and abs(fl["frame"] - e["frame"]) <= WINDOW
               for fl in flags):
            hit += 1
    return hit, len(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default="experiments/results_tracking_gt")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    result = {}
    for s in SEQS:
        gt = [r for r in load_mot(os.path.join(args.data, s, "gt.txt")) if r.get("conf", 1) >= 1]
        hyp = load_mot(os.path.join(args.data, s, "test.txt"))
        events = match(gt, hyp)
        seq = {"frames": len({r["frame"] for r in gt}), "gt_tracks": len({r["id"] for r in gt}),
               "tracker_tracks": len({r["id"] for r in hyp}),
               "events": dict(Counter(e["type"] for e in events))}
        for name, cfg in [("basic_checks", {}), ("with_mid_image", {"frame_size": SIZE})]:
            flags = check_tracks(hyp, cfg)["issues"]
            hits = flag_hits(flags, events, WINDOW)
            conf = [h for h in hits if h["confirmed_by"]]
            rh, rn = recall(flags, events)
            seq[name] = {"flags": len(flags), "by_type": dict(Counter(f["type"] for f in flags)),
                         "confirmed": len(conf),
                         "confirmed_by_type": dict(Counter(h["type"] for h in conf)),
                         "errors_caught": rh, "errors": rn, "flags_detail": hits}
        gt_flags = check_tracks(gt, {"frame_size": SIZE})["issues"]
        seq["flags_on_ground_truth"] = {"flags": len(gt_flags), "by_type": dict(Counter(f["type"] for f in gt_flags)),
                                        "detail": gt_flags}
        result[s] = seq
    with open(os.path.join(args.out, "tracking_vs_gt.json"), "w") as f:
        json.dump(result, f, indent=1)
    for s, r in result.items():
        print(s, {k: v for k, v in r.items() if k not in ("basic_checks", "with_mid_image", "flags_on_ground_truth")})
        for name in ("basic_checks", "with_mid_image"):
            x = r[name]
            print(f"  {name}: flags {x['flags']} {x['by_type']}, confirmed {x['confirmed']} {x['confirmed_by_type']}, "
                  f"errors caught {x['errors_caught']}/{x['errors']}")
        print("  on ground truth:", r["flags_on_ground_truth"]["flags"], r["flags_on_ground_truth"]["by_type"])


if __name__ == "__main__":
    main()
