"""Build docs/index.html, a one-page dashboard of every experiment's results.

Every number on the page is read from the files in experiments/ at build time, so
re-running an experiment and then this script keeps the page in step.

Usage:
    python experiments/build_dashboard.py
"""
import json
import os
import re
import shutil
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
DOCS = os.path.join(ROOT, "docs")


def md_table(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("|") and not line.startswith("|---"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[0], rows[1:]


def verdicts(path, col):
    head, rows = md_table(path)
    i = head.index(col)
    return dict(Counter(r[i] for r in rows))


def load():
    d = {}
    d["sweep"] = json.load(open(os.path.join(EXP, "results", "threshold_sweep.json")))
    head, rows = md_table(os.path.join(EXP, "results", "recall_by_size_conf025.md"))
    d["size"] = [{"size": r[0], "n": int(r[1]), "found": int(r[2]), "recall": float(r[3])} for r in rows]
    chk = json.load(open(os.path.join(EXP, "results", "human_labels_check.json")))["summary"]
    d["coco_check"] = {"boxes": chk["annotations"], "images": chk["images"], "issues": chk["issues_by_type"],
                       "empty_classes": sum(1 for v in chk["class_counts"].values() if v == 0)}
    d["al"] = [json.loads(l) for l in open(os.path.join(EXP, "results_al", "rounds.jsonl"))]
    d["tracking"] = json.load(open(os.path.join(EXP, "results_tracking", "tracking_check.json")))["summary"]
    g = json.load(open(os.path.join(EXP, "results_tracking_gt", "tracking_vs_gt.json")))
    d["tracking_gt"] = {}
    for name in ("basic_checks", "with_mid_image"):
        d["tracking_gt"][name] = {k: sum(seq[name][k] for seq in g.values())
                                  for k in ("flags", "confirmed", "errors_caught", "errors")}
    d["tracking_gt"]["gt_flags"] = sum(seq["flags_on_ground_truth"]["flags"] for seq in g.values())
    d["tracking_gt"]["frames"] = sum(seq["frames"] for seq in g.values())
    d["noise"] = [json.loads(l) for l in open(os.path.join(EXP, "results_noise", "log.jsonl"))]
    k = json.load(open(os.path.join(EXP, "results_kitti", "kitti_check.json")))
    d["kitti"] = {"stats": k["clean"]["stats"], "clean_issues": len(k["clean"]["issues"]),
                  "injected": k["injected"]["issues"]}
    s = json.load(open(os.path.join(EXP, "results_suspects", "summary.json")))
    d["suspects"] = {
        "coco128": {**s["coco128"], "review": verdicts(os.path.join(EXP, "results_suspects", "coco128_review.md"), "verdict")},
        "pills": {**s["pills"], "review": verdicts(os.path.join(EXP, "results_suspects", "pills_review.md"), "verdict")},
    }
    p = json.load(open(os.path.join(EXP, "results_polygons", "polygon_check.json")))
    d["polygons"] = {"whole": p["without_splitting"], "split": p["with_splitting"],
                     "review": verdicts(os.path.join(EXP, "results_polygons", "review.md"), "verdict")}
    tests = open(os.path.join(ROOT, "tests", "test_labelqc.py"), encoding="utf-8").read()
    d["tests"] = len(re.findall(r"^def test_", tests, re.M))
    return d


IMAGES = [("results_tracking", "flagged_examples.jpg"), ("results", "flagged_tiny_boxes.jpg"),
          ("results_suspects", "coco128_top24.jpg"), ("results_suspects", "pills_top24.jpg"),
          ("results_polygons", "flagged_polygons.jpg")]


def main():
    os.makedirs(os.path.join(DOCS, "img"), exist_ok=True)
    for folder, name in IMAGES:
        shutil.copy(os.path.join(EXP, folder, name), os.path.join(DOCS, "img", name))
    data = json.dumps(load(), separators=(",", ":"))
    tpl = open(os.path.join(EXP, "dashboard_template.html"), encoding="utf-8").read()
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*DATA*/null", data))
    print("wrote docs/index.html")


if __name__ == "__main__":
    main()
