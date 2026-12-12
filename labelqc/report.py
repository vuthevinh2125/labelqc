"""Render results as Markdown."""


def checks_markdown(result, source):
    s = result["summary"]
    lines = [
        f"# Label QC report: `{source}`",
        "",
        f"- Images: **{s['images']}**",
        f"- Annotations: **{s['annotations']}**",
        f"- Issues found: **{s['issues']}**",
        f"- Class imbalance (max/min): **{s['imbalance_ratio']}**",
        "",
        "## Issues by type",
        "",
        "| Type | Count |",
        "|---|---|",
    ]
    for k, v in sorted(s["issues_by_type"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Class counts", "", "| Class | Annotations |", "|---|---|"]
    for k, v in sorted(s["class_counts"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} |")
    lines += ["", "## First 50 issues", "", "| Type | Image | Annotation | Detail |", "|---|---|---|---|"]
    for i in result["issues"][:50]:
        lines.append(f"| {i['type']} | {i['image_id']} | {i['annotation_id']} | {i['detail']} |")
    return "\n".join(lines) + "\n"


def agreement_markdown(result, source_a, source_b):
    s = result["summary"]
    lines = [
        f"# Agreement report: `{source_a}` vs `{source_b}`",
        "",
        f"IoU threshold: {s['iou_threshold']} — a pair agrees only if IoU ≥ threshold and the class matches.",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k in ["shared_images", "boxes_a", "boxes_b", "agreed", "class_mismatch",
              "precision_b_vs_a", "recall_b_vs_a", "f1_agreement", "mean_iou_agreed"]:
        lines.append(f"| {k} | {s[k]} |")
    lines += ["", "## Class confusion (matched boxes)", "", "| A | B | Count |", "|---|---|---|"]
    for row in result["confusion"]:
        mark = "" if row["a"] == row["b"] else " ⚠"
        lines.append(f"| {row['a']} | {row['b']}{mark} | {row['count']} |")
    lines += ["", "## Images with the most disagreement", "",
              "| Image | A boxes | B boxes | Agreed | Only A | Only B |", "|---|---|---|---|---|---|"]
    for r in result["worst_images"]:
        lines.append(f"| {r['image_id']} | {r['a']} | {r['b']} | {r['agreed']} | {r['only_a']} | {r['only_b']} |")
    return "\n".join(lines) + "\n"
