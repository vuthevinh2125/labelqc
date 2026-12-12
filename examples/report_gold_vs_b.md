# Agreement report: `examples/gold.json` vs `examples/annotator_b.json`

IoU threshold: 0.5 — a pair agrees only if IoU ≥ threshold and the class matches.

| Metric | Value |
|---|---|
| shared_images | 40 |
| boxes_a | 162 |
| boxes_b | 150 |
| agreed | 142 |
| class_mismatch | 7 |
| precision_b_vs_a | 0.9467 |
| recall_b_vs_a | 0.8765 |
| f1_agreement | 0.9103 |
| mean_iou_agreed | 0.7957 |

## Class confusion (matched boxes)

| A | B | Count |
|---|---|---|
| car | car | 70 |
| car | motorbike ⚠ | 2 |
| car | truck ⚠ | 1 |
| motorbike | car ⚠ | 1 |
| motorbike | motorbike | 23 |
| motorbike | pedestrian ⚠ | 1 |
| pedestrian | motorbike ⚠ | 1 |
| pedestrian | pedestrian | 37 |
| truck | motorbike ⚠ | 1 |
| truck | truck | 12 |

## Images with the most disagreement

| Image | A boxes | B boxes | Agreed | Only A | Only B |
|---|---|---|---|---|---|
| 3 | 6 | 6 | 5 | 0 | 0 |
| 9 | 6 | 6 | 5 | 0 | 0 |
| 14 | 6 | 6 | 5 | 1 | 1 |
| 27 | 6 | 6 | 5 | 0 | 0 |
| 29 | 5 | 5 | 3 | 0 | 0 |
| 36 | 6 | 6 | 5 | 0 | 0 |
| 22 | 6 | 6 | 6 | 0 | 0 |
| 28 | 5 | 5 | 4 | 0 | 0 |
| 30 | 6 | 5 | 5 | 1 | 0 |
| 8 | 5 | 5 | 5 | 0 | 0 |
