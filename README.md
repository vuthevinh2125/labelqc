# labelqc

Quality checks and annotator agreement for bounding-box labels in COCO format.
Pure Python 3, no dependencies.

Built as a personal practice project alongside data-labeling training: it automates
the QC steps of a labeling workflow (error checks, gold-set comparison,
inter-annotator agreement).

## What it does

**`check`**: finds errors in one annotation file:

| Check | Meaning |
|---|---|
| `out_of_bounds` | box extends past the image edge |
| `non_positive_size` | width or height ≤ 0 |
| `tiny_box` | shortest side below `--min-box-side` (default 4 px) |
| `unknown_category` | `category_id` not in `categories` |
| `missing_image` | annotation points at an image that doesn't exist |
| `malformed_bbox` | bbox missing or not 4 numbers |
| `duplicate` | same image and class, IoU ≥ `--duplicate-iou` (default 0.9) |
| `unlabeled_image` | image with no annotations |
| `class_imbalance` | largest/smallest declared class count > 10 |

**`agree`**: compares two files on the same images. Use it for annotator vs annotator,
or annotator vs gold set. Boxes are matched one-to-one per image by highest IoU; a pair
agrees only if IoU ≥ `--iou` (default 0.5) **and** the class matches. Reports
precision, recall, F1 agreement, mean IoU of agreed pairs, a class confusion table,
and the images with the most disagreement.

## Usage

```bash
python -m labelqc check annotations.json --out report
python -m labelqc agree annotator_a.json annotator_b.json --iou 0.5 --out agreement
```

Each command writes `report.md` (readable) and `report.json` (for scripts).
Without `--out` it prints Markdown to the terminal.

Export from CVAT or Label Studio as **COCO 1.0** to get a compatible file.

## Demo (synthetic data)

```bash
python examples/make_demo.py
python -m labelqc check examples/annotator_a.json
python -m labelqc agree examples/gold.json examples/annotator_b.json
```

`make_demo.py` generates **synthetic** labels (random boxes, 40 images) with errors
injected on purpose. The numbers it produces only demonstrate the tool; they are not
results on real data.

## Tests

```bash
python -m pytest -q
```

The tests check IoU and matching, that every injected error is detected, that a clean
file has no annotation errors, and that a noisier annotator scores lower against gold.

## Roadmap

- [ ] Run on a real labeled subset (e.g. a COCO or own-photo subset labeled in CVAT) and record the results here
- [ ] Polygon / segmentation masks
- [ ] Draw flagged boxes on images for visual review
- [ ] 3D cuboid checks (LiDAR)
