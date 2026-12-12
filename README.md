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

YOLO-format labels (one `.txt` per image) can be converted first:

```bash
python -m labelqc convert images/ labels/ --names classes.txt --out annotations.json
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

## Real-data experiment: human labels vs model pre-labels (COCO128)

Many labeling teams pre-label images with a model and have people correct them
(human-in-the-loop). This experiment measures how much of the human work such
pre-labels would cover, using real data.

- **Data:** COCO128, the first 128 images of COCO train2017 with the original human labels
  (929 boxes, 80 classes), as packaged by Ultralytics.
- **Pre-labels:** YOLO11n (pretrained on COCO), run on CPU.
- **Matching:** IoU ≥ 0.5 and the class must match.
- **Caveat:** YOLO11n was trained on COCO train2017, which includes these images, so these
  numbers are optimistic compared with new images.

Reproduce: `pip install ultralytics`, download
[coco128.zip](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip), then
`python experiments/coco128_prelabel.py path/to/coco128`. Full reports are in
[`experiments/results/`](experiments/results/).

**1. Checks on the human labels.** 7 issues: 4 tiny boxes (shortest side under 4 px, e.g.
1.8 × 1.9 px), 2 images with no labels, and strong class imbalance (`person` has 254 boxes;
9 of the 80 classes have none).

**2. Pre-labels vs human labels, by confidence threshold**

| conf ≥ | pre-label boxes | agreed | precision | recall | F1 | mean IoU |
|---|---|---|---|---|---|---|
| 0.10 | 985 | 570 | 0.579 | 0.614 | 0.596 | 0.842 |
| 0.25 | 608 | 471 | 0.775 | 0.507 | 0.613 | 0.867 |
| 0.40 | 459 | 406 | 0.885 | 0.437 | 0.585 | 0.881 |
| 0.50 | 380 | 355 | 0.934 | 0.382 | 0.542 | 0.894 |
| 0.70 | 245 | 237 | 0.967 | 0.255 | 0.404 | 0.915 |

**3. Recall by object size at conf ≥ 0.25** (COCO buckets: small < 32², medium < 96² px)

| size | human boxes | found | recall |
|---|---|---|---|
| small | 337 | 66 | 0.196 |
| medium | 281 | 153 | 0.544 |
| large | 311 | 252 | 0.810 |

**What this shows**

- Raising the threshold trades recall for precision: at 0.5, 93% of pre-labels are correct
  but they cover only 38% of the human boxes. F1 peaks around 0.25.
- Missed boxes are mostly small objects (20% recall vs 81% for large), so human review time
  should go to small objects first.
- At conf ≥ 0.25, 18 matched boxes had the wrong class (e.g. teddy bear → dog, truck → car):
  class review is still needed even when the box is right.

## Tests

```bash
python -m pytest -q
```

The tests check IoU and matching, that every injected error is detected, that a clean
file has no annotation errors, and that a noisier annotator scores lower against gold.

## Roadmap

- [x] Run on real labels (COCO128, see above)
- [ ] Inter-annotator agreement on images labeled by two people in CVAT / Label Studio
  (labeling pack and analysis ready: `experiments/make_labeling_pack.py`, `experiments/labeling_pack/`, `experiments/two_annotators.py`; the labeling itself has not been done yet)
- [ ] Polygon / segmentation masks
- [ ] Draw flagged boxes on images for visual review
- [ ] 3D cuboid checks (LiDAR)
