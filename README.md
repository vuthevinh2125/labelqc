# labelqc

[![tests](https://github.com/vuthevinh2125/labelqc/actions/workflows/tests.yml/badge.svg)](https://github.com/vuthevinh2125/labelqc/actions/workflows/tests.yml)

Quality checks for labeled data: 2D boxes (COCO), segmentation polygons, video tracks
(MOT) and 3D cuboids (KITTI), plus agreement between annotators and experiments on model-assisted labeling.
The core needs only Python 3.10+; numpy, OpenCV and Ultralytics are optional extras.

**Results dashboard:** [vuthevinh2125.github.io/portfolio/labelqc](https://vuthevinh2125.github.io/portfolio/labelqc/)
(built into `docs/` from `experiments/` by `python experiments/build_dashboard.py`).

Built as a personal practice project alongside data-labeling training: it automates
the QC steps of a labeling workflow (error checks, gold-set comparison,
inter-annotator agreement) and tests where a model can save labeling work.

```bash
pip install "git+https://github.com/vuthevinh2125/labelqc"          # core
pip install "labelqc[viz,lidar] @ git+https://github.com/vuthevinh2125/labelqc"  # + drawing, 3D
```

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

**`tracks`**: checks tracking labels (MOT-style CSV `frame,id,x,y,w,h[,conf,class]`):
`gap` (track missing for more than 1 frame), `short_track` (under 5 frames), `jump`
(center moves more than one box size between frames), `size_jump` (area changes ×2.5),
`class_flip`, `duplicate_id_in_frame`, `duplicate_track` (two ids on the same object), and
with `--size WxH` also `mid_image_start` / `mid_image_end` (a track that begins or ends away
from the image edges, which often marks an id switch or a broken track).

**`cuboids`**: checks KITTI 3D labels (needs numpy): `implausible_size` per class,
`box_2d_3d_mismatch` (projected cuboid vs the 2D box, IoU < 0.7), `empty_cuboid` (no
lidar points inside within 60 m), `not_on_ground` (bottom more than 0.3 m from the local
ground estimated from lidar).

**`polygons`**: checks segmentation polygons (YOLO-seg): `too_few_points`, `tiny_area`
(< 16 px²), `out_of_bounds`, `self_intersection`, `spike` (outline turns back at < 10°),
`low_fill` (< 10% of its box). Objects in several pieces are often stored as one outline
joined by zero-width "bridges"; polygons are split at those first (`--no-split` to turn off).

**`suspects`**: ranks likely label errors from model predictions: `missing_label` (confident
model box with no human box), `spurious_label` (human box no model box overlaps), `wrong_class`
and `loose_box`. The model must not have been trained on the labels it checks (use
cross-validation).

**`agree`**: compares two files on the same images. Use it for annotator vs annotator,
or annotator vs gold set. Boxes are matched one-to-one per image by highest IoU; a pair
agrees only if IoU ≥ `--iou` (default 0.5) **and** the class matches. Reports
precision, recall, F1 agreement, mean IoU of agreed pairs, a class confusion table,
and the images with the most disagreement.

## Usage

```bash
labelqc check annotations.json --out report
labelqc check annotations.json --images images/ --viz flagged/   # draw flagged boxes
labelqc agree annotator_a.json annotator_b.json --iou 0.5 --out agreement
labelqc polygons images/ labels/ --names classes.txt
labelqc suspects labels.json predictions.json      # rank likely label errors
labelqc tracks tracks.csv --size 640x480
labelqc cuboids kitti/training
```

(`python -m labelqc ...` works too, without installing.)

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
- A flag is a reason to look, not proof of an error: two of the four tiny boxes are a 2 px
  knife and a 2 px tennis ball in the distance ([`flagged_tiny_boxes.jpg`](experiments/results/flagged_tiny_boxes.jpg)).

## Real-data experiment: label noise with known answers

`experiments/label_noise.py` damages the medical-pills training labels on purpose (fixed
seed), so every error is known: **drop20 / drop40** delete 20% / 40% of the boxes,
**shift30** moves 30% of the boxes by 30% of their size and resizes them by up to ±20%.
YOLO11n is fine-tuned on each version (15 epochs, 320 px, CPU) and scored on the untouched
validation labels. Then labelqc's `suspects`, with 2-fold cross-validation, looks for the
injected errors, so its precision and recall are exact rather than judged by eye.

**1. How much the errors hurt** (mAP on 112 clean validation images)

| training labels | boxes | mAP50 | mAP50-95 |
|---|---|---|---|
| clean | 4,704 | 0.980 | 0.769 |
| clean, second training seed | 4,704 | 0.982 | 0.782 |
| drop20 | 3,769 | 0.973 | 0.759 |
| drop40 | 2,861 | 0.970 | 0.747 |
| shift30 | 4,704 | 0.973 | 0.749 |

The same clean labels trained twice differ by 0.013 mAP50-95. drop20 (0.010 below the first
clean run) is within that spread; drop40 and shift30 are below both clean runs, by 0.019 to
0.034. So the damage is real but small: on this easy one-class dataset the model tolerates
these noise levels well, and one run per setting is not enough to rank them precisely.

**2. How many injected errors labelqc finds**

| noise | injected errors | flags | correct flags | precision | recall | precision of top 100 |
|---|---|---|---|---|---|---|
| drop20 (`missing_label` flags) | 935 deleted boxes | 826 | 780 | 94.4% | 83.4% | 98% |
| shift30 (`loose_box` + `spurious_label`) | 1,377 moved boxes | 1,152 | 1,053 | 91.4% | 76.5% | 91% |

A flag counts once per error: a missing_label flag is correct if it overlaps a deleted box
at IoU ≥ 0.5, a box flag is correct if it sits on a moved box. Compare the earlier reviews
by eye on real data: there the true errors are unknown; here the answer key is exact.

**3. Repair.** A simulated reviewer went through the 826 missing-label flags on drop20 and
accepted the 780 correct ones, adding the model's box. Retrained, the model scored mAP50-95
0.754 (drop20: 0.759): no measurable gain, which fits step 1: deleting 20% of the boxes cost
less than the run-to-run spread to begin with. The finding that carries over is
step 2: the flags are precise enough that a reviewer's time is well spent on them.

## Real-data experiment: segmentation polygons (COCO128-seg)

`experiments/check_polygons.py` runs `polygons` on the 929 human polygons of
[COCO128-seg](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip).

| | flags | polygons flagged | self-intersection | spike | low fill | tiny area |
|---|---|---|---|---|---|---|
| each polygon as one outline | 60 | 44 | 19 | 17 | 17 | 7 |
| split at bridges first | 19 | 19 | 2 | 12 | 1 | 4 |

- 82 of the 929 polygons are objects in several pieces (e.g. a giraffe split by another
  giraffe) joined by bridges. Splitting at bridges removed 41 of the 60 flags; the four
  self-intersections checked by eye before splitting were all bridges, not drawing errors.
- After splitting, all 19 flags were reviewed by eye
  ([`review.md`](experiments/results_polygons/review.md),
  [`flagged_polygons.jpg`](experiments/results_polygons/flagged_polygons.jpg)): 3 are real
  outline errors (a stray point pulling a long spike off a phone, two small folds), 10 fire on
  real thin parts or tiny objects (tails, straps, a distant ball), 6 are unclear.
- A format detail mattered more than any threshold: checked as they come, merged polygons
  would have added 41 flags for reviewers to look at.

## Real-data experiment: QC of auto-generated tracks (video)

Video is often pre-labeled with a detector plus a tracker, and people fix the tracks.
`experiments/track_video.py` tracks people in OpenCV's sample street video
([vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi), 795 frames,
768×576) with YOLO11n + ByteTrack and runs `tracks` on the result.

| frames | boxes | tracks | median track length | issues | tracks with issues |
|---|---|---|---|---|---|
| 795 | 4,520 | 35 | 95 frames | 44 | 22 |

Issues: 39 gaps (2 to 19 missing frames), 4 short tracks, 1 size jump. Two flagged cases
checked by eye ([`flagged_examples.jpg`](experiments/results_tracking/flagged_examples.jpg)):
track 31 comes back after a 19-frame gap with one box around two people walking together,
and track 15's box grows ×2.5 when two people overlap. Both are occlusion problems a
reviewer would need to fix. This video has no ground truth; see the next section for a
measurement on sequences that do.

## Real-data experiment: tracking flags checked against ground truth

`experiments/tracking_vs_groundtruth.py` uses the two MOT15 sequences bundled with
[py-motmetrics](https://github.com/cheind/py-motmetrics/tree/develop/motmetrics/data)
(TUD-Campus, 71 frames; TUD-Stadtmitte, 179 frames), each with human ground-truth tracks and
one tracker's output. Tracker output is matched to ground truth (IoU ≥ 0.5, CLEAR MOT-style)
to find the real errors: id switches, tracks hopping between people, broken tracks. A flag
counts as confirmed if a real error hits the same track within 3 frames.

| checks on the tracker output | flags | confirmed | id switches, hops and breaks with a flag nearby |
|---|---|---|---|
| gaps, jumps, size jumps, short tracks … | 0 | – | 0 of 35 |
| + mid-image start / end | 23 | 17 (74%) | 17 of 35 (49%) |

- The basic checks found nothing: this tracker never leaves gaps; it starts a new id instead.
  That is why the mid-image check was added: a person does not appear from nowhere in the
  middle of the frame, so a track that starts or ends there is suspicious.
- For comparison, track starts and ends at the image edge (not flagged) were near a real
  error 5 times out of 11 (45%), so the check sharpens the signal but is not proof.
- On the human ground truth the same checks raised 2 flags (both mid-image), so they rarely
  fire on clean labels. Loading these files also exposed a bug, now fixed: MOT15 files keep
  3D world coordinates where newer files keep the class, which made every ground-truth track
  look like it changed class.
- Two short sequences and one tracker: a first measurement, not a general one.

## Real-data experiment: 3D cuboid checks (KITTI)

`experiments/kitti_cuboids.py` runs `cuboids` on the 3 KITTI training frames (image,
lidar, calibration, human labels) bundled in
[kitti_object_vis](https://github.com/kuixu/kitti_object_vis), then injects three typical
mistakes into copies of the labels.

- **Original labels (6 objects, 8.6–69.4 m away):** no issues. Projected cuboids match the
  2D boxes at IoU 0.89–0.98; 9 to 1,351 lidar points inside each box; box bottoms within
  0.18 m of the lidar ground where it could be estimated.
- **Injected errors:** all 3 flagged. Pedestrian height 18.9 m instead of 1.89 →
  `implausible_size` and `box_2d_3d_mismatch` (IoU 0.48); truck lifted 1 m →
  `box_2d_3d_mismatch` (IoU 0.50); car shifted 2 m sideways → `box_2d_3d_mismatch` (IoU 0.03).
- **Limits:** the shifted car still had 22 lidar points inside (down from 67), so the
  empty-box check alone would miss it; the truck at 69 m had too few ground points for the
  ground check. Six objects is a tiny sample: this shows the checks work, not how often they
  fire on a full dataset.

## Real-data experiment: active learning (which images to label first)

`experiments/active_learning.py` simulates a labeling team on the Ultralytics
[medical-pills](https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip)
dataset (395 train / 112 val images, one class `pill`, which is not a COCO class: the
COCO-pretrained YOLO11n scores mAP50 0.001 on it before any pill labels). Start with 16
labeled images, then 4 rounds of 16 more, chosen either at random or by **uncertainty**
(images whose detections have confidence nearest 0.5, or no detections). Each round
fine-tunes YOLO11n from the COCO weights (20 epochs, 416 px, CPU) and scores it on all 112
validation images. Two seeds; the existing human labels stand in for the labeling team.

mAP50-95 on the validation set, mean of 2 seeds (boxes labeled in brackets):

| images labeled | random | uncertainty |
|---|---|---|
| 16 | 0.208 (168) | 0.208 (168) |
| 32 | 0.546 (368.5) | 0.602 (442) |
| 48 | 0.606 (536) | 0.689 (634) |
| 64 | 0.646 (675) | 0.725 (708.5) |
| 80 | 0.643 (886) | 0.718 (816) |

![active learning curves](experiments/results_al/active_learning.png)

**What this shows**

- In both seeds, 48 images chosen by uncertainty beat 80 random images
  (mAP50-95 0.673 vs 0.629 and 0.705 vs 0.658), with fewer boxes to draw (629 vs 863 and
  639 vs 909).
- Uncertain images contain more pills, so counted per box the gain is smaller than per
  image: around 600–700 boxes, uncertainty is ahead by about 0.04–0.08 mAP50-95.
- Limits: one small single-class dataset, two seeds, short CPU training. It shows the
  method and the size of the effect here, not a general result. Raw numbers:
  [`experiments/results_al/rounds.jsonl`](experiments/results_al/rounds.jsonl).

## Real-data experiment: finding label errors with a model

`experiments/find_label_errors.py` runs `suspects` on two real datasets, then the top 24
flags of each were reviewed by eye. Every verdict is in a table next to the images, so it
can be re-checked: [`coco128_review.md`](experiments/results_suspects/coco128_review.md),
[`pills_review.md`](experiments/results_suspects/pills_review.md).

| dataset | model | human boxes | flags | top 24: label problem / model wrong / unclear |
|---|---|---|---|---|
| COCO128 | YOLO11m, pretrained on COCO | 929 | 227 | 8 / 4 / 12 |
| medical-pills | YOLO11n, 2-fold cross-validation (mAP50 0.975, 0.973) | 5,594 | 165 | 1 / 19 / 4 |

**What this shows**

- On COCO128 the flags found real problems: a vessel sink labeled as a bowl, one seat
  labeled both bench and chair, a sink box covering the whole counter, and unlabeled
  objects (a mug, a microwave, a donut). 8 of the top 24 flags point to 6 distinct problems.
- On medical-pills the labels look clean: the confident "missing" flags are look-alikes
  (coins, paper cups, empty blister cells). Those images are more useful as hard negatives
  for training than as label fixes.
- So the ranking saves review time on a noisy dataset, but on a clean one most flags are
  model mistakes; someone still has to look. YOLO11m has seen COCO128's labels in training,
  so its COCO128 flags are conservative.

## Tests

```bash
python -m pytest -q
```

The tests check IoU and matching, that every injected error is detected, that a clean
file has no annotation errors, that a noisier annotator scores lower against gold, YOLO
conversion, aligning Label Studio exports by file name, tracking checks, cuboid
geometry, label-error flags, polygon checks, track matching and MOT15 loading. GitHub Actions runs them on Python 3.10, 3.12 and 3.13.

## Roadmap

- [x] Run on real labels (COCO128, see above)
- [ ] Inter-annotator agreement on images labeled by two people in CVAT / Label Studio
  (labeling pack and analysis ready: `experiments/make_labeling_pack.py`, `experiments/labeling_pack/`, `experiments/two_annotators.py`; the labeling itself has not been done yet)
- [x] Draw flagged boxes on images (`--viz`)
- [x] Tracking checks, run on a real video
- [x] 3D cuboid checks, run on real KITTI frames
- [x] Active learning experiment
- [x] Rank likely label errors with a model, reviewed on two real datasets
- [x] Label noise with known answers: impact on the model, detection precision/recall, repair
- [x] Polygon checks, run on real COCO polygons
- [x] Tracking flags checked against human ground truth (two MOT15 sequences)
