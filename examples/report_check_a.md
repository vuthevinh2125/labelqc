# Label QC report: `examples/annotator_a.json`

- Images: **40**
- Annotations: **160**
- Issues found: **9**
- Class imbalance (max/min): **6.15**

## Issues by type

| Type | Count |
|---|---|
| out_of_bounds | 3 |
| non_positive_size | 1 |
| tiny_box | 1 |
| unknown_category | 1 |
| missing_image | 1 |
| duplicate | 1 |
| unlabeled_image | 1 |

## Class counts

| Class | Annotations |
|---|---|
| car | 80 |
| pedestrian | 41 |
| motorbike | 25 |
| truck | 13 |
| <unknown:99> | 1 |

## First 50 issues

| Type | Image | Annotation | Detail |
|---|---|---|---|
| out_of_bounds | 1 | 1 | bbox=[1200, 100, 150, 80], image=1280x720 |
| non_positive_size | 1 | 2 | w=0, h=50 |
| tiny_box | 2 | 3 | w=2, h=40 |
| unknown_category | 2 | 4 | category_id 99 |
| out_of_bounds | 32 | 126 | bbox=[1105, 496, 176, 198], image=1280x720 |
| out_of_bounds | 37 | 150 | bbox=[881, 602, 263, 119], image=1280x720 |
| missing_image | 9999 | 164 | image_id 9999 not in images |
| duplicate | 4 | 163 | IoU 1.00 with annotation 11 |
| unlabeled_image | 40 | None |  |
