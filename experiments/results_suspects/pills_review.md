# Review of the top 24 medical-pills flags (`pills_top24.jpg`)

Flags come from 2-fold cross-validation (each image checked by a YOLO11n that never saw
its labels; fold models scored mAP50 0.975 and 0.973 on the val set). Verdicts as in
`coco128_review.md`: **label**, **model**, **unclear**. Judgement calls; re-check on the image.

| # | flag | image | verdict | note |
|---|---|---|---|---|
| 1 | missing | c_deda60fd9a | model | coin next to the pills |
| 2 | missing | gv_tray_024 | model | paper cup |
| 3 | missing | gt_spill_080 | model | bottle cap |
| 4 | missing | gv_tray_036 | model | paper cup |
| 5 | missing | c_2bbee3f484 | model | empty blister cell |
| 6 | unlabeled by model | c_40f8a94f67 | unclear | overlapping clear capsules; box only partly fits one |
| 7 | unlabeled by model | c_40f8a94f67 | model | box fits a capsule; model missed it |
| 8 | unlabeled by model | c_40f8a94f67 | model | same as #7 |
| 9 | unlabeled by model | c_40f8a94f67 | unclear | box sits across two capsules |
| 10 | unlabeled by model | c_40f8a94f67 | unclear | box sits across two capsules |
| 11 | unlabeled by model | c_49dc3da536 | model | single red softgel, clearly a pill |
| 12 | unlabeled by model | c_4104c4fd87 | model | capsule in the bottle mouth, clearly a pill |
| 13 | missing | gt_spill_080 | label | pill coming out of the bottle is not labeled |
| 14 | missing | gt_blister_009 | model | empty blister cell |
| 15 | missing | c_44322ed164 | model | logo on the packet |
| 16 | missing | coco_000000211825 | model | small object at the image corner |
| 17 | missing | coco_000000056288 | model | yellow pepper |
| 18 | missing | coco_000000333772 | unclear | small white object on the mouse pad |
| 19 | missing | c_afff9a06fc | model | coin |
| 20 | missing | c_51dc7d4ff2 | model | empty blister cell |
| 21 | missing | c_0807d8c4f7 | model | printed foil |
| 22 | missing | c_2bbee3f484 | model | empty blister cell |
| 23 | missing | c_6e115b68e5 | model | palm of a hand |
| 24 | missing | c_c0476ec04b | model | picture of a pill printed on the box |

(`unlabeled by model` = `spurious_label` in the JSON: a human box no model box overlaps.)

**Totals:** label 1, model 19, unclear 4. The labels in this dataset look clean; the
confident "missing" flags are mostly look-alikes (coins, cups, empty blister cells), which
are useful as hard negatives for training rather than as label fixes.
