# Agreement report: `human labels` vs `YOLO11n pre-labels (conf>=0.25)`

IoU threshold: 0.5 — a pair agrees only if IoU ≥ threshold and the class matches.

| Metric | Value |
|---|---|
| shared_images | 128 |
| boxes_a | 929 |
| boxes_b | 608 |
| agreed | 471 |
| class_mismatch | 18 |
| precision_b_vs_a | 0.7747 |
| recall_b_vs_a | 0.507 |
| f1_agreement | 0.6129 |
| mean_iou_agreed | 0.8671 |

## Class confusion (matched boxes)

| A | B | Count |
|---|---|---|
| airplane | airplane | 5 |
| backpack | backpack | 2 |
| banana | cake ⚠ | 1 |
| baseball glove | baseball glove | 3 |
| bear | bear | 1 |
| bed | bed | 2 |
| bed | couch ⚠ | 1 |
| bench | bench | 3 |
| bicycle | bicycle | 1 |
| bird | bird | 16 |
| boat | boat | 2 |
| book | book | 3 |
| bottle | bottle | 5 |
| bowl | bowl | 20 |
| bowl | sink ⚠ | 1 |
| broccoli | broccoli | 2 |
| bus | bus | 4 |
| bus | truck ⚠ | 1 |
| cake | cake | 3 |
| cake | sandwich ⚠ | 1 |
| car | car | 9 |
| carrot | carrot | 11 |
| cat | cat | 4 |
| chair | chair | 20 |
| clock | clock | 7 |
| couch | couch | 4 |
| couch | person ⚠ | 2 |
| cup | bowl ⚠ | 1 |
| cup | cup | 11 |
| dining table | dining table | 8 |
| dog | dog | 7 |
| donut | donut | 14 |
| elephant | elephant | 16 |
| fork | fork | 1 |
| fork | pizza ⚠ | 1 |
| frisbee | frisbee | 4 |
| giraffe | giraffe | 7 |
| handbag | handbag | 1 |
| horse | horse | 2 |
| hot dog | hot dog | 2 |
| kite | kite | 3 |
| knife | knife | 7 |
| laptop | book ⚠ | 1 |
| laptop | laptop | 1 |
| microwave | microwave | 3 |
| motorcycle | bicycle ⚠ | 1 |
| motorcycle | motorcycle | 4 |
| oven | oven | 2 |
| person | person | 161 |
| pizza | pizza | 5 |
| potted plant | potted plant | 7 |
| refrigerator | refrigerator | 5 |
| remote | remote | 4 |
| sandwich | banana ⚠ | 1 |
| sandwich | hot dog ⚠ | 1 |
| sink | sink | 1 |
| skateboard | skateboard | 2 |
| skis | skis | 1 |
| snowboard | snowboard | 3 |
| spoon | spoon | 6 |
| sports ball | sports ball | 2 |
| stop sign | stop sign | 2 |
| suitcase | suitcase | 4 |
| teddy bear | dog ⚠ | 3 |
| teddy bear | teddy bear | 6 |
| tennis racket | tennis racket | 3 |
| tie | tie | 3 |
| toilet | toilet | 1 |
| toothbrush | toothbrush | 3 |
| traffic light | traffic light | 2 |
| train | train | 3 |
| truck | car ⚠ | 2 |
| truck | truck | 2 |
| tv | tv | 2 |
| umbrella | umbrella | 9 |
| vase | vase | 2 |
| wine glass | wine glass | 8 |
| zebra | zebra | 4 |

## Images with the most disagreement

| Image | A boxes | B boxes | Agreed | Only A | Only B |
|---|---|---|---|---|---|
| 38 | 42 | 24 | 19 | 23 | 5 |
| 34 | 40 | 9 | 5 | 35 | 4 |
| 53 | 38 | 17 | 14 | 24 | 3 |
| 44 | 33 | 15 | 12 | 21 | 3 |
| 106 | 16 | 27 | 13 | 3 | 14 |
| 31 | 22 | 11 | 4 | 18 | 7 |
| 22 | 24 | 16 | 13 | 10 | 2 |
| 48 | 20 | 5 | 2 | 18 | 3 |
| 101 | 20 | 1 | 1 | 19 | 0 |
| 127 | 20 | 3 | 3 | 17 | 0 |
