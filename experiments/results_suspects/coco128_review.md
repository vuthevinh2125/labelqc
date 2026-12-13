# Review of the top 24 COCO128 flags (`coco128_top24.jpg`)

Each flag was checked by eye on the image. Verdicts:
**label** = the human label looks wrong or incomplete, **model** = the model is wrong and
the label is fine, **unclear** = can't tell from the image or it is a matter of definition.
These are judgement calls; the images are in `coco128_top24.jpg` so anyone can re-check.

| # | flag | image | verdict | note |
|---|---|---|---|---|
| 1 | spurious handbag | 000000000127 | unclear | dark bag behind the cake; box looks larger than the bag |
| 2 | spurious sink | 000000000208 | label | sink box covers almost the whole counter, not just the basin |
| 3 | spurious cup | 000000000397 | unclear | object at the image edge, barely visible |
| 4 | spurious bench | 000000000623 | label | same wicker seat labeled twice, as bench and as chair |
| 5 | spurious chair | 000000000623 | label | same object as #4 |
| 6 | missing person | 000000000531 | model | photographer's shadow, not a person |
| 7 | missing cup | 000000000113 | label | mug on the wall shelf is not labeled |
| 8 | sandwich vs hot dog | 000000000321 | unclear | sub roll in a hot-dog bun; definition question |
| 9 | cup vs bowl | 000000000332 | unclear | small sauce dish |
| 10 | missing handbag | 000000000315 | unclear | green item on a beach chair, could be a bag or a towel |
| 11 | missing bottle | 000000000142 | model | milk carton, not a bottle |
| 12 | spurious airplane | 000000000247 | model | wing of a second plane at the top edge; label is fine |
| 13 | missing chair | 000000000315 | unclear | partly visible beach chairs in a crowded scene |
| 14 | missing microwave | 000000000294 | unclear | object cut off at the left edge |
| 15 | missing microwave | 000000000294 | label | microwave under the counter is not labeled |
| 16 | missing bottle | 000000000436 | unclear | dark object on the floor |
| 17 | bowl vs sink | 000000000590 | label | vessel sink labeled as bowl |
| 18 | missing person | 000000000208 | model | toy lizard |
| 19 | missing sink | 000000000208 | label | the real sink; same cause as #2 |
| 20 | missing donut | 000000000438 | label | one donut in the box is not labeled |
| 21 | laptop vs book | 000000000384 | unclear | tiny object in a dark room |
| 22 | loose giraffe | 000000000144 | unclear | box spans more than one giraffe; may be a group label |
| 23 | loose person | 000000000368 | unclear | child partly hidden by another child |
| 24 | loose person | 000000000308 | unclear | person cut off at the bottom edge |

**Totals:** label 8 (6 distinct problems: #2/#19 and #4/#5 are the same issue), model 4, unclear 12.
