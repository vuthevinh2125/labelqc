# Review of the 19 flagged COCO128-seg polygons (`flagged_polygons.jpg`)

Checked by eye on the image. **label** = the outline is wrong, **shape ok** = the flag
fires on a real thin part or a genuinely tiny object, **unclear** = can't tell.
Judgement calls; re-check on the image.

| # | flag | image | class | verdict | note |
|---|---|---|---|---|---|
| 1 | spike | 000000000110 | dining table | unclear | tiny turn-back at the image edge |
| 2 | spike | 000000000143 | bird | shape ok | tail tip |
| 3 | spike | 000000000143 | bird | shape ok | tail tip |
| 4 | spike | 000000000149 | kite | unclear | kite only a few pixels wide |
| 5 | low_fill | 000000000201 | snowboard | shape ok | long thin board on a diagonal |
| 6 | self_intersection | 000000000309 | teddy bear | label | outline folds over itself at the top |
| 7 | spike | 000000000312 | elephant | unclear | long thin point down to the ground, maybe the trunk |
| 8 | spike | 000000000315 | umbrella | unclear | thin sliver of an umbrella between others |
| 9 | spike | 000000000357 | person | unclear | small far-away player |
| 10 | spike | 000000000389 | backpack | shape ok | shoulder strap |
| 11 | spike | 000000000443 | person | shape ok | finger |
| 12 | tiny_area | 000000000531 | sports ball | shape ok | ball far away |
| 13 | tiny_area | 000000000531 | tennis racket | shape ok | racket far away |
| 14 | spike | 000000000536 | cell phone | label | stray point pulls a long spike away from the phone |
| 15 | tiny_area | 000000000540 | traffic light | shape ok | far away |
| 16 | tiny_area | 000000000542 | tie | shape ok | small in the image |
| 17 | self_intersection | 000000000560 | sink | label | small fold on the rim |
| 18 | spike | 000000000599 | potted plant | shape ok | leaf tip |
| 19 | spike | 000000000599 | couch | unclear | small turn-back on a second piece |

**Totals:** label 3, shape ok 10, unclear 6.
