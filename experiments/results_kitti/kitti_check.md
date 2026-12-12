# 3D cuboid checks on real KITTI frames

Frames: 000000, 000001, 000002; objects (DontCare excluded): 6

## Original human labels: per-object measurements

| frame | class | distance (m) | lidar points inside | IoU projected vs 2D box | bottom vs ground (m) |
|---|---|---|---|---|---|
| 000000 | Pedestrian | 8.6 | 376 | 0.889 | 0.06 |
| 000001 | Truck | 69.4 | 70 | 0.938 | None |
| 000001 | Car | 60.8 | 9 | 0.981 | -0.06 |
| 000001 | Cyclist | 46.1 | 18 | 0.96 | 0.09 |
| 000002 | Misc | 9.1 | 1351 | 0.969 | 0.13 |
| 000002 | Car | 34.5 | 67 | 0.973 | 0.18 |

Issues on original labels:

- none

## With injected errors

| frame | class | flagged as | detail |
|---|---|---|---|
| 000000 | Pedestrian | implausible_size | h=18.9 not in (1.0, 2.1) |
| 000000 | Pedestrian | box_2d_3d_mismatch | IoU 0.48 between projected cuboid and 2D box |
| 000001 | Truck | box_2d_3d_mismatch | IoU 0.50 between projected cuboid and 2D box |
| 000002 | Car | box_2d_3d_mismatch | IoU 0.03 between projected cuboid and 2D box |
