import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples"))

from labelqc.agreement import compare  # noqa: E402
from labelqc.checks import run_checks  # noqa: E402
from labelqc.coco import CocoDataset  # noqa: E402
from labelqc.geometry import greedy_match, iou  # noqa: E402
import make_demo  # noqa: E402


def test_iou_basics():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)
    assert iou([0, 0, 0, 10], [0, 0, 10, 10]) == 0.0


def test_greedy_match_is_one_to_one():
    a = [[0, 0, 10, 10], [100, 100, 10, 10]]
    b = [[1, 1, 10, 10], [0, 0, 10, 10]]
    matches, ua, ub = greedy_match(a, b)
    assert len(matches) == 1 and matches[0][:2] == (0, 1)
    assert ua == [1] and ub == [0]


def test_every_injected_error_is_found():
    gold, a, _, injected = make_demo.build()
    res = run_checks(CocoDataset(a))
    found = {}
    for issue in res["issues"]:
        key = issue["image_id"] if issue["type"] == "unlabeled_image" else issue["annotation_id"]
        found.setdefault(issue["type"], set()).add(key)
    for kind, ids in injected.items():
        assert set(ids) <= found.get(kind, set()), f"{kind} not detected"


def test_clean_gold_has_no_annotation_errors():
    gold, _, _, _ = make_demo.build()
    res = run_checks(CocoDataset(gold))
    bad = {"out_of_bounds", "non_positive_size", "unknown_category", "missing_image", "malformed_bbox"}
    assert not [i for i in res["issues"] if i["type"] in bad]


def test_identical_files_agree_fully():
    gold, _, _, _ = make_demo.build()
    res = compare(CocoDataset(gold), CocoDataset(gold))
    assert res["summary"]["f1_agreement"] == 1.0
    assert res["summary"]["mean_iou_agreed"] == 1.0


def test_class_swap_counts_as_mismatch():
    base = {"images": [{"id": 1, "width": 100, "height": 100}],
            "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "truck"}]}
    a = CocoDataset({**base, "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 50, 50]}]})
    b = CocoDataset({**base, "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [0, 0, 50, 50]}]})
    s = compare(a, b)["summary"]
    assert s["agreed"] == 0 and s["class_mismatch"] == 1 and s["f1_agreement"] == 0.0


def test_noisier_annotator_agrees_less_with_gold():
    gold, a, b, _ = make_demo.build()
    fa = compare(CocoDataset(gold), CocoDataset(a))["summary"]["f1_agreement"]
    fb = compare(CocoDataset(gold), CocoDataset(b))["summary"]["f1_agreement"]
    assert fa > fb


def test_yolo_to_coco(tmp_path):
    import struct
    import zlib
    from labelqc.yolo import yolo_to_coco

    def png(path, w, h):
        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
        raw = b"".join(b"\x00" + b"\x00" * w for _ in range(h))
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                         + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

    (tmp_path / "img").mkdir()
    (tmp_path / "lbl").mkdir()
    png(tmp_path / "img" / "a.png", 200, 100)
    png(tmp_path / "img" / "b.png", 50, 50)
    (tmp_path / "lbl" / "a.txt").write_text("1 0.5 0.5 0.5 0.4\n")
    d = yolo_to_coco(str(tmp_path / "img"), str(tmp_path / "lbl"), ["car", "person"])
    assert [i["width"] for i in d["images"]] == [200, 50]
    assert len(d["annotations"]) == 1
    a = d["annotations"][0]
    assert a["category_id"] == 1 and a["bbox"] == [50.0, 30.0, 100.0, 40.0]


def test_align_to_matches_by_file_name():
    from labelqc.coco import align_to
    ref = CocoDataset({"images": [{"id": 1, "file_name": "000000000009.jpg", "width": 100, "height": 100}],
                       "categories": [{"id": 0, "name": "person"}], "annotations": []})
    other = CocoDataset({
        "images": [{"id": 7, "file_name": "images/1a2b3c4d-000000000009.jpg", "width": 100, "height": 100},
                   {"id": 8, "file_name": "images/deadbeef-other.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 0, "name": "car"}, {"id": 1, "name": "person"}],
        "annotations": [{"id": 1, "image_id": 7, "category_id": 1, "bbox": [0, 0, 10, 10]},
                        {"id": 2, "image_id": 7, "category_id": 0, "bbox": [0, 0, 10, 10]},
                        {"id": 3, "image_id": 8, "category_id": 1, "bbox": [0, 0, 10, 10]}]})
    out = align_to(ref, other, keep_classes={"person"})
    assert list(out.images) == [1]
    assert [(a["image_id"], out.category_name(a["category_id"])) for a in out.annotations] == [(1, "person")]


def test_tracking_checks_find_known_problems():
    from labelqc.tracking import check_tracks
    rows = []
    for f in range(1, 21):                       # clean track 1
        rows.append({"frame": f, "id": 1, "bbox": [10 + f, 10, 20, 40], "cls": "person"})
    for f in list(range(1, 6)) + list(range(12, 21)):   # track 2 has a 6-frame gap
        rows.append({"frame": f, "id": 2, "bbox": [200 + f, 10, 20, 40], "cls": "person"})
    rows.append({"frame": 10, "id": 3, "bbox": [400, 10, 20, 40]})   # short track
    rows.append({"frame": 11, "id": 3, "bbox": [400, 10, 20, 40]})
    for f in range(1, 11):                       # track 4 jumps at frame 6, flips class
        x = 600 if f < 6 else 900
        rows.append({"frame": f, "id": 4, "bbox": [x, 100, 20, 40], "cls": "person" if f < 8 else "car"})
    for f in range(1, 6):                        # track 5 duplicates track 1
        rows.append({"frame": f, "id": 5, "bbox": [10 + f, 10, 20, 41], "cls": "person"})
    res = check_tracks(rows)
    kinds = {(i["type"], i["track_id"]) for i in res["issues"]}
    assert ("gap", 2) in kinds
    assert ("short_track", 3) in kinds
    assert ("jump", 4) in kinds
    assert ("class_flip", 4) in kinds
    assert ("duplicate_track", 5) in kinds
    assert not any(t == 1 for _, t in kinds)


def test_cuboid_geometry_and_checks():
    np = pytest.importorskip("numpy")
    from labelqc.cuboid import check_frame, points_in_box, project_box
    calib = {"P2": np.array([[700.0, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]]),
             "R0": np.eye(4), "Tr": np.eye(4)}
    car = {"index": 0, "type": "Car", "truncated": 0.0, "hwl": [1.5, 1.8, 4.0],
           "xyz": [0.0, 1.6, 20.0], "ry": 0.3}
    proj = project_box(car, calib)
    car["bbox2d"] = proj
    rng = np.random.default_rng(0)
    inside = np.column_stack([rng.uniform(-1.5, 1.5, 200), rng.uniform(0.2, 1.5, 200), rng.uniform(19, 21, 200)])
    ground = np.column_stack([rng.uniform(-5, 5, 400), np.full(400, 1.6), rng.uniform(15, 25, 400)])
    pts = np.vstack([inside[points_in_box(car, inside)], ground])
    issues, stats = check_frame([car], calib, pts, None)
    assert issues == [] and stats[0]["lidar_points"] > 50
    assert abs(stats[0]["ground_offset_m"]) < 0.05
    bad = dict(car, hwl=[15.0, 1.8, 4.0], xyz=[0.0, 0.6, 20.0])
    kinds = {i["type"] for i in check_frame([bad], calib, pts, (1240, 375))[0]}
    assert {"implausible_size", "not_on_ground", "box_2d_3d_mismatch"} <= kinds


def test_find_suspects_flags_each_kind():
    from labelqc.suspects import find_suspects
    cats = [{"id": 0, "name": "sink"}, {"id": 1, "name": "bowl"}, {"id": 2, "name": "cup"}]
    img = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    human = CocoDataset({"images": img, "categories": cats, "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 100, 50]},    # model says sink
        {"id": 2, "image_id": 1, "category_id": 2, "bbox": [400, 300, 150, 150]},  # model sees nothing
        {"id": 3, "image_id": 1, "category_id": 2, "bbox": [200, 10, 100, 100]},   # loose: model box shifted
    ]})
    pred = CocoDataset({"images": img, "categories": cats, "annotations": [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [12, 10, 98, 50], "score": 0.9},
        {"id": 2, "image_id": 1, "category_id": 2, "bbox": [240, 30, 100, 100], "score": 0.8},
        {"id": 3, "image_id": 1, "category_id": 2, "bbox": [10, 300, 60, 60], "score": 0.85},  # unlabeled cup
    ]})
    kinds = {s["type"]: s for s in find_suspects(human, pred)}
    assert kinds["wrong_class"]["model_class"] == "sink"
    assert kinds["spurious_label"]["annotation_id"] == 2
    assert kinds["loose_box"]["annotation_id"] == 3
    assert kinds["missing_label"]["class"] == "cup"
    assert len(kinds) == 4


def test_polygon_checks_and_bridge_split():
    from labelqc.polygon import check_polygon, split_parts
    square = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert check_polygon(square, 200, 200) == []
    bow = [(0, 0), (100, 100), (100, 0), (0, 100)]              # bow-tie folds over itself
    assert any(k == "self_intersection" for k, _ in check_polygon(bow, 200, 200))
    spiky = [(0, 0), (100, 0), (100, 100), (50, 100), (52, 300), (48, 100), (0, 100)]
    assert any(k == "spike" for k, _ in check_polygon(spiky, 400, 400))
    assert [k for k, _ in check_polygon([(0, 0), (3, 0), (3, 3)], 10, 10)] == ["tiny_area"]
    assert any(k == "out_of_bounds" for k, _ in check_polygon([(-20, 0), (50, 0), (50, 50)], 100, 100))
    # two squares joined by a bridge (walk over, trace the second, walk back)
    a, b = [(0, 0), (40, 0), (40, 40), (0, 40)], [(100, 0), (140, 0), (140, 40), (100, 40)]
    merged = a[:2] + [b[0]] + b[1:] + [b[0]] + a[1:]
    parts = split_parts(merged)
    assert sorted(len(p) for p in parts) == [4, 4]
    assert check_polygon(merged, 200, 200) == []


def test_track_matching_finds_switches_and_mid_image_flags():
    from labelqc.trackeval import flag_hits, match
    from labelqc.tracking import check_tracks
    gt, hyp = [], []
    for f in range(1, 21):                       # one person walks across the middle
        b = [100 + 10 * f, 200, 40, 100]
        gt.append({"frame": f, "id": 1, "bbox": b})
        hyp.append({"frame": f, "id": 7 if f <= 10 else 8, "bbox": b})   # tracker switches id at frame 11
    ev = match(gt, hyp)
    assert [e["type"] for e in ev] == ["id_switch"]
    assert ev[0]["frame"] == 11 and ev[0]["track"] == 8 and ev[0]["old_track"] == 7
    flags = check_tracks(hyp, {"frame_size": (640, 480)})["issues"]
    kinds = {(f["type"], f["track_id"]) for f in flags}
    assert ("mid_image_end", 7) in kinds and ("mid_image_start", 8) in kinds
    assert all(h["confirmed_by"] == ["id_switch"] for h in flag_hits(flags, ev))


def test_mot15_world_columns_are_not_a_class(tmp_path):
    from labelqc.tracking import check_tracks, load_mot
    p = tmp_path / "gt.txt"
    p.write_text("".join(f"{f},1,10,10,20,40,1,{f * 0.1:.2f},{f * 0.2:.2f},0\n" for f in range(1, 8)))
    rows = load_mot(str(p))
    assert all("cls" not in r for r in rows)
    assert check_tracks(rows)["issues"] == []
