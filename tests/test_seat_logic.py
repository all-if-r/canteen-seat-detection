"""Unit tests for src/seat_logic.py and src/smoothing.py."""

from __future__ import annotations

import pytest

from src.seat_logic import Detection, evaluate_frame_seats
from src.smoothing import TemporalSmoother
from src.zones import ZoneConfig, validate_zone_dict


def _make_zones() -> ZoneConfig:
    """Create a 300 cm, 6-seat bench mapped linearly: x in [100, 700] -> cm in [0, 300]."""
    data = {
        "camera_id": "synthetic_cam",
        "image_size": [1000, 600],
        "benches": [
            {
                "id": "A1",
                "corners": [[100, 450], [700, 450], [700, 350], [100, 350]],
                "length_cm": 300,
                "capacity": 6,
            }
        ],
        "tables": [
            {
                "id": "T1",
                "polygon": [[100, 350], [700, 350], [700, 220], [100, 220]],
                "benches": ["A1"],
            }
        ],
    }
    return validate_zone_dict(data, strict=True)


def _det_at_cm(
    class_name: str,
    center_cm: float,
    width_cm: float = 30.0,
    y_bottom: float = 400.0,
    confidence: float = 0.9,
) -> Detection:
    """Build a synthetic Detection whose bottom-center lands at ``center_cm`` on bench A1."""
    # 2 pixels per cm, origin at x = 100
    cx = 100.0 + center_cm * 2.0
    half_w = width_cm  # (width_cm * 2 px/cm) / 2
    return Detection(
        class_name=class_name,
        confidence=confidence,
        xyxy=(cx - half_w, y_bottom - 80.0, cx + half_w, y_bottom),
    )


def test_empty_bench_all_methods() -> None:
    """An empty bench has full capacity free under gap, slot, and capacity methods."""
    zones = _make_zones()
    for method in ("gap", "slot", "capacity"):
        res = evaluate_frame_seats([], zones, method=method)
        bench = res.benches["A1"]
        assert bench.free == 6
        assert bench.occupied == 0
        assert bench.reserved == 0
        assert bench.status == "free"
        assert res.total_free == 6
        assert res.tables["T1"].needs_cleaning is False


def test_full_bench_all_methods() -> None:
    """Six evenly spaced people fill a 6-seat bench completely."""
    zones = _make_zones()
    people = [_det_at_cm("person", c) for c in (25, 75, 125, 175, 225, 275)]

    for method in ("gap", "slot", "capacity"):
        res = evaluate_frame_seats(people, zones, method=method)
        bench = res.benches["A1"]
        assert bench.free == 0
        assert bench.occupied == 6
        assert bench.reserved == 0
        assert bench.status == "occupied"


def test_one_reserved_item() -> None:
    """A single belonging placed on an empty bench marks a reservation and reduces free seats."""
    zones = _make_zones()
    # Belonging at 25 cm (near left edge): blocks ~[12.5, 37.5] -> left gap 12.5 (0 seats), right gap 262.5 (5 seats)
    item = [_det_at_cm("belonging", center_cm=25.0, width_cm=20.0)]

    gap_res = evaluate_frame_seats(item, zones, method="gap")
    assert gap_res.benches["A1"].free == 5
    assert gap_res.benches["A1"].occupied == 0
    assert gap_res.benches["A1"].reserved == 1
    assert gap_res.benches["A1"].status == "reserved"
    assert len(gap_res.benches["A1"].intervals) == 1
    assert gap_res.benches["A1"].intervals[0].kind == "reserved"

    slot_res = evaluate_frame_seats(item, zones, method="slot")
    assert slot_res.benches["A1"].free == 5
    assert slot_res.benches["A1"].reserved == 1
    assert slot_res.benches["A1"].slot_statuses[0] == "reserved"

    cap_res = evaluate_frame_seats(item, zones, method="capacity")
    assert cap_res.benches["A1"].free == 5
    assert cap_res.benches["A1"].reserved == 1


def test_person_at_bench_edge() -> None:
    """A person sitting right at the edge (0 cm) blocks [0, 25], leaving 275 cm -> 5 free seats."""
    zones = _make_zones()
    edge_person = [_det_at_cm("person", center_cm=0.0)]
    res = evaluate_frame_seats(edge_person, zones, method="gap")
    bench = res.benches["A1"]
    assert bench.occupied == 1
    assert bench.free == 5
    assert bench.intervals[0].start_cm == pytest.approx(0.0, abs=1e-2)
    assert bench.intervals[0].end_cm == pytest.approx(25.0, abs=1e-2)


def test_detection_outside_all_benches_is_ignored() -> None:
    """People or items whose footprints fall outside every bench polygon are ignored."""
    zones = _make_zones()
    outside = [
        Detection("person", 0.95, (10, 10, 60, 120)),
        Detection("belonging", 0.85, (800, 400, 860, 480)),
    ]
    res = evaluate_frame_seats(outside, zones, method="gap")
    assert res.benches["A1"].free == 6
    assert res.benches["A1"].occupied == 0
    assert res.benches["A1"].reserved == 0


def test_overlapping_people_and_item_next_to_person() -> None:
    """Overlapping people merge intervals cleanly; a bag overlapping a person is not counted as reserved."""
    zones = _make_zones()
    dets = [
        _det_at_cm("person", center_cm=140.0),  # [115, 165]
        _det_at_cm("person", center_cm=160.0),  # [135, 185] -> merged [115, 185]
        _det_at_cm("belonging", center_cm=150.0, width_cm=20.0),  # overlaps person -> not reserved
    ]
    res = evaluate_frame_seats(dets, zones, method="gap")
    bench = res.benches["A1"]
    # Left gap: 115 cm -> 2 seats; Right gap: 115 cm -> 2 seats => 4 free seats
    assert bench.free == 4
    assert bench.occupied == 2
    assert bench.reserved == 0
    assert len(bench.intervals) == 1
    assert bench.intervals[0].kind == "occupied"


def test_table_needs_cleaning_rule() -> None:
    """Tableware triggers needs_cleaning only when no person is on linked benches."""
    zones = _make_zones()
    plate = Detection("tableware", 0.88, (350, 240, 410, 290))  # bottom-center (380, 290) inside T1

    # No people -> needs cleaning
    res_dirty = evaluate_frame_seats([plate], zones, method="gap")
    assert res_dirty.tables["T1"].needs_cleaning is True
    assert res_dirty.tables["T1"].status == "needs_cleaning"

    # Person sitting on A1 -> NOT needs cleaning (still eating)
    person = _det_at_cm("person", center_cm=150.0)
    res_eating = evaluate_frame_seats([plate, person], zones, method="gap")
    assert res_eating.tables["T1"].needs_cleaning is False
    assert res_eating.tables["T1"].status == "occupied"


def test_temporal_smoothing_ignores_short_blip_and_accepts_persistent_change() -> None:
    """A 1-second passer-by blip is ignored; a state lasting >= 3 seconds is adopted."""
    zones = _make_zones()
    smoother = TemporalSmoother(smoothing_seconds=3.0)

    empty_raw = evaluate_frame_seats([], zones, method="gap")
    person_raw = evaluate_frame_seats([_det_at_cm("person", 150.0)], zones, method="gap")

    # t=0.0: initialized as empty (6 free)
    s0 = smoother.update(empty_raw, timestamp=0.0)
    assert s0.benches["A1"].free == 6

    # t=1.0 to t=2.0: 1-second blip with a passer-by -> must stay 6 free
    s1 = smoother.update(person_raw, timestamp=1.0)
    s2 = smoother.update(person_raw, timestamp=2.0)
    assert s1.benches["A1"].free == 6
    assert s2.benches["A1"].free == 6

    # t=2.5: passer-by leaves -> candidate resets, still 6 free
    s3 = smoother.update(empty_raw, timestamp=2.5)
    assert s3.benches["A1"].free == 6

    # t=3.0 to t=6.0: someone sits down and stays for 3 seconds -> updates at t=6.0
    assert smoother.update(person_raw, timestamp=3.0).benches["A1"].free == 6
    assert smoother.update(person_raw, timestamp=5.5).benches["A1"].free == 6
    s_final = smoother.update(person_raw, timestamp=6.0)
    assert s_final.benches["A1"].free == person_raw.benches["A1"].free
    assert s_final.benches["A1"].occupied == 1
