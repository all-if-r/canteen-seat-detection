"""Unit tests for src/zones.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.zones import (
    ZoneValidationError,
    load_zones,
    point_in_polygon,
    project_interval_to_image,
    project_point_to_bench_cm,
    scale_zones,
    validate_zone_dict,
)


def _sample_zone_dict() -> dict:
    return {
        "camera_id": "test_cam",
        "image_size": [1000, 500],
        "benches": [
            {
                "id": "B1",
                "corners": [[100, 400], [700, 400], [700, 300], [100, 300]],
                "length_cm": 300,
                "capacity": 6,
            }
        ],
        "tables": [
            {
                "id": "T1",
                "polygon": [[100, 300], [700, 300], [700, 200], [100, 200]],
                "benches": ["B1"],
            }
        ],
    }


def test_load_example_zone_file() -> None:
    """Example zone file from configs/zones/example_zone.json loads cleanly."""
    cfg = load_zones(Path("configs/zones/example_zone.json"), strict=True)
    assert cfg.camera_id == "canteen_a_cam1"
    assert cfg.image_size == (1920, 1080)
    assert len(cfg.benches) >= 1
    assert cfg.benches[0].id == "A1"
    assert cfg.warnings == []


def test_point_in_polygon_and_projection() -> None:
    """Point-in-polygon and bench homography projection work on axis-aligned bench."""
    cfg = validate_zone_dict(_sample_zone_dict(), strict=True)
    bench = cfg.benches[0]

    assert point_in_polygon((400, 350), bench.corners) is True
    assert point_in_polygon((50, 350), bench.corners) is False

    # x=100 -> 0 cm, x=400 -> 150 cm, x=700 -> 300 cm
    assert project_point_to_bench_cm((100, 350), bench) == pytest.approx(0.0, abs=1e-2)
    assert project_point_to_bench_cm((400, 350), bench) == pytest.approx(150.0, abs=1e-2)
    assert project_point_to_bench_cm((700, 350), bench) == pytest.approx(300.0, abs=1e-2)

    quad = project_interval_to_image(100.0, 200.0, bench)
    assert quad.shape == (4, 2)
    assert float(np.min(quad[:, 0])) == pytest.approx(300.0, abs=1e-1)
    assert float(np.max(quad[:, 0])) == pytest.approx(500.0, abs=1e-1)


def test_scale_zones_matching_and_mismatched_aspect_ratio() -> None:
    """Scaling adjusts coordinates proportionally and warns only on aspect ratio mismatch."""
    cfg = validate_zone_dict(_sample_zone_dict(), strict=True)

    # Matching 2:1 aspect ratio -> no warning
    scaled_same = scale_zones(cfg, (2000, 1000))
    assert scaled_same.image_size == (2000, 1000)
    assert scaled_same.warnings == []
    assert scaled_same.benches[0].corners[0, 0] == pytest.approx(200.0)
    assert project_point_to_bench_cm((800, 700), scaled_same.benches[0]) == pytest.approx(150.0, abs=1e-2)

    # Mismatched aspect ratio -> warning emitted
    scaled_diff = scale_zones(cfg, (1000, 1000))
    assert len(scaled_diff.warnings) == 1
    assert "aspect ratio" in scaled_diff.warnings[0].lower()


def test_invalid_zone_files_raise_clear_errors(tmp_path: Path) -> None:
    """Missing fields, bad JSON, wrong corner counts, and zero length fail cleanly."""
    # Missing file
    with pytest.raises(ZoneValidationError, match="not found"):
        load_zones(tmp_path / "does_not_exist.json")

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ZoneValidationError, match="Invalid JSON"):
        load_zones(bad_json)

    # Missing image_size
    bad_dict = _sample_zone_dict()
    del bad_dict["image_size"]
    with pytest.raises(ZoneValidationError) as exc_info:
        validate_zone_dict(bad_dict, strict=True)
    assert exc_info.value.field_name == "image_size"

    # Bad bench corners (3 instead of 4) and zero length: strict raises, non-strict skips with warning
    bad_bench_dict = _sample_zone_dict()
    bad_bench_dict["benches"].append(
        {"id": "BAD_CORNERS", "corners": [[0, 0], [10, 0], [10, 10]], "length_cm": 100, "capacity": 2}
    )
    bad_bench_dict["benches"].append(
        {"id": "BAD_LEN", "corners": [[0, 0], [10, 0], [10, 10], [0, 10]], "length_cm": 0, "capacity": 2}
    )
    with pytest.raises(ZoneValidationError):
        validate_zone_dict(bad_bench_dict, strict=True)

    lenient = validate_zone_dict(bad_bench_dict, strict=False)
    assert len(lenient.benches) == 1
    assert lenient.benches[0].id == "B1"
    assert len(lenient.warnings) == 2

    # Save & reload round-trip
    out = tmp_path / "valid.json"
    out.write_text(json.dumps(_sample_zone_dict()), encoding="utf-8")
    reloaded = load_zones(out, strict=True)
    assert reloaded.camera_id == "test_cam"
