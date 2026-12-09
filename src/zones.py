"""Zone loading, validation, scaling, point-in-polygon, and bench homographies."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

DEFAULT_BENCH_DEPTH_CM: float = 50.0
ASPECT_RATIO_TOLERANCE: float = 0.02


class ZoneValidationError(ValueError):
    """Raised when a zone configuration file or structure is invalid."""

    def __init__(self, message: str, field_name: str | None = None) -> None:
        self.field_name = field_name
        super().__init__(message)


@dataclass
class BenchZone:
    """Represents a single bench polygon and its perspective transform."""

    id: str
    corners: np.ndarray  # shape (4, 2), float32: FL, FR, BR, BL
    length_cm: float
    capacity: int
    depth_cm: float = DEFAULT_BENCH_DEPTH_CM
    homography: np.ndarray = field(repr=False, default_factory=lambda: np.eye(3, dtype=np.float64))
    inv_homography: np.ndarray = field(repr=False, default_factory=lambda: np.eye(3, dtype=np.float64))


@dataclass
class TableZone:
    """Represents a canteen table polygon linked to one or more benches."""

    id: str
    polygon: np.ndarray  # shape (N, 2), float32
    benches: list[str]


@dataclass
class ZoneConfig:
    """Validated camera zone configuration containing benches and tables."""

    camera_id: str
    image_size: tuple[int, int]  # (width, height)
    original_image_size: tuple[int, int]
    benches: list[BenchZone]
    tables: list[TableZone] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def bench_by_id(self, bench_id: str) -> BenchZone | None:
        """Return the bench with the given ID, or None if not found."""
        for bench in self.benches:
            if bench.id == bench_id:
                return bench
        return None


def _polygon_area(points: np.ndarray) -> float:
    """Compute polygon area using the shoelace formula."""
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def compute_bench_homography(
    corners: Sequence[Sequence[float]] | np.ndarray,
    length_cm: float,
    depth_cm: float = DEFAULT_BENCH_DEPTH_CM,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute image-to-bench and bench-to-image homographies for a bench.

    Args:
        corners: Four 2D points ordered [front-left, front-right, back-right, back-left].
        length_cm: Physical length of the bench in centimeters (> 0).
        depth_cm: Virtual bench depth in centimeters (> 0).

    Returns:
        A tuple ``(homography, inv_homography)`` of 3x3 float64 matrices.

    Raises:
        ZoneValidationError: If corners are malformed, degenerate, or non-invertible.
    """
    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        raise ZoneValidationError(
            "Bench corners must be 4 finite [x, y] coordinate pairs.",
            field_name="corners",
        )
    if length_cm <= 0 or depth_cm <= 0:
        raise ZoneValidationError(
            "Bench length_cm and depth_cm must be strictly positive.",
            field_name="length_cm",
        )
    if _polygon_area(pts) < 1.0:
        raise ZoneValidationError(
            "Bench corners form a degenerate (near-zero area) polygon.",
            field_name="corners",
        )

    dst = np.array(
        [
            [0.0, 0.0],
            [float(length_cm), 0.0],
            [float(length_cm), float(depth_cm)],
            [0.0, float(depth_cm)],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(pts, dst).astype(np.float64)
    if not np.all(np.isfinite(homography)) or abs(float(np.linalg.det(homography))) < 1e-12:
        raise ZoneValidationError(
            "Could not compute a valid invertible homography from bench corners.",
            field_name="corners",
        )
    inv_homography = np.linalg.inv(homography)
    return homography, inv_homography


def point_in_polygon(point: tuple[float, float], polygon: np.ndarray) -> bool:
    """Return True if ``point`` (x, y) lies inside or on the boundary of ``polygon``."""
    poly = np.asarray(polygon, dtype=np.float32).reshape((-1, 1, 2))
    result = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False)
    return bool(result >= 0.0)


def project_point_to_bench(
    point: tuple[float, float],
    bench: BenchZone,
) -> tuple[float, float]:
    """Project an image point (x, y) into bench coordinates ``(x_cm, y_cm)``."""
    pt = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float32)
    projected = cv2.perspectiveTransform(pt, bench.homography)
    x_cm = float(projected[0, 0, 0])
    y_cm = float(projected[0, 0, 1])
    return x_cm, y_cm


def project_point_to_bench_cm(
    point: tuple[float, float],
    bench: BenchZone,
    clamp: bool = True,
) -> float:
    """Project an image point (x, y) to a 1D position along the bench in cm.

    Args:
        point: Pixel coordinate ``(x, y)``.
        bench: Target ``BenchZone`` with precomputed homography.
        clamp: If True, clamp the result to ``[0.0, bench.length_cm]``.

    Returns:
        Distance along the bench in centimeters.
    """
    x_cm, _ = project_point_to_bench(point, bench)
    if clamp:
        return max(0.0, min(float(bench.length_cm), x_cm))
    return x_cm


def project_interval_to_image(
    start_cm: float,
    end_cm: float,
    bench: BenchZone,
) -> np.ndarray:
    """Project a 1D bench interval ``[start_cm, end_cm]`` back to an image quad.

    Returns:
        An array of shape ``(4, 2)`` (float32) in image pixel coordinates.
    """
    s = max(0.0, min(bench.length_cm, float(start_cm)))
    e = max(0.0, min(bench.length_cm, float(end_cm)))
    rect = np.array(
        [
            [[s, 0.0]],
            [[e, 0.0]],
            [[e, bench.depth_cm]],
            [[s, bench.depth_cm]],
        ],
        dtype=np.float32,
    )
    img_pts = cv2.perspectiveTransform(rect, bench.inv_homography)
    return img_pts.reshape((4, 2)).astype(np.float32)


def _validate_point_list(
    points: Any,
    field_name: str,
    exact_count: int | None = None,
    min_count: int = 3,
) -> np.ndarray:
    """Validate a JSON list of [x, y] coordinate pairs and return a float32 array."""
    if not isinstance(points, list):
        raise ZoneValidationError(f"Field '{field_name}' must be a list of [x, y] points.", field_name)
    if exact_count is not None and len(points) != exact_count:
        raise ZoneValidationError(
            f"Field '{field_name}' must have exactly {exact_count} corners (got {len(points)}).",
            field_name,
        )
    if len(points) < min_count:
        raise ZoneValidationError(
            f"Field '{field_name}' must have at least {min_count} vertices (got {len(points)}).",
            field_name,
        )
    parsed: list[list[float]] = []
    for idx, pt in enumerate(points):
        if (
            not isinstance(pt, (list, tuple))
            or len(pt) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt)
        ):
            raise ZoneValidationError(
                f"Field '{field_name}[{idx}]' must be a numeric [x, y] pair.",
                f"{field_name}[{idx}]",
            )
        parsed.append([float(pt[0]), float(pt[1])])
    arr = np.asarray(parsed, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ZoneValidationError(f"Field '{field_name}' contains non-finite coordinates.", field_name)
    return arr


def validate_zone_dict(data: Any, strict: bool = False) -> ZoneConfig:
    """Validate raw parsed JSON into a ``ZoneConfig``.

    Args:
        data: Parsed JSON object.
        strict: If True, raise ``ZoneValidationError`` on any malformed bench or table.
            If False, skip invalid benches/tables and record warnings in ``ZoneConfig.warnings``.

    Returns:
        A validated ``ZoneConfig`` instance.

    Raises:
        ZoneValidationError: When top-level required fields are missing/invalid, or when
            ``strict=True`` and any bench/table entry is invalid.
    """
    if not isinstance(data, dict):
        raise ZoneValidationError("Zone file root must be a JSON object.", field_name="root")

    camera_id = data.get("camera_id")
    if not isinstance(camera_id, str) or not camera_id.strip():
        raise ZoneValidationError(
            "Field 'camera_id' is required and must be a non-empty string.",
            field_name="camera_id",
        )

    image_size_raw = data.get("image_size")
    if (
        not isinstance(image_size_raw, list)
        or len(image_size_raw) != 2
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in image_size_raw)
    ):
        raise ZoneValidationError(
            "Field 'image_size' is required and must be [width, height] with positive numbers.",
            field_name="image_size",
        )
    image_size = (int(round(image_size_raw[0])), int(round(image_size_raw[1])))

    benches_raw = data.get("benches")
    if not isinstance(benches_raw, list):
        raise ZoneValidationError(
            "Field 'benches' is required and must be a list of bench definitions.",
            field_name="benches",
        )

    warnings: list[str] = []
    benches: list[BenchZone] = []
    seen_bench_ids: set[str] = set()

    for idx, entry in enumerate(benches_raw):
        prefix = f"benches[{idx}]"
        try:
            if not isinstance(entry, dict):
                raise ZoneValidationError(f"Field '{prefix}' must be an object.", prefix)

            bench_id = entry.get("id")
            if not isinstance(bench_id, str) or not bench_id.strip():
                raise ZoneValidationError(
                    f"Field '{prefix}.id' must be a non-empty string.", f"{prefix}.id"
                )
            bench_id = bench_id.strip()
            if bench_id in seen_bench_ids:
                raise ZoneValidationError(
                    f"Duplicate bench id '{bench_id}' at '{prefix}.id'.", f"{prefix}.id"
                )

            corners = _validate_point_list(entry.get("corners"), f"{prefix}.corners", exact_count=4)

            length_cm = entry.get("length_cm")
            if (
                not isinstance(length_cm, (int, float))
                or isinstance(length_cm, bool)
                or float(length_cm) <= 0
            ):
                raise ZoneValidationError(
                    f"Field '{prefix}.length_cm' (bench '{bench_id}') must be a positive number.",
                    f"{prefix}.length_cm",
                )

            capacity = entry.get("capacity")
            if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
                raise ZoneValidationError(
                    f"Field '{prefix}.capacity' (bench '{bench_id}') must be a positive integer.",
                    f"{prefix}.capacity",
                )

            depth_cm = float(entry.get("depth_cm", DEFAULT_BENCH_DEPTH_CM))
            if depth_cm <= 0:
                raise ZoneValidationError(
                    f"Field '{prefix}.depth_cm' (bench '{bench_id}') must be positive.",
                    f"{prefix}.depth_cm",
                )

            homography, inv_homography = compute_bench_homography(
                corners, float(length_cm), depth_cm
            )
            seen_bench_ids.add(bench_id)
            benches.append(
                BenchZone(
                    id=bench_id,
                    corners=corners,
                    length_cm=float(length_cm),
                    capacity=int(capacity),
                    depth_cm=depth_cm,
                    homography=homography,
                    inv_homography=inv_homography,
                )
            )
        except ZoneValidationError as exc:
            if strict:
                raise
            warnings.append(f"Skipping invalid bench at {prefix}: {exc}")

    tables_raw = data.get("tables", [])
    if not isinstance(tables_raw, list):
        raise ZoneValidationError("Field 'tables' must be a list if provided.", field_name="tables")

    tables: list[TableZone] = []
    seen_table_ids: set[str] = set()
    for idx, entry in enumerate(tables_raw):
        prefix = f"tables[{idx}]"
        try:
            if not isinstance(entry, dict):
                raise ZoneValidationError(f"Field '{prefix}' must be an object.", prefix)

            table_id = entry.get("id")
            if not isinstance(table_id, str) or not table_id.strip():
                raise ZoneValidationError(
                    f"Field '{prefix}.id' must be a non-empty string.", f"{prefix}.id"
                )
            table_id = table_id.strip()
            if table_id in seen_table_ids:
                raise ZoneValidationError(
                    f"Duplicate table id '{table_id}' at '{prefix}.id'.", f"{prefix}.id"
                )

            polygon = _validate_point_list(entry.get("polygon"), f"{prefix}.polygon", min_count=3)
            if _polygon_area(polygon) < 1.0:
                raise ZoneValidationError(
                    f"Field '{prefix}.polygon' forms a degenerate polygon.", f"{prefix}.polygon"
                )

            linked = entry.get("benches", [])
            if not isinstance(linked, list) or not all(isinstance(b, str) for b in linked):
                raise ZoneValidationError(
                    f"Field '{prefix}.benches' must be a list of bench ID strings.",
                    f"{prefix}.benches",
                )
            missing = [b for b in linked if b not in seen_bench_ids]
            if missing:
                msg = f"Table '{table_id}' references unknown or skipped bench IDs: {missing}."
                if strict:
                    raise ZoneValidationError(msg, f"{prefix}.benches")
                warnings.append(msg)

            seen_table_ids.add(table_id)
            tables.append(
                TableZone(
                    id=table_id,
                    polygon=polygon,
                    benches=[b for b in linked if b in seen_bench_ids],
                )
            )
        except ZoneValidationError as exc:
            if strict:
                raise
            warnings.append(f"Skipping invalid table at {prefix}: {exc}")

    return ZoneConfig(
        camera_id=camera_id.strip(),
        image_size=image_size,
        original_image_size=image_size,
        benches=benches,
        tables=tables,
        warnings=warnings,
    )


def scale_zones(config: ZoneConfig, target_image_size: tuple[int, int]) -> ZoneConfig:
    """Scale zone coordinates to match a new image size ``(width, height)``.

    Emits a warning in ``ZoneConfig.warnings`` if the target aspect ratio differs
    from ``config.original_image_size`` beyond ``ASPECT_RATIO_TOLERANCE``.
    """
    target_w, target_h = int(target_image_size[0]), int(target_image_size[1])
    if target_w <= 0 or target_h <= 0:
        raise ZoneValidationError(
            f"Target image size must be positive, got {(target_w, target_h)}.",
            field_name="image_size",
        )

    src_w, src_h = config.image_size
    if (target_w, target_h) == (src_w, src_h):
        return config

    warnings = list(config.warnings)
    src_ar = src_w / src_h
    dst_ar = target_w / target_h
    if abs(src_ar - dst_ar) / src_ar > ASPECT_RATIO_TOLERANCE:
        warnings.append(
            f"Image aspect ratio ({target_w}x{target_h}, {dst_ar:.3f}) differs from "
            f"zone file ({src_w}x{src_h}, {src_ar:.3f}); zones may not line up."
        )

    scale_x = target_w / src_w
    scale_y = target_h / src_h
    scale_vec = np.array([scale_x, scale_y], dtype=np.float32)

    scaled_benches: list[BenchZone] = []
    for bench in config.benches:
        new_corners = bench.corners * scale_vec
        homography, inv_homography = compute_bench_homography(
            new_corners, bench.length_cm, bench.depth_cm
        )
        scaled_benches.append(
            BenchZone(
                id=bench.id,
                corners=new_corners,
                length_cm=bench.length_cm,
                capacity=bench.capacity,
                depth_cm=bench.depth_cm,
                homography=homography,
                inv_homography=inv_homography,
            )
        )

    scaled_tables: list[TableZone] = [
        TableZone(id=t.id, polygon=t.polygon * scale_vec, benches=list(t.benches))
        for t in config.tables
    ]

    return ZoneConfig(
        camera_id=config.camera_id,
        image_size=(target_w, target_h),
        original_image_size=config.original_image_size,
        benches=scaled_benches,
        tables=scaled_tables,
        warnings=warnings,
    )


def load_zones(
    path: str | Path,
    image_size: tuple[int, int] | None = None,
    strict: bool = False,
) -> ZoneConfig:
    """Load, validate, and optionally scale a zone JSON file.

    Args:
        path: Path to the JSON file.
        image_size: Optional ``(width, height)`` of the image/frame to scale into.
        strict: If True, raise on any invalid bench/table instead of skipping with a warning.

    Returns:
        Validated ``ZoneConfig``.

    Raises:
        ZoneValidationError: If the file does not exist, contains invalid JSON, or fails validation.
    """
    zone_path = Path(path)
    if not zone_path.exists():
        raise ZoneValidationError(f"Zone file not found: {zone_path}", field_name="path")
    try:
        raw_text = zone_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ZoneValidationError(
            f"Invalid JSON in zone file '{zone_path}': {exc.msg} (line {exc.lineno}, col {exc.colno}).",
            field_name="json",
        ) from exc
    except OSError as exc:
        raise ZoneValidationError(f"Could not read zone file '{zone_path}': {exc}", field_name="path") from exc

    config = validate_zone_dict(data, strict=strict)
    if image_size is not None:
        config = scale_zones(config, image_size)
    return config


def save_zones(data: dict[str, Any], path: str | Path) -> ZoneConfig:
    """Strictly validate a zone dictionary and write it as formatted JSON."""
    config = validate_zone_dict(data, strict=True)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return config
