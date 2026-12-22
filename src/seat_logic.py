"""Seat-availability computation for long benches (gap, slot, and capacity methods)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Collection, Sequence

from src.zones import (
    BenchZone,
    TableZone,
    ZoneConfig,
    point_in_polygon,
    project_point_to_bench,
    project_point_to_bench_cm,
)

DEFAULT_RESERVATION_CLASSES: tuple[str, ...] = ("belonging",)
DEFAULT_CLEANING_CLASSES: tuple[str, ...] = ("tableware",)
VALID_METHODS: tuple[str, ...] = ("gap", "slot", "capacity")


@dataclass(frozen=True)
class Detection:
    """Single object detection in image pixel coordinates."""

    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Return the bottom-center footprint ``(cx, y2)`` of the bounding box."""
        x1, _, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, y2)

    def seat_anchor_points(self) -> list[tuple[float, float]]:
        """Return candidate anchor points for bench assignment.

        For ``person`` detections from oblique camera angles, the box bottom often
        extends to the person's feet on the floor below the bench plank, so we
        also test lower-body/hip points along the vertical center line.
        """
        x1, y1, x2, y2 = self.xyxy
        cx = (x1 + x2) / 2.0
        if self.class_name != "person":
            return [(cx, y2)]
        h = max(0.0, y2 - y1)
        return [(cx, y1 + frac * h) for frac in (1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50)]

    @property
    def bottom_left(self) -> tuple[float, float]:
        """Return the bottom-left corner ``(x1, y2)`` of the bounding box."""
        x1, _, _, y2 = self.xyxy
        return (x1, y2)

    @property
    def bottom_right(self) -> tuple[float, float]:
        """Return the bottom-right corner ``(x2, y2)`` of the bounding box."""
        _, _, x2, y2 = self.xyxy
        return (x2, y2)


@dataclass(frozen=True)
class OccupiedInterval:
    """A 1D interval along a straightened bench in centimeters."""

    start_cm: float
    end_cm: float
    kind: str  # "occupied" | "reserved"


@dataclass
class BenchResult:
    """Computed seat availability for a single bench."""

    bench_id: str
    capacity: int
    length_cm: float
    free: int
    occupied: int
    reserved: int
    status: str  # "free" | "occupied" | "reserved"
    intervals: list[OccupiedInterval] = field(default_factory=list)
    slot_statuses: list[str] = field(default_factory=list)
    person_count: int = 0
    reservation_item_count: int = 0


@dataclass
class TableResult:
    """Aggregated seat availability and cleaning status for a table."""

    table_id: str
    bench_ids: list[str]
    capacity: int
    free: int
    occupied: int
    reserved: int
    needs_cleaning: bool
    status: str  # "free" | "occupied" | "reserved" | "needs_cleaning"


@dataclass
class FrameSeatResult:
    """Complete seat-availability summary for a single frame."""

    benches: dict[str, BenchResult]
    tables: dict[str, TableResult]
    total_free: int
    total_occupied: int
    total_reserved: int
    total_capacity: int
    method: str


def merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching 1D intervals ``(start, end)``."""
    valid = [(float(s), float(e)) for s, e in intervals if e > s]
    if not valid:
        return []
    valid.sort(key=lambda iv: (iv[0], iv[1]))
    merged: list[list[float]] = [[valid[0][0], valid[0][1]]]
    for start, end in valid[1:]:
        if start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def _intervals_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Return True if two intervals overlap with positive length."""
    return min(a[1], b[1]) > max(a[0], b[0]) + 1e-9


def _clamp_interval(start: float, end: float, length_cm: float, min_width: float = 0.0) -> tuple[float, float]:
    """Clamp an interval to ``[0, length_cm]`` while preserving ``min_width`` when possible."""
    lo, hi = (start, end) if start <= end else (end, start)
    width = hi - lo
    effective_min = min(float(min_width), float(length_cm))
    if width < effective_min:
        mid = 0.5 * (lo + hi)
        lo = mid - 0.5 * effective_min
        hi = mid + 0.5 * effective_min

    if lo < 0.0:
        hi = min(length_cm, hi - lo)
        lo = 0.0
    if hi > length_cm:
        lo = max(0.0, lo - (hi - length_cm))
        hi = length_cm
    return (max(0.0, lo), min(length_cm, hi))


def _bench_status(free: int, occupied: int, reserved: int) -> str:
    """Determine the primary display status for a bench."""
    if occupied > 0:
        return "occupied"
    if reserved > 0:
        return "reserved"
    return "free"


def _best_anchor_on_bench(det: Detection, bench: BenchZone) -> tuple[tuple[float, float], float] | None:
    """Find the best anchor point of ``det`` that falls inside ``bench.corners``."""
    best: tuple[tuple[float, float], float] | None = None
    for pt in det.seat_anchor_points():
        if point_in_polygon(pt, bench.corners):
            _, y_cm = project_point_to_bench(pt, bench)
            dist_to_mid = abs(y_cm - 0.5 * bench.depth_cm)
            if best is None or dist_to_mid < best[1]:
                best = (pt, dist_to_mid)
    return best


def _assign_detections_to_benches(
    detections: Sequence[Detection],
    benches: Sequence[BenchZone],
) -> dict[str, list[Detection]]:
    """Assign each detection to the best-matching bench containing its footprint/seat anchor."""
    assigned: dict[str, list[Detection]] = {b.id: [] for b in benches}
    for det in detections:
        matching: list[tuple[float, BenchZone]] = []
        for bench in benches:
            hit = _best_anchor_on_bench(det, bench)
            if hit is not None:
                matching.append((hit[1], bench))
        if matching:
            matching.sort(key=lambda item: item[0])
            assigned[matching[0][1].id].append(det)
    return assigned


def _person_interval_cm(det: Detection, bench: BenchZone, seat_width_cm: float) -> tuple[float, float]:
    """Compute a person's occupied interval along a bench centered on their bench contact point."""
    hit = _best_anchor_on_bench(det, bench)
    anchor = hit[0] if hit is not None else det.bottom_center
    x_cm = project_point_to_bench_cm(anchor, bench, clamp=True)
    half = 0.5 * seat_width_cm
    return (max(0.0, x_cm - half), min(bench.length_cm, x_cm + half))


def _item_interval_cm(det: Detection, bench: BenchZone, min_item_width_cm: float) -> tuple[float, float]:
    """Compute a reservation item's projected width along a bench (at least ``min_item_width_cm``)."""
    x_left = project_point_to_bench_cm(det.bottom_left, bench, clamp=True)
    x_right = project_point_to_bench_cm(det.bottom_right, bench, clamp=True)
    return _clamp_interval(x_left, x_right, bench.length_cm, min_width=min_item_width_cm)


def compute_bench_gap(
    bench: BenchZone,
    bench_detections: Sequence[Detection],
    seat_width_cm: float = 50.0,
    min_item_width_cm: float = 25.0,
    reservation_classes: Collection[str] = DEFAULT_RESERVATION_CLASSES,
) -> BenchResult:
    """Compute seat availability on a bench using the perspective-straightened gap method."""
    if seat_width_cm <= 0:
        raise ValueError("seat_width_cm must be strictly positive.")

    person_dets = [d for d in bench_detections if d.class_name == "person"]
    item_dets = [d for d in bench_detections if d.class_name in reservation_classes]

    person_raw = [_person_interval_cm(d, bench, seat_width_cm) for d in person_dets]
    merged_people = merge_intervals(person_raw)

    item_raw = [_item_interval_cm(d, bench, min_item_width_cm) for d in item_dets]
    unmatched_items = [
        iv for iv in item_raw if not any(_intervals_overlap(iv, piv) for piv in merged_people)
    ]
    merged_reserved = merge_intervals(unmatched_items)

    merged_all = merge_intervals(merged_people + merged_reserved)

    # Compute empty gaps between occupied/reserved intervals
    gaps: list[float] = []
    cursor = 0.0
    for start, end in merged_all:
        if start > cursor:
            gaps.append(start - cursor)
        cursor = max(cursor, end)
    if cursor < bench.length_cm:
        gaps.append(bench.length_cm - cursor)

    free_seats = sum(int(math.floor((gap / seat_width_cm) + 1e-9)) for gap in gaps)
    free_seats = min(bench.capacity, max(0, free_seats))

    occupied_count = min(bench.capacity, len(person_dets))
    reserved_count = min(max(0, bench.capacity - occupied_count), len(merged_reserved))

    intervals: list[OccupiedInterval] = [
        OccupiedInterval(start_cm=s, end_cm=e, kind="occupied") for s, e in merged_people
    ] + [
        OccupiedInterval(start_cm=s, end_cm=e, kind="reserved") for s, e in merged_reserved
    ]
    intervals.sort(key=lambda iv: (iv.start_cm, iv.end_cm))

    return BenchResult(
        bench_id=bench.id,
        capacity=bench.capacity,
        length_cm=bench.length_cm,
        free=free_seats,
        occupied=occupied_count,
        reserved=reserved_count,
        status=_bench_status(free_seats, occupied_count, reserved_count),
        intervals=intervals,
        slot_statuses=[],
        person_count=len(person_dets),
        reservation_item_count=len(item_dets),
    )


def compute_bench_slot(
    bench: BenchZone,
    bench_detections: Sequence[Detection],
    reservation_classes: Collection[str] = DEFAULT_RESERVATION_CLASSES,
) -> BenchResult:
    """Compute seat availability by dividing the bench into ``capacity`` equal slots."""
    person_dets = [d for d in bench_detections if d.class_name == "person"]
    item_dets = [d for d in bench_detections if d.class_name in reservation_classes]

    slot_width = bench.length_cm / bench.capacity
    slot_statuses = ["free"] * bench.capacity

    for det in item_dets:
        x_cm = project_point_to_bench_cm(det.bottom_center, bench, clamp=True)
        idx = min(bench.capacity - 1, max(0, int(x_cm // slot_width)))
        slot_statuses[idx] = "reserved"

    for det in person_dets:
        hit = _best_anchor_on_bench(det, bench)
        anchor = hit[0] if hit is not None else det.bottom_center
        x_cm = project_point_to_bench_cm(anchor, bench, clamp=True)
        idx = min(bench.capacity - 1, max(0, int(x_cm // slot_width)))
        slot_statuses[idx] = "occupied"

    free_seats = slot_statuses.count("free")
    occupied_count = slot_statuses.count("occupied")
    reserved_count = slot_statuses.count("reserved")

    intervals = [
        OccupiedInterval(
            start_cm=idx * slot_width,
            end_cm=(idx + 1) * slot_width,
            kind=status,
        )
        for idx, status in enumerate(slot_statuses)
        if status in ("occupied", "reserved")
    ]

    return BenchResult(
        bench_id=bench.id,
        capacity=bench.capacity,
        length_cm=bench.length_cm,
        free=free_seats,
        occupied=occupied_count,
        reserved=reserved_count,
        status=_bench_status(free_seats, occupied_count, reserved_count),
        intervals=intervals,
        slot_statuses=slot_statuses,
        person_count=len(person_dets),
        reservation_item_count=len(item_dets),
    )


def compute_bench_capacity(
    bench: BenchZone,
    bench_detections: Sequence[Detection],
    seat_width_cm: float = 50.0,
    min_item_width_cm: float = 25.0,
    reservation_classes: Collection[str] = DEFAULT_RESERVATION_CLASSES,
) -> BenchResult:
    """Compute seat availability using simple subtraction: capacity - people - reservation items."""
    person_dets = [d for d in bench_detections if d.class_name == "person"]
    item_dets = [d for d in bench_detections if d.class_name in reservation_classes]

    num_people = len(person_dets)
    num_items = len(item_dets)

    free_seats = max(0, bench.capacity - num_people - num_items)
    occupied_count = min(bench.capacity, num_people)
    reserved_count = min(max(0, bench.capacity - occupied_count), num_items)

    # Also build visual intervals so downstream visualization stays informative
    person_intervals = merge_intervals([_person_interval_cm(d, bench, seat_width_cm) for d in person_dets])
    item_intervals = merge_intervals([_item_interval_cm(d, bench, min_item_width_cm) for d in item_dets])
    intervals = [
        OccupiedInterval(start_cm=s, end_cm=e, kind="occupied") for s, e in person_intervals
    ] + [
        OccupiedInterval(start_cm=s, end_cm=e, kind="reserved")
        for s, e in item_intervals
        if not any(_intervals_overlap((s, e), piv) for piv in person_intervals)
    ]
    intervals.sort(key=lambda iv: (iv.start_cm, iv.end_cm))

    return BenchResult(
        bench_id=bench.id,
        capacity=bench.capacity,
        length_cm=bench.length_cm,
        free=free_seats,
        occupied=occupied_count,
        reserved=reserved_count,
        status=_bench_status(free_seats, occupied_count, reserved_count),
        intervals=intervals,
        slot_statuses=[],
        person_count=num_people,
        reservation_item_count=num_items,
    )


def _evaluate_table(
    table: TableZone,
    detections: Sequence[Detection],
    bench_results: dict[str, BenchResult],
    cleaning_classes: Collection[str],
) -> TableResult:
    """Aggregate linked bench counts and determine whether a table needs cleaning."""
    linked_results = [bench_results[bid] for bid in table.benches if bid in bench_results]
    capacity = sum(b.capacity for b in linked_results)
    free = sum(b.free for b in linked_results)
    occupied = sum(b.occupied for b in linked_results)
    reserved = sum(b.reserved for b in linked_results)

    has_tableware = any(
        det.class_name in cleaning_classes and point_in_polygon(det.bottom_center, table.polygon)
        for det in detections
    )
    has_person_on_benches = any(b.person_count > 0 for b in linked_results)
    needs_cleaning = bool(has_tableware and not has_person_on_benches)

    if needs_cleaning:
        status = "needs_cleaning"
    elif occupied > 0:
        status = "occupied"
    elif reserved > 0:
        status = "reserved"
    else:
        status = "free"

    return TableResult(
        table_id=table.id,
        bench_ids=list(table.benches),
        capacity=capacity,
        free=free,
        occupied=occupied,
        reserved=reserved,
        needs_cleaning=needs_cleaning,
        status=status,
    )


def evaluate_frame_seats(
    detections: Sequence[Detection],
    zones: ZoneConfig,
    method: str = "gap",
    seat_width_cm: float = 50.0,
    min_item_width_cm: float = 25.0,
    reservation_classes: Collection[str] = DEFAULT_RESERVATION_CLASSES,
    cleaning_classes: Collection[str] = DEFAULT_CLEANING_CLASSES,
) -> FrameSeatResult:
    """Evaluate seat availability across all benches and tables in a single frame.

    Args:
        detections: Object detections in image pixel coordinates.
        zones: Validated ``ZoneConfig`` scaled to the frame size.
        method: One of ``"gap"``, ``"slot"``, or ``"capacity"``.
        seat_width_cm: Width needed per seated person in cm (used by ``gap``).
        min_item_width_cm: Minimum blocked width per reservation item in cm (used by ``gap``).
        reservation_classes: Detection classes counted as reservation items.
        cleaning_classes: Detection classes on tables that trigger "needs cleaning".

    Returns:
        Structured ``FrameSeatResult`` with per-bench, per-table, and overall totals.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported seat-counting method '{method}'. Expected one of {VALID_METHODS}.")

    assigned = _assign_detections_to_benches(detections, zones.benches)
    bench_results: dict[str, BenchResult] = {}

    for bench in zones.benches:
        bench_dets = assigned[bench.id]
        if method == "gap":
            res = compute_bench_gap(
                bench,
                bench_dets,
                seat_width_cm=seat_width_cm,
                min_item_width_cm=min_item_width_cm,
                reservation_classes=reservation_classes,
            )
        elif method == "slot":
            res = compute_bench_slot(
                bench,
                bench_dets,
                reservation_classes=reservation_classes,
            )
        else:
            res = compute_bench_capacity(
                bench,
                bench_dets,
                seat_width_cm=seat_width_cm,
                min_item_width_cm=min_item_width_cm,
                reservation_classes=reservation_classes,
            )
        bench_results[bench.id] = res

    table_results: dict[str, TableResult] = {}
    for table in zones.tables:
        table_results[table.id] = _evaluate_table(table, detections, bench_results, cleaning_classes)

    return FrameSeatResult(
        benches=bench_results,
        tables=table_results,
        total_free=sum(b.free for b in bench_results.values()),
        total_occupied=sum(b.occupied for b in bench_results.values()),
        total_reserved=sum(b.reserved for b in bench_results.values()),
        total_capacity=sum(b.capacity for b in bench_results.values()),
        method=method,
    )
