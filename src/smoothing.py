"""Time-based temporal smoothing for video and live camera streams."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Generic, TypeVar

from src.seat_logic import BenchResult, FrameSeatResult, TableResult

T = TypeVar("T")


@dataclass
class _StateTracker(Generic[T]):
    """Tracks committed vs pending state for a single smoothed key."""

    committed: T
    candidate: T | None = None
    candidate_since: float | None = None


class TemporalSmoother:
    """Smooths per-bench seat counts and per-table cleaning flags over time.

    A new state is only adopted after it has been observed continuously for at
    least ``smoothing_seconds``. Because transitions are gated by timestamps
    (in seconds), the smoother works consistently at any frame rate.
    """

    def __init__(self, smoothing_seconds: float = 3.0) -> None:
        if smoothing_seconds < 0:
            raise ValueError("smoothing_seconds must be non-negative.")
        self.smoothing_seconds = float(smoothing_seconds)
        self._bench_trackers: dict[str, _StateTracker[BenchResult]] = {}
        self._table_cleaning_trackers: dict[str, _StateTracker[bool]] = {}

    def reset(self) -> None:
        """Clear all tracked temporal state."""
        self._bench_trackers.clear()
        self._table_cleaning_trackers.clear()

    @staticmethod
    def _bench_signature(res: BenchResult) -> tuple[int, int, int, str, tuple[str, ...]]:
        """Comparable state signature used to decide whether a bench state changed."""
        return (res.free, res.occupied, res.reserved, res.status, tuple(res.slot_statuses))

    def _update_bench(self, bench_id: str, raw: BenchResult, timestamp: float) -> BenchResult:
        tracker = self._bench_trackers.get(bench_id)
        if tracker is None:
            self._bench_trackers[bench_id] = _StateTracker(committed=raw)
            return raw

        raw_sig = self._bench_signature(raw)
        committed_sig = self._bench_signature(tracker.committed)

        if raw_sig == committed_sig:
            # Keep committed counts/status, refresh intervals to latest frame geometry
            tracker.committed = raw
            tracker.candidate = None
            tracker.candidate_since = None
            return tracker.committed

        if tracker.candidate is not None and self._bench_signature(tracker.candidate) == raw_sig:
            assert tracker.candidate_since is not None
            if (timestamp - tracker.candidate_since) >= self.smoothing_seconds - 1e-9:
                tracker.committed = raw
                tracker.candidate = None
                tracker.candidate_since = None
        else:
            tracker.candidate = raw
            tracker.candidate_since = timestamp

        return tracker.committed

    def _update_table_cleaning(self, table_id: str, raw_flag: bool, timestamp: float) -> bool:
        tracker = self._table_cleaning_trackers.get(table_id)
        if tracker is None:
            self._table_cleaning_trackers[table_id] = _StateTracker(committed=raw_flag)
            return raw_flag

        if raw_flag == tracker.committed:
            tracker.candidate = None
            tracker.candidate_since = None
            return tracker.committed

        if tracker.candidate == raw_flag:
            assert tracker.candidate_since is not None
            if (timestamp - tracker.candidate_since) >= self.smoothing_seconds - 1e-9:
                tracker.committed = raw_flag
                tracker.candidate = None
                tracker.candidate_since = None
        else:
            tracker.candidate = raw_flag
            tracker.candidate_since = timestamp

        return tracker.committed

    def update(self, result: FrameSeatResult, timestamp: float) -> FrameSeatResult:
        """Feed a new frame's raw seat result and return the temporally smoothed result.

        Args:
            result: Raw ``FrameSeatResult`` computed for the current frame.
            timestamp: Frame timestamp in seconds (monotonic non-decreasing).

        Returns:
            Smoothed ``FrameSeatResult`` with consistent bench, table, and overall totals.
        """
        if self.smoothing_seconds <= 0.0:
            return result

        smoothed_benches: dict[str, BenchResult] = {
            bench_id: self._update_bench(bench_id, bench_res, timestamp)
            for bench_id, bench_res in result.benches.items()
        }

        smoothed_tables: dict[str, TableResult] = {}
        for table_id, table_res in result.tables.items():
            linked = [smoothed_benches[bid] for bid in table_res.bench_ids if bid in smoothed_benches]
            free = sum(b.free for b in linked)
            occupied = sum(b.occupied for b in linked)
            reserved = sum(b.reserved for b in linked)
            capacity = sum(b.capacity for b in linked)
            needs_cleaning = self._update_table_cleaning(table_id, table_res.needs_cleaning, timestamp)
            if occupied > 0:
                needs_cleaning = False

            if needs_cleaning:
                status = "needs_cleaning"
            elif occupied > 0:
                status = "occupied"
            elif reserved > 0:
                status = "reserved"
            else:
                status = "free"

            smoothed_tables[table_id] = replace(
                table_res,
                capacity=capacity,
                free=free,
                occupied=occupied,
                reserved=reserved,
                needs_cleaning=needs_cleaning,
                status=status,
            )

        return FrameSeatResult(
            benches=smoothed_benches,
            tables=smoothed_tables,
            total_free=sum(b.free for b in smoothed_benches.values()),
            total_occupied=sum(b.occupied for b in smoothed_benches.values()),
            total_reserved=sum(b.reserved for b in smoothed_benches.values()),
            total_capacity=sum(b.capacity for b in smoothed_benches.values()),
            method=result.method,
        )
