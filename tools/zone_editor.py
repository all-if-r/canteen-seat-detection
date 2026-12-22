"""Interactive OpenCV tool to annotate bench and table zones on a camera reference frame."""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.zones import ZoneValidationError, save_zones

WINDOW_NAME = "Ada Yang Duduk? — Zone Editor"


class ZoneEditor:
    """Interactive OpenCV editor for marking 4-corner benches and optional table polygons."""

    def __init__(self, image: np.ndarray, out_path: Path, camera_id: str) -> None:
        self.base_image = image
        self.height, self.width = image.shape[:2]
        self.out_path = out_path
        self.camera_id = camera_id

        # Scale display down only if the image exceeds typical laptop screen size
        max_display_w, max_display_h = 1440, 860
        self.display_scale = min(1.0, max_display_w / self.width, max_display_h / self.height)

        self.mode: str = "bench"  # "bench" | "table"
        self.current_points: list[list[int]] = []
        self.benches: list[dict[str, Any]] = []
        self.tables: list[dict[str, Any]] = []
        self._prompt_active: bool = False
        self.status_message: str = (
            "BENCH mode: click 4 corners (FL -> FR -> BR -> BL). Keys: T=Table, U=Undo, S=Save, Q=Quit"
        )

    def _to_image_coords(self, x: int, y: int) -> list[int]:
        ix = int(round(x / self.display_scale))
        iy = int(round(y / self.display_scale))
        return [max(0, min(self.width - 1, ix)), max(0, min(self.height - 1, iy))]

    def _to_display_pts(self, pts: list[list[int]]) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float32) * self.display_scale
        return np.round(arr).astype(np.int32)

    def _start_bench_prompt_async(self, corners: list[list[int]]) -> None:
        self._prompt_active = True
        self.status_message = "INPUT NEEDED IN TERMINAL: Enter Bench ID, length_cm, capacity..."

        def _worker() -> None:
            try:
                bench = self._prompt_bench_metadata(corners)
                if bench is not None:
                    self.benches.append(bench)
                    self.status_message = (
                        f"Added bench '{bench['id']}' ({bench['length_cm']} cm, cap {bench['capacity']})."
                    )
                else:
                    self.status_message = "Bench discarded."
            finally:
                self._prompt_active = False

        threading.Thread(target=_worker, daemon=True).start()

    def _start_table_prompt_async(self, polygon: list[list[int]]) -> None:
        self._prompt_active = True
        self.status_message = "INPUT NEEDED IN TERMINAL: Enter Table ID & linked bench IDs..."

        def _worker() -> None:
            try:
                table = self._prompt_table_metadata(polygon)
                if table is not None:
                    self.tables.append(table)
                    self.status_message = f"Added table '{table['id']}'."
                else:
                    self.status_message = "Table discarded."
            finally:
                self._prompt_active = False

        threading.Thread(target=_worker, daemon=True).start()

    def _prompt_bench_metadata(self, corners: list[list[int]]) -> dict[str, Any] | None:
        print("\n--- New Bench Completed (4 corners) ---", flush=True)
        default_id = f"B{len(self.benches) + 1}"
        bench_id = input(f"Bench ID [{default_id}]: ").strip() or default_id
        if any(b["id"] == bench_id for b in self.benches):
            print(f"[ERROR] Duplicate bench ID '{bench_id}'. Discarding this bench.", flush=True)
            return None

        length_raw = input("Bench length in cm [200]: ").strip() or "200"
        cap_raw = input("Bench seat capacity [4]: ").strip() or "4"
        try:
            length_cm = float(length_raw)
            capacity = int(cap_raw)
            if length_cm <= 0 or capacity < 1:
                raise ValueError("length_cm must be > 0 and capacity >= 1.")
        except ValueError as exc:
            print(f"[ERROR] Invalid value ({exc}). Discarding this bench.", flush=True)
            return None

        return {
            "id": bench_id,
            "corners": [list(p) for p in corners],
            "length_cm": length_cm,
            "capacity": capacity,
        }

    def _prompt_table_metadata(self, polygon: list[list[int]]) -> dict[str, Any] | None:
        if len(polygon) < 3:
            print("[WARN] A table polygon needs at least 3 corners.", flush=True)
            return None
        print("\n--- New Table Polygon ---", flush=True)
        default_id = f"T{len(self.tables) + 1}"
        table_id = input(f"Table ID [{default_id}]: ").strip() or default_id
        if any(t["id"] == table_id for t in self.tables):
            print(f"[ERROR] Duplicate table ID '{table_id}'. Discarding this table.", flush=True)
            return None

        available = [b["id"] for b in self.benches]
        print(f"Available bench IDs: {available}", flush=True)
        linked_raw = input("Linked bench IDs (comma-separated, e.g. B1,B2): ").strip()
        linked = [item.strip() for item in linked_raw.split(",") if item.strip()]
        return {
            "id": table_id,
            "polygon": [list(p) for p in polygon],
            "benches": linked,
        }

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or self._prompt_active:
            return
        pt = self._to_image_coords(x, y)
        self.current_points.append(pt)

        if self.mode == "bench" and len(self.current_points) == 4:
            corners = [list(p) for p in self.current_points]
            self.current_points = []
            self._start_bench_prompt_async(corners)
        elif self.mode == "table":
            self.status_message = (
                f"TABLE mode: {len(self.current_points)} point(s). Press C/Enter to close polygon, U to undo."
            )

    def _render(self) -> None:
        if self.display_scale < 1.0:
            canvas = cv2.resize(
                self.base_image,
                (int(round(self.width * self.display_scale)), int(round(self.height * self.display_scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            canvas = self.base_image.copy()

        # Draw saved benches
        for bench in self.benches:
            pts = self._to_display_pts(bench["corners"])
            cv2.polylines(canvas, [pts], True, (0, 220, 0), 2)
            cx, cy = np.mean(pts, axis=0).astype(int)
            cv2.putText(
                canvas,
                f"{bench['id']} ({bench['capacity']})",
                (int(cx) - 30, int(cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        # Draw saved tables
        for table in self.tables:
            pts = self._to_display_pts(table["polygon"])
            cv2.polylines(canvas, [pts], True, (255, 180, 0), 2)
            cx, cy = np.mean(pts, axis=0).astype(int)
            cv2.putText(
                canvas,
                table["id"],
                (int(cx) - 15, int(cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 200, 0),
                2,
                cv2.LINE_AA,
            )

        # Draw in-progress points
        if self.current_points:
            pts = self._to_display_pts(self.current_points)
            color = (0, 255, 255) if self.mode == "bench" else (255, 140, 0)
            for idx, p in enumerate(pts):
                cv2.circle(canvas, tuple(p), 5, color, -1)
                cv2.putText(
                    canvas,
                    str(idx + 1),
                    (int(p[0]) + 6, int(p[1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts], False, color, 2)

        # Top HUD banner
        banner_bg = (0, 120, 215) if self._prompt_active else (25, 25, 28)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 36), banner_bg, -1)
        hud = f"[{self.mode.upper()}] Benches: {len(self.benches)} | Tables: {len(self.tables)} | {self.status_message}"
        cv2.putText(canvas, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, canvas)

    def to_dict(self) -> dict[str, Any]:
        """Serialize current editor state to the README Section 9 zone JSON format."""
        return {
            "camera_id": self.camera_id,
            "image_size": [int(self.width), int(self.height)],
            "benches": self.benches,
            "tables": self.tables,
        }

    def run(self) -> int:
        """Start the OpenCV event loop."""
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)

        print("Zone Editor Controls:")
        print("  Left-click : Add corner point (4 corners per bench: FL -> FR -> BR -> BL)")
        print("  T          : Toggle Bench / Table mode")
        print("  C / Enter  : Close current Table polygon (3+ points)")
        print("  U          : Undo last point (or last saved bench/table)")
        print("  S          : Validate and save zone JSON")
        print("  Q / Esc    : Quit")

        try:
            while True:
                self._render()
                key = cv2.waitKey(30) & 0xFF
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if self._prompt_active:
                    continue
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("t"), ord("T")):
                    self.current_points = []
                    self.mode = "table" if self.mode == "bench" else "bench"
                    self.status_message = (
                        "TABLE mode: click 3+ corners, then press C or Enter."
                        if self.mode == "table"
                        else "BENCH mode: click 4 corners (FL -> FR -> BR -> BL)."
                    )
                elif key in (ord("c"), ord("C"), 13) and self.mode == "table":
                    if len(self.current_points) >= 3:
                        poly = [list(p) for p in self.current_points]
                        self.current_points = []
                        self._start_table_prompt_async(poly)
                    else:
                        self.status_message = "Click at least 3 points before pressing C/Enter."
                elif key in (ord("u"), ord("U")):
                    if self.current_points:
                        self.current_points.pop()
                        self.status_message = "Undid last point."
                    elif self.mode == "table" and self.tables:
                        removed = self.tables.pop()
                        self.status_message = f"Removed last table '{removed['id']}'."
                    elif self.benches:
                        removed = self.benches.pop()
                        self.status_message = f"Removed last bench '{removed['id']}'."
                elif key in (ord("s"), ord("S")):
                    if not self.benches:
                        self.status_message = "Add at least one bench before saving."
                        continue
                    try:
                        save_zones(self.to_dict(), self.out_path)
                        self.status_message = f"Saved validated zones to '{self.out_path}'."
                        print(f"[OK] Saved validated zone file to: {self.out_path}")
                    except ZoneValidationError as exc:
                        self.status_message = f"Validation error: {exc}"
                        print(f"[ERROR] Validation failed: {exc}")
        finally:
            cv2.destroyAllWindows()

        return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Interactive OpenCV editor to define bench and table zones on a camera frame."
    )
    parser.add_argument("--image", type=Path, required=True, help="Reference image from the fixed camera.")
    parser.add_argument("--out", type=Path, required=True, help="Output path for the zone JSON file.")
    parser.add_argument(
        "--camera-id",
        type=str,
        default=None,
        help="Optional camera identifier (defaults to the output filename stem).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the interactive zone editor."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.image.exists():
        print(f"[ERROR] Reference image not found: {args.image}", file=sys.stderr)
        return 1

    img = cv2.imread(str(args.image))
    if img is None:
        print(f"[ERROR] Could not read image file: {args.image}", file=sys.stderr)
        return 1

    camera_id = args.camera_id or args.out.stem
    editor = ZoneEditor(image=img, out_path=args.out, camera_id=camera_id)
    return editor.run()


if __name__ == "__main__":
    raise SystemExit(main())
