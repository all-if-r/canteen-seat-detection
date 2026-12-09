# Data Collection Log — "Ada Yang Duduk?"

Record all campus canteen filming sessions, camera geometry, frame extraction parameters, and session-level dataset splits here.

---

## 1. Location & Permission

| Field | Value |
|---|---|
| Campus | `<e.g. Telkom University>` |
| Canteen Name / Area | `<e.g. Kantin Teknik / Kantin Asrama>` |
| Permission Granted By | `<name & role of canteen manager / campus office>` |
| Permission Date | `<YYYY-MM-DD>` |
| Recording Notice Displayed? | `☐ Yes  ☐ No` (required before filming) |
| Planned Raw Data Deletion Date | `<YYYY-MM-DD after course ends>` |

---

## 2. Camera Setup

| Parameter | Value |
|---|---|
| Device | `<smartphone / camera model>` |
| Resolution & FPS | `<e.g. 1920x1080 @ 30 FPS>` |
| Mount Type | `<fixed tripod / wall mount / pillar clamp>` |
| Camera Height | `<e.g. 2.6 m>` |
| Tilt Angle | `<e.g. ~45° looking downward>` |
| Zone File Path | `configs/zones/<canteen_cam>.json` |
| Lighting Type | `<indoor fluorescent / semi-outdoor mixed daylight>` |

### Physical Bench Measurements (for `tools/zone_editor.py`)

| Bench ID | Linked Table ID | Measured Length (`length_cm`) | Rated Capacity | Notes |
|---|---|---:|---:|---|
| `A1` | `T1` | `<e.g. 300>` | `<e.g. 6>` | `<front bench>` |
| `A2` | `T1` | `<e.g. 300>` | `<e.g. 6>` | `<back bench>` |

---

## 3. Recording Sessions

> **Important:** Train / val / test splits (~70% / 15% / 15%) must be assigned **by whole recording session** to prevent near-duplicate frame leakage between splits.

| Session ID | Date | Time Window | Duration (min) | Crowd Level | Lighting | Raw File | Assigned Split | Notes |
|---|---|---|---:|---|---|---|---|---|
| `session01` | `<YYYY-MM-DD>` | `<12:00-12:20>` | `<20>` | `<Busy>` | `<Bright>` | `data/raw/session01.mp4` | `train` | `<peak lunch>` |
| `session02` | `<YYYY-MM-DD>` | `<10:00-10:15>` | `<15>` | `<Quiet>` | `<Bright>` | `data/raw/session02.mp4` | `train` | `<reservations staged/natural>` |
| `session03` | `<YYYY-MM-DD>` | `<12:15-12:35>` | `<20>` | `<Busy>` | `<Overcast>` | `data/raw/session03.mp4` | `val` | `<held-out day>` |
| `session04` | `<YYYY-MM-DD>` | `<12:00-12:20>` | `<20>` | `<Busy>` | `<Mixed>` | `data/raw/session04.mp4` | `test` | `<unseen test day>` |

---

## 4. Frame Extraction Settings

Standard command used for each session (`src/extract_frames.py`):

```bash
python src/extract_frames.py --video data/raw/<session>.mp4 --out data/frames/<session> --every 3 --dedupe --dedupe-threshold 4.0
```

| Session ID | `--every` (s) | `--dedupe` | `--dedupe-threshold` | Sampled Frames | Kept Frames | Dropped Duplicates |
|---|---:|---|---:|---:|---:|---:|
| `session01` | `3.0` | `Yes` | `4.0` | `<TBD>` | `<TBD>` | `<TBD>` |
| `session02` | `3.0` | `Yes` | `4.0` | `<TBD>` | `<TBD>` | `<TBD>` |
| `session03` | `3.0` | `Yes` | `4.0` | `<TBD>` | `<TBD>` | `<TBD>` |
| `session04` | `3.0` | `Yes` | `4.0` | `<TBD>` | `<TBD>` | `<TBD>` |

---

## 5. Seat-Level Ground Truth (`data/seat_gt/test_counts.csv`)

For frames selected from the **test** session(s), record manual counts of `free`, `occupied`, and `reserved` seats per bench in `data/seat_gt/test_counts.csv`:

```csv
image,bench_id,free,occupied,reserved
session04_000001.jpg,A1,2,3,1
```

- Annotator(s): `<names>`
- Total test frames counted: `<TBD>`

---

## 6. Privacy Checklist (Before Committing Any Example Figures)

- [ ] Raw videos and unblurred frames stay inside `data/` (gitignored).
- [ ] Every image placed in `docs/images/` or the PDF report has been passed through:
  ```bash
  python src/blur_faces.py --input docs/images/raw --output docs/images
  ```
- [ ] Visually inspect all blurred images to ensure no faces remain recognizable.
