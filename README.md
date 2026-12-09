# Ada Yang Duduk? — Canteen Seat Availability Detection

> *"Ada yang duduk?"* — "Is anyone sitting here?"

A computer-vision application that watches a campus canteen through a single fixed camera and tells students, in near real time, **how many seats are free at each table** — including on long shared benches — and which seats are only **"reserved"** with a bag, helmet, or jacket.

| | |
|---|---|
| **Course** | Computer Vision (Elective) — Final Project |
| **Class** | GAB01 |
| **Group** | Ada Yang Duduk? |
| **Track** | Object Detection (Deteksi Objek) |
| **Topic** | Canteen Seat Availability Detection |

### Team

| Name | Student ID (NIM) |
|---|---|
| Alif Rahman Rasyad Adi | 103012300220 |
| Hafizh Marfiansyah Putra | 103012300201 |
| Ilham Fadhilah Sanni Darmawan | 103012300263 |

---

## Table of Contents

1. [Problem](#1-problem)
2. [What the App Does](#2-what-the-app-does)
3. [What Makes This Project Different](#3-what-makes-this-project-different)
4. [How It Works](#4-how-it-works)
5. [Repository Structure](#5-repository-structure)
6. [Installation](#6-installation)
7. [Quick Start (Run the App)](#7-quick-start-run-the-app)
8. [Dataset](#8-dataset)
9. [Setting Up a Camera (Seat Zones)](#9-setting-up-a-camera-seat-zones)
10. [Training](#10-training)
11. [Evaluation](#11-evaluation)
12. [Results](#12-results)
13. [Configuration Reference](#13-configuration-reference)
14. [Error Handling](#14-error-handling)
15. [Limitations & Known Failure Cases](#15-limitations--known-failure-cases)
16. [Privacy & Ethics](#16-privacy--ethics)
17. [Project Timeline](#17-project-timeline)
18. [Individual Contributions](#18-individual-contributions)
19. [Attribution & Third-Party Licenses](#19-attribution--third-party-licenses)
20. [References](#20-references)
21. [License](#21-license)

---

## 1. Problem

At lunchtime, campus canteens in Indonesia are packed. Students walk around with a full plate looking for somewhere to sit, often finding that an "empty" spot is actually *udah ditempatin* — reserved by a bag, helmet, or jacket left on the bench while the owner queues for food.

**Target users**

- **Students** — want to know *before* walking in (or while holding a tray) where there is room to sit.
- **Canteen managers / campus facilities** — want to know how busy the canteen is over the day and which tables have leftover plates that need clearing.

**Why object detection?** Seat status depends on *what is physically on or near each seat* — a person, a belonging, or nothing. Simpler alternatives fall short:

- **Counting people at the door** gives total crowd size, but not *where* the free seats are.
- **Seat sensors** (pressure, IR) cost money per seat, need installation, and cannot see a bag left as a reservation.
- **Image classification** of the whole scene cannot tell *which* seat is free.

Object detection localizes every person and item, so we can map them onto individual benches and compute free space per table.

---

## 2. What the App Does

**Input:** an uploaded photo or video of the canteen, or a live webcam / camera stream.

**Output:**

- Bounding boxes with labels and confidence scores for people and belongings.
- Each bench/seat zone colored by status:

| Status | Meaning | Color |
|---|---|---|
| 🟢 **Free** | Enough empty space for someone to sit | Green |
| 🔴 **Occupied** | A person is sitting there | Red |
| 🟡 **Reserved** | Belongings (bag, helmet, jacket, laptop) but no person | Yellow |
| 🔵 **Needs cleaning** | Leftover plates/cups on a table with nobody there | Blue |

- A summary panel: **free seats per table** and **total free seats in the canteen**.
- Live processing speed (FPS).

---

## 3. What Makes This Project Different

Seat-occupancy detection already exists, mostly for **libraries and offices with individual chairs** (see [References](#20-references)). Public datasets for "empty / occupied / reserved seat" and "leftover plate" also exist on Roboflow Universe. Our project differs in three ways:

1. **Long shared benches (*bangku panjang*).** Indonesian canteens mostly use long benches without individual chairs. We don't classify a fixed "seat"; we **straighten each bench with a perspective transform and find empty gaps wide enough for a person**, then convert the gaps into a free-seat count.
2. **Local reservation behavior.** Students here commonly reserve with **motorcycle helmets** and **jackets**, which are not in COCO and not in existing seat datasets. We add these as custom classes.
3. **Indonesian campus canteen data.** Our own footage, filmed from a high angle in a real campus canteen, crowded, with mixed lighting — not a staged office or library scene.

---

## 4. How It Works

```
 Camera / video / photo
          │
          ▼
 ┌─────────────────────┐
 │  YOLO11 detector     │  fine-tuned on our canteen data
 │  person, bag, helmet,│
 │  jacket, laptop,     │
 │  tableware           │
 └─────────┬───────────┘
           ▼
 ┌─────────────────────┐
 │  Zone assignment     │  each detection → the bench/table zone
 │                      │  its footprint falls in
 └─────────┬───────────┘
           ▼
 ┌─────────────────────┐
 │  Bench straightening │  4 corners of each bench → homography →
 │  (perspective        │  bench becomes a straight line in cm
 │  transform)          │
 └─────────┬───────────┘
           ▼
 ┌─────────────────────┐
 │  Gap finding         │  occupied intervals (people, items) →
 │                      │  empty gaps ≥ seat width → free seats
 └─────────┬───────────┘
           ▼
 ┌─────────────────────┐
 │  Temporal smoothing  │  status must hold for N seconds before
 │                      │  it changes (ignores people walking past)
 └─────────┬───────────┘
           ▼
   Streamlit app: overlay + free-seat counts
```

### 4.1 Detection

We start from **YOLO11** (Ultralytics) pretrained on **COCO**, and fine-tune it on our own labeled canteen images.

| Class | In COCO? | Why we need it |
|---|---|---|
| `person` | Yes | Occupied seats |
| `bag` | Partly (backpack, handbag) | Reservation item; merged into one class |
| `helmet` | **No** | Most common local reservation item |
| `jacket` | **No** | Common reservation item (draped over bench) |
| `laptop` | Yes | Reservation item |
| `tableware` | Partly (cup, bowl, bottle) | Plates/cups/bottles → "needs cleaning" |

### 4.2 Seat logic

For every bench defined in the zone config:

1. **Footprint point.** For each detection, take the **bottom-center** of the box (where the person or item touches the bench), and test whether it lies inside the bench polygon.
2. **Straighten.** Map the point through the bench's homography into bench coordinates (0 → `length_cm` along the bench).
3. **Occupied intervals.** A person occupies `seat_width_cm` centered on their position; an item occupies its own projected width (minimum `min_item_width_cm`).
4. **Gaps.** Merge overlapping intervals, measure the remaining gaps, and count `floor(gap / seat_width_cm)` free seats per gap.
5. **Status.** Free seats = sum over gaps, capped at the bench `capacity`. Intervals from items with no overlapping person are reported as **reserved**.
6. **Tables.** If a table zone contains `tableware` but none of its benches has a person, the table is flagged **needs cleaning**.

Two simpler methods are also implemented for comparison (see [Evaluation](#11-evaluation)):

- **Slots** — split each bench into `capacity` equal slots; each slot is free / occupied / reserved.
- **Capacity** — free seats = `capacity − people − reservation items` on that bench.

### 4.3 Temporal smoothing (video/stream)

A seat's status only changes after the new state has been seen consistently for `smoothing_seconds` (default 3 s). This stops people walking past or standing briefly from being counted as seated.

---

## 5. Repository Structure

```
ada-yang-duduk/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   ├── data.yaml               # YOLO dataset config (paths + class names)
│   ├── app.yaml                # thresholds, seat width, smoothing, etc.
│   └── zones/
│       └── example_zone.json   # example bench/table zone file
├── app/
│   └── streamlit_app.py        # the user-facing application
├── src/
│   ├── __init__.py
│   ├── detector.py             # YOLO wrapper (load model, run inference)
│   ├── zones.py                # load/validate zones, point-in-polygon, homography
│   ├── seat_logic.py           # gap / slot / capacity methods, statuses
│   ├── smoothing.py            # temporal smoothing of statuses
│   ├── visualize.py            # draw boxes, zones, statuses, summary
│   ├── extract_frames.py       # video → frames, with near-duplicate removal
│   ├── blur_faces.py           # privacy: blur heads before sharing images
│   └── evaluate.py             # detection + seat-level evaluation
├── tools/
│   └── zone_editor.py          # click bench corners on a frame → zone JSON
├── notebooks/
│   ├── 01_baseline.ipynb       # pretrained YOLO11, no training
│   ├── 02_train.ipynb          # fine-tuning on Colab
│   └── 03_evaluate.ipynb       # metrics, plots, failure cases
├── docs/
│   ├── labeling_guide.md       # annotation protocol
│   ├── data_collection.md      # where/when/how footage was recorded
│   └── images/                 # figures for README/report (faces blurred)
├── tests/
│   ├── test_zones.py
│   └── test_seat_logic.py
├── data/                       # NOT committed (see .gitignore)
│   ├── raw/                    # original videos
│   ├── frames/                 # extracted frames
│   ├── dataset/                # exported YOLO dataset (train/val/test)
│   └── seat_gt/                # hand-counted seat ground truth (CSV)
└── models/                     # NOT committed; download link below
    └── best.pt
```

---

## 6. Installation

**Requirements:** Python 3.10–3.12, Git. A GPU is optional for running the app but strongly recommended for training (Google Colab's free T4 works).

```bash
git clone https://github.com/all-if-r/canteen-seat-detection.git
cd canteen-seat-detection

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**Model weights.** Our fine-tuned weights are too large for Git. Download `best.pt` from the link below and place it at `models/best.pt`:

> 📦 Fine-tuned weights: `<link to GitHub Release / Google Drive>`

If `models/best.pt` is missing, the app falls back to the pretrained `yolo11s.pt` (COCO classes only — no helmet/jacket detection).

---

## 7. Quick Start (Run the App)

```bash
streamlit run app/streamlit_app.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).

1. **Choose a zone file** in the sidebar (e.g. `configs/zones/example_zone.json`) — this tells the app where the benches are for that camera.
2. **Choose an input:** upload a photo (`.jpg`, `.png`), upload a video (`.mp4`, `.avi`, `.mov`), or use a webcam.
3. **Adjust settings** in the sidebar if needed: confidence threshold, seat-counting method (gap / slot / capacity), smoothing time.
4. View the annotated result and the **free seats per table** summary. Videos can be downloaded with the overlay.

> The zone file must come from the **same camera position** as the input. A photo from a different angle will not line up with the benches.

---

## 8. Dataset

### 8.1 Our own data (primary)

| Item | Details |
|---|---|
| Location | `<canteen name>`, `<campus>` — filmed with permission from `<canteen manager / campus office>` |
| Camera | Smartphone on a fixed mount, high angle (≈ `<height>` m, looking down ≈ 45°) |
| Sessions | `<N>` sessions on different days, covering busy (12:00–13:00) and quiet hours |
| Frames | Extracted every `<k>` s, near-duplicates removed → `<N>` images |
| Labeling tool | Roboflow (exported in YOLO format) |
| Classes | `person`, `bag`, `helmet`, `jacket`, `laptop`, `tableware` |
| Split | Train / val / test ≈ 70 / 15 / 15, **split by recording session**, not randomly |

**Why split by session?** Consecutive frames from one video are almost identical. A random split would put near-copies in both train and test and inflate the scores. Holding out whole sessions measures how well the model works on a day it has never seen.

The annotation rules (what counts as a bag, how to box a partly hidden person, etc.) are in [`docs/labeling_guide.md`](docs/labeling_guide.md). Recording details are in [`docs/data_collection.md`](docs/data_collection.md).

### 8.2 Seat-level ground truth

For `<N>` test frames, team members counted by hand the **free, occupied, and reserved seats on each bench**. Stored in `data/seat_gt/test_counts.csv`:

```csv
image,bench_id,free,occupied,reserved
session05_000123.jpg,A1,2,3,1
```

### 8.3 Supplementary public data (training only)

To add variety, we optionally merge these public datasets into the **training set only** (classes remapped to ours). The test set is 100% our own footage.

| Dataset | Source | License | Used for |
|---|---|---|---|
| `<name>` | `<Roboflow Universe URL>` | `<e.g. CC BY 4.0>` | `<e.g. bag / tableware examples>` |

### 8.4 Preparing frames

```bash
# Extract one frame every 3 seconds and drop near-duplicates
python src/extract_frames.py --video data/raw/session01.mp4 --out data/frames/session01 --every 3 --dedupe

# Blur heads before putting any image in docs/ or the report
python src/blur_faces.py --input docs/images/raw --output docs/images
```

The data itself is **not committed** to this repository for privacy reasons (see [Privacy & Ethics](#16-privacy--ethics)).

---

## 9. Setting Up a Camera (Seat Zones)

Each camera position needs a **zone file** that marks where the benches and tables are. This is done once per camera.

```bash
python tools/zone_editor.py --image data/frames/session01/000001.jpg --out configs/zones/canteen_a.json
```

In the editor window:

1. For each bench, click its **4 corners** in order: front-left → front-right → back-right → back-left.
2. Enter the bench ID, real length in cm, and capacity in the terminal.
3. Optionally draw table polygons and link them to their benches.
4. Press **S** to save, **U** to undo the last point, **Q** to quit.

Example zone file:

```json
{
  "camera_id": "canteen_a_cam1",
  "image_size": [1920, 1080],
  "benches": [
    {
      "id": "A1",
      "corners": [[412, 820], [1180, 805], [1105, 690], [470, 700]],
      "length_cm": 300,
      "capacity": 6
    }
  ],
  "tables": [
    {
      "id": "T1",
      "polygon": [[450, 700], [1120, 690], [1060, 560], [500, 570]],
      "benches": ["A1", "A2"]
    }
  ]
}
```

If the input image size differs from `image_size`, zone coordinates are scaled automatically (aspect ratio must match).

---

## 10. Training

Training is done on Google Colab — see [`notebooks/02_train.ipynb`](notebooks/02_train.ipynb). Equivalent command:

```bash
yolo detect train data=configs/data.yaml model=yolo11s.pt epochs=100 imgsz=960 batch=16 patience=20 seed=42
```

| Setting | Value | Reason |
|---|---|---|
| Base model | `yolo11s.pt` (COCO-pretrained) | Good speed/accuracy balance; `yolo11n` compared in experiments |
| Image size | 960 | Far tables and small items (cups, helmets) need higher resolution than the default 640 |
| Epochs | 100, early stopping patience 20 | Small dataset; stop when validation mAP plateaus |
| Augmentation | Ultralytics defaults (mosaic, HSV, flip) | Covers lighting changes; no vertical flip (camera is always upright) |
| Seed | 42 | Reproducibility |

The best checkpoint is saved to `runs/detect/train/weights/best.pt`; copy it to `models/best.pt`.

---

## 11. Evaluation

```bash
python src/evaluate.py \
  --weights models/best.pt \
  --data configs/data.yaml \
  --zones configs/zones/canteen_a.json \
  --seat-gt data/seat_gt/test_counts.csv \
  --out results/
```

We evaluate at two levels.

**1. Detection (model level)** — on the held-out test sessions:

- mAP@0.5 and mAP@0.5:0.95, overall and per class
- Precision and recall per class
- Inference speed (ms/frame, FPS) on GPU and CPU

**2. Seat availability (application level)** — against hand-counted ground truth:

- **Mean absolute error (MAE)** of free seats per bench
- **Exact-match accuracy** of free-seat count per bench
- **Status accuracy** (free / occupied / reserved) for the slot method

**Experiments**

| # | Comparison | Question |
|---|---|---|
| E1 | Pretrained YOLO11 (no training) vs fine-tuned | How much does fine-tuning help, especially for helmet/jacket? |
| E2 | `yolo11n` vs `yolo11s` | Speed vs accuracy trade-off for real-time use |
| E3 | Slot vs capacity vs gap method | Which seat-counting method is most accurate on long benches? |
| E4 | Smoothing on vs off (video) | Does smoothing reduce false "occupied" from passers-by? |
| E5 | Busy vs quiet hours | How much does crowding (occlusion) hurt accuracy? |

Qualitative analysis of **success and failure cases** is in [`notebooks/03_evaluate.ipynb`](notebooks/03_evaluate.ipynb) and the technical report.

---

## 12. Results

> ⚠️ To be filled in after experiments. Do not report numbers until they come from `src/evaluate.py` on the test set.

**Detection (test set)**

| Model | mAP@0.5 | mAP@0.5:0.95 | FPS (GPU) | FPS (CPU) |
|---|---|---|---|---|
| YOLO11s pretrained (COCO classes only) | TBD | TBD | TBD | TBD |
| YOLO11n fine-tuned | TBD | TBD | TBD | TBD |
| YOLO11s fine-tuned | TBD | TBD | TBD | TBD |

**Per-class AP@0.5 (best model)**

| person | bag | helmet | jacket | laptop | tableware |
|---|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD | TBD |

**Seat availability (test set)**

| Method | MAE (seats/bench) | Exact-match accuracy |
|---|---|---|
| Slot | TBD | TBD |
| Capacity | TBD | TBD |
| Gap (ours) | TBD | TBD |

---

## 13. Configuration Reference

`configs/app.yaml`:

| Key | Default | Description |
|---|---|---|
| `weights` | `models/best.pt` | Model weights; falls back to `yolo11s.pt` if missing |
| `conf_threshold` | `0.35` | Minimum detection confidence |
| `iou_threshold` | `0.5` | NMS IoU threshold |
| `imgsz` | `960` | Inference image size |
| `seat_width_cm` | `50` | Space one person needs on a bench |
| `min_item_width_cm` | `25` | Minimum space a reservation item blocks |
| `method` | `gap` | `gap`, `slot`, or `capacity` |
| `smoothing_seconds` | `3` | Time a new status must persist before it is shown |
| `reservation_classes` | `[bag, helmet, jacket, laptop]` | Classes that count as "reserved" |
| `cleaning_classes` | `[tableware]` | Classes that trigger "needs cleaning" |
| `max_upload_mb` | `200` | Maximum upload size |

---

## 14. Error Handling

The app checks input and fails gracefully with a clear message instead of crashing:

| Situation | Behavior |
|---|---|
| Unsupported file type | Rejected with the list of supported types |
| Corrupted / unreadable image or video | Error message; nothing is processed |
| File larger than `max_upload_mb` | Rejected with the size limit |
| Webcam not available | Message suggesting to upload a file instead |
| Zone file missing or invalid JSON | Error explaining which field is wrong; app still shows raw detections |
| Bench with wrong number of corners / zero length | That bench is skipped with a warning |
| Image aspect ratio differs from zone file | Warning that zones may not line up |
| Weights file missing | Falls back to pretrained `yolo11s.pt` with a warning |
| No detections in frame | Shows all benches as free, with a note that nothing was detected |
| Very dark image | Warning that results may be unreliable |

---

## 15. Limitations & Known Failure Cases

- **Occlusion at far tables.** People behind other people, or at the far end of the canteen, are small and partly hidden; they may be missed, making a bench look freer than it is.
- **Passers-by.** People standing next to or walking past a bench can be counted as seated. Smoothing reduces but does not remove this.
- **Items under the table or on laps** are not reservations but may be detected near a bench.
- **Fixed camera only.** Each camera position needs its own zone file; moving the camera breaks the zones.
- **Lighting.** Strong sunlight or very dim evening light (especially in semi-outdoor canteens) reduces accuracy.
- **Bench length is approximate.** Seat counts depend on the measured bench length and the assumed seat width (50 cm); people sit unevenly in practice.
- **Single canteen.** The model is trained and tested on `<canteen name>`; performance in other canteens is not guaranteed.

---

## 16. Privacy & Ethics

- Filming was done **with permission** from `<canteen manager / campus office>`. A notice was placed during recording sessions.
- The app shows **seat statuses, not people**; no face recognition or identity tracking is performed.
- **Raw footage is not published.** Only selected frames with **heads blurred** (`src/blur_faces.py`) appear in this repository and the report.
- Raw data is stored privately by the team and will be deleted after the course ends.

---

## 17. Project Timeline

| Week | Milestone | Status |
|---|---|---|
| 5 | Project proposal (go/no-go) | ☐ |
| 7 | Progress Check 1 — data plan, pretrained baseline running end-to-end | ☐ |
| 12 | Progress Check 2 — fine-tuned detector + working app skeleton | ☐ |
| 14 | Final submission — report (PDF) + repository link on LMS | ☐ |
| 15 | Final presentation & live demo | ☐ |

---

## 18. Individual Contributions

> To be updated throughout the project. Each member also submits an individual contribution statement.

| Member | Main responsibilities |
|---|---|
| Alif Rahman Rasyad Adi (103012300220) | `<e.g. proposal, canteen permission, data collection, labeling guide>` |
| Hafizh Marfiansyah Putra (103012300201) | `<e.g. baseline, training, evaluation experiments>` |
| Ilham Fadhilah Sanni Darmawan (103012300263) | `<e.g. seat logic, zone editor, Streamlit app>` |

Shared: labeling, technical report, presentation.

---

## 19. Attribution & Third-Party Licenses

| Component | Use | License |
|---|---|---|
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | Detection model and training framework | AGPL-3.0 |
| [COCO dataset](https://cocodataset.org) | Source of pretrained weights | Annotations CC BY 4.0 |
| [Streamlit](https://streamlit.io) | Web application | Apache-2.0 |
| [OpenCV](https://opencv.org) | Image/video I/O, homography, drawing | Apache-2.0 |
| [Roboflow](https://roboflow.com) | Annotation tool | — (service) |
| `<public dataset name>` | Supplementary training data | `<license>` |

Code adapted from external sources is marked in the source file with a comment giving its origin, e.g.:

```python
# Adapted from: <URL> (<license>)
```

---

## 20. References

1. G. Jocher, J. Qiu. *Ultralytics YOLO11*, 2024. https://github.com/ultralytics/ultralytics
2. T.-Y. Lin et al. "Microsoft COCO: Common Objects in Context." *ECCV*, 2014.
3. G. Yang, X. Chang, Z. Wang, M. Yang. "A Serial Dual-Channel Library Occupancy Detection System Based on Faster RCNN." arXiv:2306.16080, 2023.
4. S. Ren, K. He, R. Girshick, J. Sun. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks." *NeurIPS*, 2015.
5. J. Redmon, S. Divvala, R. Girshick, A. Farhadi. "You Only Look Once: Unified, Real-Time Object Detection." *CVPR*, 2016.
6. `<additional related work / datasets used>`

---

## 21. License

This project is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [`LICENSE`](LICENSE). We use AGPL-3.0 because the project builds on Ultralytics YOLO, which is AGPL-3.0 licensed.

Third-party datasets and models keep their own licenses as listed in [Attribution](#19-attribution--third-party-licenses).

---

*Computer Vision Final Project · Class GAB01 · Group "Ada Yang Duduk?"*
