# Annotation & Labeling Guide — "Ada Yang Duduk?"

This document defines the labeling rules for our Roboflow YOLO dataset so that all team members annotate consistently. Every annotator must read this guide before labeling any frames.

---

## 1. Class Definitions (Exact Order in `configs/data.yaml`)

Based on field inspection of our campus canteen footage (~50 videos across quiet, medium, and busy hours), we consolidate all reservation items into a single clean **`belonging`** class so every class has sufficient training examples and no empty/sparse classes degrade mAP.

| Class ID | Name | What to Label | Common Edge Cases |
|---:|---|---|---|
| `0` | `person` | Any student, staff member, or visitor in the canteen (seated on a bench/chair, seated on the floor/*lesehan*, or standing). | Label if **≥ 30%** of the body/torso is visible. Do **not** label tiny slivers of a shoulder/head (< 30%) behind a crowd. Label each person individually — never group two people in one box. |
| `1` | `belonging` | Personal items placed on a **bench, chair, *lesehan* seating mat/floor strip, or table surface** that reserve a seat: backpacks, tote bags, sling bags, handbags, unworn jackets/hoodies, laptops, books, pouches, or similar personal items. | **Worn / lap items excluded:** Never label a jacket currently worn by a person, a backpack worn on someone's back, or a bag resting on a seated person's lap / tucked under a chair table. In *lesehan* areas, label bags/items placed on the seating strip next to the low table as `belonging`. |
| `2` | `tableware` | Plates (*piring*), bowls (*mangkuk*), cups/glasses (*gelas*), bottles (*botol*), mugs, food trays (*nampan*), and takeaway food containers left on a table surface. | Label individual distinct items when separated; if plates/bowls are stacked tightly together on one tray, a single tight box around the stack/tray is acceptable. |

---

## 2. Bounding Box Rules

1. **Box tightness:** Draw boxes tightly around the visible pixels of the object. Leave no unnecessary background margin, and do not guess hidden parts extending far behind an occluder.
2. **Bottom edge accuracy matters:** Our seat-mapping pipeline projects the **bottom-center** of each bounding box onto bench and table polygons. Always make sure the bottom edge of each `person`, `belonging`, and `tableware` box rests accurately where the person/object contacts the bench, floor, or table.
3. **30% visibility threshold (people):** Label a partially occluded person if at least **30%** of their body/torso is visible. Skip extreme background occlusion where only the top of a head or one arm peeks out.
4. **No lap or under-table reservations:** Do **not** label bags, jackets, or belongings sitting on a person's lap, worn on their body, or placed on the floor under the table.
5. **Crowded benches:** Box every individual seated person separately even if their shoulders overlap. Overlapping boxes are expected and handled by interval merging in `src/seat_logic.py`.
6. **Out-of-zone background:** Still label clearly visible `person` instances walking in aisles (helps the detector learn upright vs. seated people); our zone polygons filter passers-by downstream.

---

## 3. Inter-Annotator Consistency Check (Before Full Labeling)

Before splitting the full dataset among team members:

1. Select **20 representative frames** (covering busy, medium, and quiet videos).
2. Two team members independently label the same 20 images in Roboflow without looking at each other's boxes.
3. Compare annotations per class:
   - Check **box count agreement** per image and class.
   - Check **box alignment (IoU ≥ 0.5)** on matched objects.
   - Target agreement: **≥ 85%** matched objects across all 3 classes (and ≥ 90% for `person`).
4. Review every disagreement together (especially `belonging` on laps vs. on benches, `tableware` grouping, and occluded `person` cutoffs) before scaling up annotation.

---

## 4. Export Checklist (Roboflow → `data/dataset/`)

- **Format:** YOLOv8 / YOLO11 PyTorch TXT (`images/` + `labels/`). This single format is used directly by **YOLO11s**, **YOLO11s-P2**, **RT-DETR-L**, and **Faster R-CNN** (`src/train_fasterrcnn.py`).
- **Split:** Assign splits **by whole video/session** (~70% train / 15% val / 15% test; never random frame shuffle) — see `docs/data_collection.md`.
- **Verify class order matches `configs/data.yaml`:**
  `0: person, 1: belonging, 2: tableware`.
- **Preprocessing / Augmentation in Roboflow:** Disable Roboflow random augmentations (training scripts handle horizontal flip and color/mosaic augmentation). Never enable vertical flip.
