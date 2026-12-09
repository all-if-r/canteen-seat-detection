# Annotation & Labeling Guide — "Ada Yang Duduk?"

This document defines the labeling rules for our Roboflow YOLO dataset so that all team members annotate consistently. Every annotator must read this guide before labeling any frames.

---

## 1. Class Definitions (Exact Order in `configs/data.yaml`)

| Class ID | Name | What to Label | Common Edge Cases |
|---:|---|---|---|
| `0` | `person` | Any student, staff member, or visitor in the canteen (seated or standing). | Label if **≥ 30%** of the body/torso is visible. Do **not** label tiny slivers of a shoulder/head (< 30%) behind a crowd. Label each person individually — never group two people in one box. |
| `1` | `bag` | Backpacks, tote bags, sling bags, handbags, laptop sleeves/pouches placed on a bench or table. | **Bag vs. Jacket:** A structured bag with straps/zippers is `bag`; a cloth garment draped over a bench is `jacket`. Do **not** label a bag resting on a seated person's lap or hidden under the table. |
| `2` | `helmet` | Motorcycle helmets (half-face or full-face) placed on a bench or table surface. | **On head vs. on bench:** Do **not** label a helmet being worn on someone's head or carried in their hand while walking; only label helmets resting on benches or tables where they act as reservation items. |
| `3` | `jacket` | Jackets, hoodies, sweaters, or almamater blazers draped over or folded on a bench/seat as a reservation. | **Worn vs. placed:** Never label a jacket currently worn by a person! Only label unworn jackets resting on a bench or table. |
| `4` | `laptop` | Open or closed laptops placed on a table or bench. | Exclude tablets/phones unless clearly laptop-sized; if a laptop is inside a closed bag, label it as `bag`. |
| `5` | `tableware` | Plates (*piring*), bowls (*mangkuk*), cups/glasses (*gelas*), bottles (*botol*), mugs, food trays (*nampan*), and takeaway boxes left on a table surface. | Label individual distinct items when separated; if plates/bowls are stacked tightly together on one tray, a single box around the stack/tray is acceptable so long as it stays tight. |

---

## 2. Bounding Box Rules

1. **Box tightness:** Draw boxes tightly around the visible pixels of the object. Leave no unnecessary background margin, and do not guess hidden parts extending far behind an occluder.
2. **Bottom edge accuracy matters:** Our seat-mapping pipeline projects the **bottom-center** of each bounding box onto bench and table polygons. Always make sure the bottom edge of a `person`, `bag`, `helmet`, `jacket`, `laptop`, or `tableware` box rests accurately where the person/object contacts the bench, floor, or table.
3. **30% visibility threshold (people):** Label a partially occluded person if at least **30%** of their body/torso is visible. Skip extreme background occlusion where only the top of a head or one arm peeks out.
4. **No lap or under-table reservations:** Do **not** label bags, helmets, or jackets sitting on a person's lap, worn on their back, or placed on the floor under the table. Only label belongings resting on a **bench** or **table surface**.
5. **Crowded benches:** Box every individual seated person separately even if their shoulders overlap. Overlapping boxes are expected and handled by interval merging in `src/seat_logic.py`.
6. **Out-of-zone background:** Still label clearly visible `person` instances walking in aisles (helps the detector learn upright vs. seated people); our zone polygons filter passers-by downstream.

---

## 3. Inter-Annotator Consistency Check (Before Full Labeling)

Before splitting the full dataset among team members:

1. Select **20 representative frames** (10 busy lunchtime frames + 10 quiet/reservation frames).
2. Two team members independently label the same 20 images in Roboflow without looking at each other's boxes.
3. Compare annotations per class:
   - Check **box count agreement** per image and class.
   - Check **box alignment (IoU ≥ 0.5)** on matched objects.
   - Target agreement: **≥ 85%** matched objects across all classes (and ≥ 90% for `person`, `helmet`, `bag`).
4. Review every disagreement together (especially `bag` vs. `jacket`, `tableware` grouping, and occluded `person` cutoffs) and record any refined examples below before labeling the rest of the sessions.

---

## 4. Export Checklist (Roboflow → `data/dataset/`)

- **Format:** YOLOv8 / YOLO11 PyTorch TXT (`images/` + `labels/`).
- **Split:** Assign splits **by recording session** (never random frame shuffle) — see `docs/data_collection.md`.
- **Verify class order matches `configs/data.yaml`:**
  `0: person, 1: bag, 2: helmet, 3: jacket, 4: laptop, 5: tableware`.
- **Preprocessing / Augmentation in Roboflow:** Disable Roboflow random augmentations (Ultralytics handles mosaic, HSV, and horizontal flip during training). Never enable vertical flip.
