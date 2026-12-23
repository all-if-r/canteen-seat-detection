import type {
  BackendHealthInfo,
  BenchZoneDef,
  CameraFeedEvaluated,
  ClassCounts,
  ConnectedCamera,
  DetectionBox,
  EvaluatedBench,
  EvaluatedRoom,
  EvaluatedTable,
  InferenceConfig,
  LiveCameraInferenceOverride,
  MediaInferenceResult,
  ModelId,
  ModelSpec,
  RoomOption,
  SeatSlotVisual,
  TableZoneDef,
  ZoneOption,
} from "../types/canteen";

export const MAX_UPLOAD_MB = 200;

export const ALLOWED_IMAGE_EXTS = [".jpg", ".jpeg", ".png"];
export const ALLOWED_VIDEO_EXTS = [".mp4", ".avi", ".mov"];

export const MODEL_SPECS: Record<ModelId, ModelSpec> = {
  "yolo11s-p2": {
    id: "yolo11s-p2",
    label: "YOLO11s-P2",
    paradigm: "One-Stage CNN + P2 Head",
    weights: "models/yolo11s_p2_best.pt",
    map50: 0.547,
    gpuFps: 90.7,
    latencyMs: 11.0,
  },
  yolo11s: {
    id: "yolo11s",
    label: "YOLO11s",
    paradigm: "One-Stage CNN",
    weights: "models/yolo11s_best.pt",
    map50: 0.568,
    gpuFps: 136.3,
    latencyMs: 7.3,
  },
  "rtdetr-l": {
    id: "rtdetr-l",
    label: "RT-DETR-L",
    paradigm: "Vision Transformer",
    weights: "models/rtdetr_l_best.pt",
    map50: 0.569,
    gpuFps: 61.2,
    latencyMs: 16.3,
  },
  "fasterrcnn-r50-fpn-v2": {
    id: "fasterrcnn-r50-fpn-v2",
    label: "Faster R-CNN ResNet50-FPN v2",
    paradigm: "Two-Stage CNN",
    weights: "models/fasterrcnn_best.pth",
    map50: 0.662,
    gpuFps: 16.0,
    latencyMs: 62.5,
  },
};

export const ZONE_CONFIG_FILES: ZoneOption[] = [
  { id: "auto", label: "Auto-Detect Seats & Tables (Zero-Config)" },
  { id: "none", label: "Detection Only (No Zones)" },
  { id: "kantin_img4671.json", label: "kantin_img4671.json (Calibrated)" },
  { id: "example_zone.json", label: "example_zone.json (Calibrated)" },
];

export const DEFAULT_INFERENCE_CONFIG: InferenceConfig = {
  modelId: "yolo11s",
  confThreshold: 0.35,
  iouThreshold: 0.5,
  method: "gap",
  seatWidthCm: 50,
  minItemWidthCm: 25,
  smoothingEnabled: true,
  smoothingSeconds: 3,
  zoneConfigFile: "auto",
  showBoxes: true,
  showZonePolygons: true,
  showZoneCoords: false,
};

export const CONFIGURED_API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim().replace(/\/+$/, "") || "";

let resolvedApiBaseUrl = CONFIGURED_API_BASE_URL;
let cachedBackendOnline = false;

export function getActiveApiBaseUrl(): string {
  return resolvedApiBaseUrl;
}

export function getBackendMode(): "demo" | "fastapi" {
  return cachedBackendOnline ? "fastapi" : "demo";
}

function buildApiUrl(path: string, baseOverride?: string): string {
  const base = (baseOverride !== undefined ? baseOverride : resolvedApiBaseUrl).replace(/\/+$/, "");
  return `${base}${path}`;
}

export async function probeBackendHealth(): Promise<BackendHealthInfo> {
  const candidates: string[] = [];
  if (CONFIGURED_API_BASE_URL) {
    candidates.push(CONFIGURED_API_BASE_URL);
  }
  // Same-origin proxy (/api -> http://127.0.0.1:8000 in vite dev & preview)
  if (!candidates.includes("")) {
    candidates.push("");
  }
  // Direct localhost fallback
  if (!candidates.includes("http://127.0.0.1:8000")) {
    candidates.push("http://127.0.0.1:8000");
  }

  for (const base of candidates) {
    try {
      const ctrl = new AbortController();
      const timer = window.setTimeout(() => ctrl.abort(), 2200);
      const res = await fetch(buildApiUrl("/api/v1/health", base), {
        signal: ctrl.signal,
      });
      window.clearTimeout(timer);
      if (!res.ok) continue;
      const data = await res.json();
      if (data && data.status === "ok") {
        resolvedApiBaseUrl = base;
        cachedBackendOnline = true;
        return {
          online: true,
          baseUrl: base || window.location.origin,
          device: data.device === "cuda" ? "cuda" : "cpu",
          models: Array.isArray(data.models) ? data.models : [],
          zones: Array.isArray(data.zones) && data.zones.length > 0 ? data.zones : ZONE_CONFIG_FILES,
        };
      }
    } catch {
      // try next candidate
    }
  }

  cachedBackendOnline = false;
  return {
    online: false,
    baseUrl: "",
    device: "demo",
    models: [],
    zones: ZONE_CONFIG_FILES,
  };
}

export function countDetectionClasses(detections: DetectionBox[]): ClassCounts {
  const counts: ClassCounts = { person: 0, belonging: 0, tableware: 0 };
  for (const d of detections) {
    if (d.cls === "person") counts.person += 1;
    else if (d.cls === "belonging") counts.belonging += 1;
    else if (d.cls === "tableware") counts.tableware += 1;
  }
  return counts;
}

interface RawCameraTemplate {
  cameraId: string;
  label: string;
  zoneFile: string;
  resolution: [number, number];
  sceneStyle: "indoor" | "semi-outdoor" | "lesehan";
  benches: BenchZoneDef[];
  tables: TableZoneDef[];
  baseDetections: DetectionBox[];
}

interface RawRoomTemplate {
  id: string;
  name: string;
  shortName: string;
  floorLabel: string;
  seatingTypeLabel: string;
  defaultZoneFile: string;
  cameras: RawCameraTemplate[];
}

const ROOM_TEMPLATES: RawRoomTemplate[] = [
  {
    id: "kantin-utama",
    name: "Kantin Utama Lt. 1",
    shortName: "Kantin Utama",
    floorLabel: "Gedung Kantin · Lt. 1",
    seatingTypeLabel: "Shared Long Benches",
    defaultZoneFile: "kantin_img4671.json",
    cameras: [
      {
        cameraId: "CAM-01",
        label: "CAM-01 · Main Aisle",
        zoneFile: "kantin_img4671.json",
        resolution: [1920, 1080],
        sceneStyle: "indoor",
        benches: [
          {
            id: "A1",
            tableId: "T1",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.09, 0.72],
              [0.44, 0.71],
              [0.42, 0.62],
              [0.12, 0.63],
            ],
          },
          {
            id: "A2",
            tableId: "T1",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.15, 0.5],
              [0.43, 0.49],
              [0.41, 0.43],
              [0.17, 0.44],
            ],
          },
          {
            id: "B1",
            tableId: "T2",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.54, 0.71],
              [0.9, 0.72],
              [0.87, 0.63],
              [0.56, 0.62],
            ],
          },
          {
            id: "B2",
            tableId: "T2",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.57, 0.49],
              [0.85, 0.5],
              [0.83, 0.44],
              [0.59, 0.43],
            ],
          },
        ],
        tables: [
          {
            id: "T1",
            label: "Meja T1 (Baris Kiri)",
            kind: "bench",
            benchIds: ["A1", "A2"],
            polygon: [
              [0.12, 0.63],
              [0.42, 0.62],
              [0.43, 0.5],
              [0.15, 0.5],
            ],
            mapRect: { x: 8, y: 18, w: 38, h: 30 },
          },
          {
            id: "T2",
            label: "Meja T2 (Baris Kanan)",
            kind: "bench",
            benchIds: ["B1", "B2"],
            polygon: [
              [0.56, 0.62],
              [0.87, 0.63],
              [0.85, 0.5],
              [0.57, 0.49],
            ],
            mapRect: { x: 54, y: 18, w: 38, h: 30 },
          },
        ],
        baseDetections: [
          {
            id: "d1",
            cls: "person",
            confidence: 0.91,
            x1: 0.13,
            y1: 0.48,
            x2: 0.22,
            y2: 0.71,
            benchId: "A1",
            axisStartCm: 10,
            axisEndCm: 62,
          },
          {
            id: "d2",
            cls: "person",
            confidence: 0.87,
            x1: 0.24,
            y1: 0.49,
            x2: 0.33,
            y2: 0.7,
            benchId: "A1",
            axisStartCm: 72,
            axisEndCm: 124,
          },
          {
            id: "d3",
            cls: "belonging",
            confidence: 0.74,
            x1: 0.35,
            y1: 0.61,
            x2: 0.41,
            y2: 0.69,
            benchId: "A1",
            axisStartCm: 145,
            axisEndCm: 182,
          },
          {
            id: "d4",
            cls: "person",
            confidence: 0.85,
            x1: 0.19,
            y1: 0.34,
            x2: 0.27,
            y2: 0.49,
            benchId: "A2",
            axisStartCm: 25,
            axisEndCm: 75,
          },
          {
            id: "d5",
            cls: "tableware",
            confidence: 0.66,
            x1: 0.25,
            y1: 0.53,
            x2: 0.31,
            y2: 0.58,
            tableId: "T1",
          },
          // T2: zero seated people, leftover tableware -> Needs Cleaning!
          {
            id: "d6",
            cls: "tableware",
            confidence: 0.79,
            x1: 0.64,
            y1: 0.53,
            x2: 0.71,
            y2: 0.59,
            tableId: "T2",
          },
          {
            id: "d7",
            cls: "tableware",
            confidence: 0.61,
            x1: 0.74,
            y1: 0.54,
            x2: 0.8,
            y2: 0.59,
            tableId: "T2",
          },
          {
            id: "d8",
            cls: "belonging",
            confidence: 0.52,
            x1: 0.58,
            y1: 0.62,
            x2: 0.64,
            y2: 0.69,
            benchId: "B1",
            axisStartCm: 15,
            axisEndCm: 48,
          },
        ],
      },
      {
        cameraId: "CAM-02",
        label: "CAM-02 · East Bay",
        zoneFile: "kantin_img4671.json",
        resolution: [1920, 1080],
        sceneStyle: "indoor",
        benches: [
          {
            id: "C1",
            tableId: "T3",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.14, 0.74],
              [0.52, 0.73],
              [0.5, 0.63],
              [0.17, 0.64],
            ],
          },
          {
            id: "C2",
            tableId: "T3",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.19, 0.5],
              [0.49, 0.49],
              [0.47, 0.43],
              [0.21, 0.44],
            ],
          },
        ],
        tables: [
          {
            id: "T3",
            label: "Meja T3 (Sisi Timur)",
            kind: "bench",
            benchIds: ["C1", "C2"],
            polygon: [
              [0.17, 0.64],
              [0.5, 0.63],
              [0.49, 0.5],
              [0.19, 0.5],
            ],
            mapRect: { x: 8, y: 58, w: 38, h: 30 },
          },
        ],
        baseDetections: [
          {
            id: "c2-1",
            cls: "person",
            confidence: 0.89,
            x1: 0.21,
            y1: 0.48,
            x2: 0.31,
            y2: 0.73,
            benchId: "C1",
            axisStartCm: 28,
            axisEndCm: 80,
          },
          {
            id: "c2-2",
            cls: "person",
            confidence: 0.84,
            x1: 0.37,
            y1: 0.5,
            x2: 0.46,
            y2: 0.72,
            benchId: "C1",
            axisStartCm: 118,
            axisEndCm: 170,
          },
          {
            id: "c2-3",
            cls: "person",
            confidence: 0.82,
            x1: 0.32,
            y1: 0.34,
            x2: 0.4,
            y2: 0.49,
            benchId: "C2",
            axisStartCm: 75,
            axisEndCm: 125,
          },
        ],
      },
      {
        cameraId: "CAM-03",
        label: "CAM-03 · West Counter",
        zoneFile: "kantin_img4671.json",
        resolution: [1920, 1080],
        sceneStyle: "indoor",
        benches: [
          {
            id: "D1",
            tableId: "T4",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.42, 0.73],
              [0.84, 0.74],
              [0.81, 0.64],
              [0.45, 0.63],
            ],
          },
          {
            id: "D2",
            tableId: "T4",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.47, 0.5],
              [0.8, 0.51],
              [0.78, 0.44],
              [0.49, 0.43],
            ],
          },
        ],
        tables: [
          {
            id: "T4",
            label: "Meja T4 (Dekat Stand)",
            kind: "bench",
            benchIds: ["D1", "D2"],
            polygon: [
              [0.45, 0.63],
              [0.81, 0.64],
              [0.8, 0.51],
              [0.47, 0.5],
            ],
            mapRect: { x: 54, y: 58, w: 38, h: 30 },
          },
        ],
        baseDetections: [
          {
            id: "c3-1",
            cls: "belonging",
            confidence: 0.78,
            x1: 0.52,
            y1: 0.61,
            x2: 0.6,
            y2: 0.7,
            benchId: "D1",
            axisStartCm: 38,
            axisEndCm: 75,
          },
          {
            id: "c3-2",
            cls: "tableware",
            confidence: 0.71,
            x1: 0.57,
            y1: 0.54,
            x2: 0.65,
            y2: 0.6,
            tableId: "T4",
          },
        ],
      },
      {
        cameraId: "CAM-04",
        label: "CAM-04 · South Entrance",
        zoneFile: "kantin_img4671.json",
        resolution: [1920, 1080],
        sceneStyle: "indoor",
        benches: [
          {
            id: "E1",
            tableId: "T5",
            kind: "chair",
            lengthCm: 150,
            capacity: 3,
            corners: [
              [0.24, 0.71],
              [0.72, 0.71],
              [0.69, 0.61],
              [0.27, 0.61],
            ],
          },
        ],
        tables: [
          {
            id: "T5",
            label: "Meja T5 (Pintu Masuk)",
            kind: "chair",
            benchIds: ["E1"],
            polygon: [
              [0.27, 0.61],
              [0.69, 0.61],
              [0.66, 0.49],
              [0.3, 0.49],
            ],
            mapRect: { x: 31, y: 89, w: 38, h: 9 },
          },
        ],
        baseDetections: [
          {
            id: "c4-1",
            cls: "person",
            confidence: 0.92,
            x1: 0.31,
            y1: 0.47,
            x2: 0.42,
            y2: 0.7,
            benchId: "E1",
            axisStartCm: 18,
            axisEndCm: 66,
          },
        ],
      },
    ],
  },
  {
    id: "kantin-semi-outdoor",
    name: "Kantin Semi-Outdoor",
    shortName: "Semi-Outdoor",
    floorLabel: "Teras Taman · Terbuka",
    seatingTypeLabel: "Picnic Benches & Patio Chairs",
    defaultZoneFile: "example_zone.json",
    cameras: [
      {
        cameraId: "OUT-01",
        label: "OUT-01 · Canopy Terrace",
        zoneFile: "example_zone.json",
        resolution: [1920, 1080],
        sceneStyle: "semi-outdoor",
        benches: [
          {
            id: "S1",
            tableId: "O1",
            kind: "bench",
            lengthCm: 250,
            capacity: 5,
            corners: [
              [0.1, 0.73],
              [0.48, 0.72],
              [0.46, 0.63],
              [0.13, 0.64],
            ],
          },
          {
            id: "S2",
            tableId: "O1",
            kind: "bench",
            lengthCm: 250,
            capacity: 5,
            corners: [
              [0.15, 0.51],
              [0.45, 0.5],
              [0.43, 0.44],
              [0.17, 0.45],
            ],
          },
          {
            id: "P1",
            tableId: "O2",
            kind: "chair",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.57, 0.72],
              [0.89, 0.72],
              [0.86, 0.52],
              [0.6, 0.52],
            ],
          },
        ],
        tables: [
          {
            id: "O1",
            label: "Meja Teras O1",
            kind: "bench",
            benchIds: ["S1", "S2"],
            polygon: [
              [0.13, 0.64],
              [0.46, 0.63],
              [0.45, 0.5],
              [0.15, 0.51],
            ],
            mapRect: { x: 10, y: 22, w: 38, h: 48 },
          },
          {
            id: "O2",
            label: "Meja Payung O2",
            kind: "chair",
            benchIds: ["P1"],
            polygon: [
              [0.64, 0.66],
              [0.83, 0.66],
              [0.82, 0.55],
              [0.65, 0.55],
            ],
            mapRect: { x: 56, y: 22, w: 34, h: 48 },
          },
        ],
        baseDetections: [
          {
            id: "o1-1",
            cls: "person",
            confidence: 0.9,
            x1: 0.16,
            y1: 0.5,
            x2: 0.25,
            y2: 0.72,
            benchId: "S1",
            axisStartCm: 20,
            axisEndCm: 72,
          },
          {
            id: "o1-2",
            cls: "belonging",
            confidence: 0.77,
            x1: 0.34,
            y1: 0.62,
            x2: 0.41,
            y2: 0.7,
            benchId: "S1",
            axisStartCm: 155,
            axisEndCm: 192,
          },
          {
            id: "o1-3",
            cls: "tableware",
            confidence: 0.72,
            x1: 0.68,
            y1: 0.58,
            x2: 0.76,
            y2: 0.64,
            tableId: "O2",
          },
        ],
      },
      {
        cameraId: "OUT-02",
        label: "OUT-02 · Garden Side",
        zoneFile: "example_zone.json",
        resolution: [1920, 1080],
        sceneStyle: "semi-outdoor",
        benches: [
          {
            id: "S3",
            tableId: "O3",
            kind: "bench",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.24, 0.71],
              [0.74, 0.71],
              [0.71, 0.62],
              [0.27, 0.62],
            ],
          },
        ],
        tables: [
          {
            id: "O3",
            label: "Meja Taman O3",
            kind: "bench",
            benchIds: ["S3"],
            polygon: [
              [0.27, 0.62],
              [0.71, 0.62],
              [0.68, 0.5],
              [0.3, 0.5],
            ],
            mapRect: { x: 26, y: 74, w: 48, h: 18 },
          },
        ],
        baseDetections: [
          {
            id: "o2-1",
            cls: "person",
            confidence: 0.88,
            x1: 0.31,
            y1: 0.49,
            x2: 0.41,
            y2: 0.7,
            benchId: "S3",
            axisStartCm: 20,
            axisEndCm: 72,
          },
          {
            id: "o2-2",
            cls: "person",
            confidence: 0.86,
            x1: 0.53,
            y1: 0.5,
            x2: 0.62,
            y2: 0.7,
            benchId: "S3",
            axisStartCm: 112,
            axisEndCm: 164,
          },
        ],
      },
    ],
  },
  {
    id: "area-lesehan",
    name: "Area Lesehan",
    shortName: "Area Lesehan",
    floorLabel: "Paviliun Lesehan · Matras",
    seatingTypeLabel: "Floor Mat Tables (Lesehan)",
    defaultZoneFile: "lesehan_cam1.json",
    cameras: [
      {
        cameraId: "LSH-01",
        label: "LSH-01 · Lesehan Utara",
        zoneFile: "lesehan_cam1.json",
        resolution: [1920, 1080],
        sceneStyle: "lesehan",
        benches: [
          {
            id: "M1",
            tableId: "L1",
            kind: "lesehan",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.11, 0.74],
              [0.46, 0.74],
              [0.44, 0.64],
              [0.14, 0.64],
            ],
          },
          {
            id: "M2",
            tableId: "L1",
            kind: "lesehan",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.16, 0.52],
              [0.43, 0.52],
              [0.41, 0.45],
              [0.18, 0.45],
            ],
          },
          {
            id: "M3",
            tableId: "L2",
            kind: "lesehan",
            lengthCm: 200,
            capacity: 4,
            corners: [
              [0.54, 0.74],
              [0.88, 0.74],
              [0.86, 0.64],
              [0.56, 0.64],
            ],
          },
        ],
        tables: [
          {
            id: "L1",
            label: "Lesehan L1",
            kind: "lesehan",
            benchIds: ["M1", "M2"],
            polygon: [
              [0.14, 0.64],
              [0.44, 0.64],
              [0.43, 0.52],
              [0.16, 0.52],
            ],
            mapRect: { x: 10, y: 20, w: 38, h: 52 },
          },
          {
            id: "L2",
            label: "Lesehan L2",
            kind: "lesehan",
            benchIds: ["M3"],
            polygon: [
              [0.56, 0.64],
              [0.86, 0.64],
              [0.84, 0.52],
              [0.58, 0.52],
            ],
            mapRect: { x: 54, y: 20, w: 36, h: 52 },
          },
        ],
        baseDetections: [
          {
            id: "l1-1",
            cls: "person",
            confidence: 0.91,
            x1: 0.16,
            y1: 0.54,
            x2: 0.25,
            y2: 0.73,
            benchId: "M1",
            axisStartCm: 15,
            axisEndCm: 65,
          },
          {
            id: "l1-2",
            cls: "person",
            confidence: 0.88,
            x1: 0.28,
            y1: 0.55,
            x2: 0.37,
            y2: 0.73,
            benchId: "M1",
            axisStartCm: 80,
            axisEndCm: 132,
          },
          {
            id: "l1-3",
            cls: "belonging",
            confidence: 0.76,
            x1: 0.6,
            y1: 0.64,
            x2: 0.68,
            y2: 0.72,
            benchId: "M3",
            axisStartCm: 35,
            axisEndCm: 75,
          },
          {
            id: "l1-4",
            cls: "tableware",
            confidence: 0.68,
            x1: 0.66,
            y1: 0.55,
            x2: 0.75,
            y2: 0.61,
            tableId: "L2",
          },
        ],
      },
    ],
  },
];

/**
 * Mirrors Python `src/seat_logic.py` (Gap / Slot / Capacity methods) so every UI
 * slider & dropdown immediately updates seat counts & visual slot bars accurately.
 */
function evaluateBench(
  bench: BenchZoneDef,
  detections: DetectionBox[],
  config: InferenceConfig
): EvaluatedBench {
  const seatWidth = Math.max(30, config.seatWidthCm);
  const minItem = Math.max(10, config.minItemWidthCm);
  const effectiveCap =
    config.method === "capacity"
      ? bench.capacity
      : Math.max(1, Math.floor(bench.lengthCm / seatWidth));

  const benchDets = detections.filter(
    (d) => d.benchId === bench.id && d.confidence >= config.confThreshold
  );

  const personDets = benchDets.filter((d) => d.cls === "person");
  const belongingDets = benchDets.filter(
    (d) =>
      d.cls === "belonging" &&
      (d.axisEndCm ?? 0) - (d.axisStartCm ?? 0) >= minItem
  );

  const occupied = Math.min(effectiveCap, personDets.length);
  const reserved = Math.min(
    Math.max(0, effectiveCap - occupied),
    belongingDets.length
  );

  let free = 0;

  if (config.method === "gap") {
    // Sort occupied + reserved intervals along bench length and count contiguous free gaps >= seatWidthCm
    const intervals = [...personDets, ...belongingDets]
      .map((d) => [
        Math.max(0, d.axisStartCm ?? 0),
        Math.min(bench.lengthCm, d.axisEndCm ?? seatWidth),
      ])
      .sort((a, b) => a[0] - b[0]);

    const merged: Array<[number, number]> = [];
    for (const [s, e] of intervals) {
      if (merged.length === 0 || s > merged[merged.length - 1][1]) {
        merged.push([s, e]);
      } else {
        merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], e);
      }
    }

    let cursor = 0;
    for (const [s, e] of merged) {
      const gap = s - cursor;
      if (gap >= seatWidth) {
        free += Math.floor(gap / seatWidth);
      }
      cursor = Math.max(cursor, e);
    }
    const tailGap = bench.lengthCm - cursor;
    if (tailGap >= seatWidth) {
      free += Math.floor(tailGap / seatWidth);
    }
    free = Math.min(Math.max(0, effectiveCap - occupied - reserved), free);
  } else if (config.method === "slot") {
    const slotCount = effectiveCap;
    const slotStates: Array<"free" | "occupied" | "reserved"> =
      Array.from({ length: slotCount }, () => "free");
    for (const d of belongingDets) {
      const mid = ((d.axisStartCm ?? 0) + (d.axisEndCm ?? seatWidth)) * 0.5;
      const idx = Math.min(slotCount - 1, Math.max(0, Math.floor(mid / seatWidth)));
      slotStates[idx] = "reserved";
    }
    for (const d of personDets) {
      const mid = ((d.axisStartCm ?? 0) + (d.axisEndCm ?? seatWidth)) * 0.5;
      const idx = Math.min(slotCount - 1, Math.max(0, Math.floor(mid / seatWidth)));
      slotStates[idx] = "occupied";
    }
    free = slotStates.filter((s) => s === "free").length;
  } else {
    free = Math.max(0, bench.capacity - occupied - reserved);
  }

  // Build ordered slot visuals matching exact free/occupied/reserved counts (+ blocked fragmented gaps)
  const slots: SeatSlotVisual[] = [];
  for (let i = 0; i < occupied; i += 1) {
    slots.push({ index: slots.length, status: "occupied" });
  }
  for (let i = 0; i < reserved; i += 1) {
    slots.push({ index: slots.length, status: "reserved" });
  }
  for (let i = 0; i < free; i += 1) {
    slots.push({ index: slots.length, status: "free" });
  }
  while (slots.length < effectiveCap) {
    slots.push({ index: slots.length, status: "blocked" });
  }

  return {
    id: bench.id,
    tableId: bench.tableId,
    kind: bench.kind,
    lengthCm: bench.lengthCm,
    capacity: effectiveCap,
    free,
    occupied,
    reserved,
    slots,
    corners: bench.corners,
  };
}

function jitterDetections(
  base: DetectionBox[],
  tick: number,
  config: InferenceConfig
): DetectionBox[] {
  const modelBoost =
    config.modelId === "fasterrcnn-r50-fpn-v2"
      ? 0.04
      : config.modelId === "rtdetr-l"
      ? 0.02
      : config.modelId === "yolo11s-p2"
      ? 0.015
      : 0;

  const amp = config.smoothingEnabled ? 0.0025 : 0.009;

  return base
    .map((d, i) => {
      const dx = Math.sin(tick * 0.7 + i * 1.9) * amp;
      const dy = Math.cos(tick * 0.6 + i * 2.3) * amp;
      const conf = Math.min(
        0.98,
        Math.max(0.25, Number((d.confidence + modelBoost + Math.sin(tick + i) * 0.015).toFixed(2)))
      );
      return {
        ...d,
        confidence: conf,
        x1: Math.max(0.01, Math.min(0.95, d.x1 + dx)),
        y1: Math.max(0.01, Math.min(0.95, d.y1 + dy)),
        x2: Math.max(0.04, Math.min(0.99, d.x2 + dx)),
        y2: Math.max(0.04, Math.min(0.99, d.y2 + dy)),
      };
    })
    .filter((d) => d.confidence >= config.confThreshold);
}

export function evaluateAllRooms(
  config: InferenceConfig,
  tick: number
): EvaluatedRoom[] {
  const model = MODEL_SPECS[config.modelId];

  return ROOM_TEMPLATES.map((roomTpl, roomIdx) => {
    const cameras = roomTpl.cameras.map((camTpl, camIdx) => {
      const dets = jitterDetections(
        camTpl.baseDetections,
        tick + roomIdx * 3 + camIdx * 5,
        config
      );

      const evaluatedBenches = camTpl.benches.map((b) =>
        evaluateBench(b, dets, config)
      );
      const benchById = new Map(evaluatedBenches.map((b) => [b.id, b]));

      const tables: EvaluatedTable[] = camTpl.tables.map((t) => {
        const tBenches = t.benchIds
          .map((bid) => benchById.get(bid))
          .filter((x): x is EvaluatedBench => Boolean(x));

        const free = tBenches.reduce((acc, b) => acc + b.free, 0);
        const occupied = tBenches.reduce((acc, b) => acc + b.occupied, 0);
        const reserved = tBenches.reduce((acc, b) => acc + b.reserved, 0);
        const capacity = tBenches.reduce((acc, b) => acc + b.capacity, 0);

        const tablewareCount = dets.filter(
          (d) => d.cls === "tableware" && d.tableId === t.id
        ).length;
        const needsCleaning = tablewareCount > 0 && occupied === 0;

        return {
          id: t.id,
          label: t.label,
          kind: t.kind,
          benches: tBenches,
          free,
          occupied,
          reserved,
          capacity,
          needsCleaning,
          tablewareCount,
          polygon: t.polygon,
          mapRect: t.mapRect,
        };
      });

      const fpsJitter = Math.sin(tick * 0.9 + camIdx) * (model.gpuFps * 0.025);
      const fps = Number(Math.max(4, model.gpuFps + fpsJitter).toFixed(1));
      const latencyMs = Number((1000 / fps).toFixed(1));

      return {
        cameraId: camTpl.cameraId,
        label: camTpl.label,
        sourceKind: "demo" as const,
        zoneFile: config.zoneConfigFile || camTpl.zoneFile,
        resolution: camTpl.resolution,
        fps,
        latencyMs,
        detections: dets,
        tables,
        status: "online" as const,
        sceneStyle: camTpl.sceneStyle,
      };
    });

    const allTables = cameras.flatMap((c) => c.tables);
    const summary = {
      free: allTables.reduce((acc, t) => acc + t.free, 0),
      occupied: allTables.reduce((acc, t) => acc + t.occupied, 0),
      reserved: allTables.reduce((acc, t) => acc + t.reserved, 0),
      needsCleaningTables: allTables.filter((t) => t.needsCleaning).length,
      totalCapacity: allTables.reduce((acc, t) => acc + t.capacity, 0),
    };

    return {
      id: roomTpl.id,
      name: roomTpl.name,
      shortName: roomTpl.shortName,
      floorLabel: roomTpl.floorLabel,
      seatingTypeLabel: roomTpl.seatingTypeLabel,
      defaultZoneFile: roomTpl.defaultZoneFile,
      cameras,
      tables: allTables,
      summary,
      updatedAt: Date.now(),
    };
  });
}

export const ROOM_OPTIONS: RoomOption[] = ROOM_TEMPLATES.map((r) => ({
  id: r.id,
  name: r.name,
  shortName: r.shortName,
  floorLabel: r.floorLabel,
  seatingTypeLabel: r.seatingTypeLabel,
  defaultZoneFile: r.defaultZoneFile,
}));

export function createDemoConnectedCameras(): ConnectedCamera[] {
  const now = Date.now();
  return ROOM_TEMPLATES.flatMap((room) =>
    room.cameras.map((cam) => ({
      id: cam.cameraId,
      label: cam.label,
      roomId: room.id,
      sourceKind: "demo" as const,
      zoneFile: cam.zoneFile,
      templateCameraId: cam.cameraId,
      connectedAt: now,
    }))
  );
}

/**
 * Evaluates ONLY rooms that have at least one actively connected camera (real webcam,
 * RTSP/HLS/MJPEG stream, or user-triggered demo stream). Returns [] when disconnected.
 * When live FastAPI inference overrides exist for a webcam/stream camera, real detections
 * and seat evaluations replace the mock template cleanly.
 */
export function evaluateConnectedRooms(
  connectedCameras: ConnectedCamera[],
  config: InferenceConfig,
  tick: number,
  liveOverrides: Record<string, LiveCameraInferenceOverride> = {}
): EvaluatedRoom[] {
  if (connectedCameras.length === 0) return [];
  const model = MODEL_SPECS[config.modelId];

  const byRoom = new Map<string, ConnectedCamera[]>();
  for (const cam of connectedCameras) {
    const list = byRoom.get(cam.roomId) ?? [];
    list.push(cam);
    byRoom.set(cam.roomId, list);
  }

  const rooms: EvaluatedRoom[] = [];

  for (const roomTpl of ROOM_TEMPLATES) {
    const roomCams = byRoom.get(roomTpl.id);
    if (!roomCams || roomCams.length === 0) continue;

    const evaluatedCameras: CameraFeedEvaluated[] = roomCams.map(
      (connCam, camIdx) => {
        const liveOverride = liveOverrides[connCam.id];
        if (liveOverride) {
          return {
            cameraId: connCam.id,
            label: connCam.label,
            sourceKind: connCam.sourceKind,
            streamUrl: connCam.streamUrl,
            streamMjpegUrl: connCam.streamMjpegUrl,
            mediaStream: connCam.mediaStream,
            zoneFile: connCam.zoneFile || config.zoneConfigFile,
            resolution: liveOverride.resolution,
            fps: liveOverride.fps,
            latencyMs: liveOverride.latencyMs,
            detections: liveOverride.detections,
            tables: liveOverride.tables,
            classCounts: liveOverride.classCounts,
            backendPowered: true,
            status: "online" as const,
            sceneStyle: roomTpl.cameras[0]?.sceneStyle ?? "indoor",
          };
        }

        // For real webcam/stream cameras waiting on first FastAPI frame when backend is online,
        // don't overlay fake demo detections on top of the live video!
        if (
          (connCam.sourceKind === "webcam" || connCam.sourceKind === "stream") &&
          cachedBackendOnline
        ) {
          return {
            cameraId: connCam.id,
            label: connCam.label,
            sourceKind: connCam.sourceKind,
            streamUrl: connCam.streamUrl,
            streamMjpegUrl: connCam.streamMjpegUrl,
            mediaStream: connCam.mediaStream,
            zoneFile: connCam.zoneFile || config.zoneConfigFile,
            resolution: [1280, 720],
            fps: 0,
            latencyMs: 0,
            detections: [],
            tables: [],
            classCounts: { person: 0, belonging: 0, tableware: 0 },
            backendPowered: true,
            status: "online" as const,
            sceneStyle: roomTpl.cameras[0]?.sceneStyle ?? "indoor",
          };
        }

        const camTpl =
          roomTpl.cameras.find((c) => c.cameraId === connCam.templateCameraId) ??
          roomTpl.cameras[camIdx % roomTpl.cameras.length];

        const dets = jitterDetections(
          camTpl.baseDetections,
          tick + camIdx * 5,
          config
        );

        const evaluatedBenches = camTpl.benches.map((b) =>
          evaluateBench(b, dets, config)
        );
        const benchById = new Map(evaluatedBenches.map((b) => [b.id, b]));

        const tables: EvaluatedTable[] = camTpl.tables.map((t) => {
          const tBenches = t.benchIds
            .map((bid) => benchById.get(bid))
            .filter((x): x is EvaluatedBench => Boolean(x));

          const free = tBenches.reduce((acc, b) => acc + b.free, 0);
          const occupied = tBenches.reduce((acc, b) => acc + b.occupied, 0);
          const reserved = tBenches.reduce((acc, b) => acc + b.reserved, 0);
          const capacity = tBenches.reduce((acc, b) => acc + b.capacity, 0);

          const tablewareCount = dets.filter(
            (d) => d.cls === "tableware" && d.tableId === t.id
          ).length;
          const needsCleaning = tablewareCount > 0 && occupied === 0;

          return {
            id: t.id,
            label: t.label,
            kind: t.kind,
            benches: tBenches,
            free,
            occupied,
            reserved,
            capacity,
            needsCleaning,
            tablewareCount,
            polygon: t.polygon,
            mapRect: t.mapRect,
          };
        });

        const fpsJitter =
          Math.sin(tick * 0.9 + camIdx) * (model.gpuFps * 0.025);
        const fps = Number(Math.max(4, model.gpuFps + fpsJitter).toFixed(1));
        const latencyMs = Number((1000 / fps).toFixed(1));

        return {
          cameraId: connCam.id,
          label: connCam.label,
          sourceKind: connCam.sourceKind,
          streamUrl: connCam.streamUrl,
          streamMjpegUrl: connCam.streamMjpegUrl,
          mediaStream: connCam.mediaStream,
          zoneFile: connCam.zoneFile || config.zoneConfigFile,
          resolution: camTpl.resolution,
          fps,
          latencyMs,
          detections: dets,
          tables,
          classCounts: countDetectionClasses(dets),
          backendPowered: false,
          status: "online" as const,
          sceneStyle: camTpl.sceneStyle,
        };
      }
    );

    const allTables = evaluatedCameras.flatMap((c) => c.tables);
    const aggCounts: ClassCounts = evaluatedCameras.reduce(
      (acc, c) => ({
        person: acc.person + (c.classCounts?.person ?? 0),
        belonging: acc.belonging + (c.classCounts?.belonging ?? 0),
        tableware: acc.tableware + (c.classCounts?.tableware ?? 0),
      }),
      { person: 0, belonging: 0, tableware: 0 }
    );
    const summary = {
      free: allTables.reduce((acc, t) => acc + t.free, 0),
      occupied: allTables.reduce((acc, t) => acc + t.occupied, 0),
      reserved: allTables.reduce((acc, t) => acc + t.reserved, 0),
      needsCleaningTables: allTables.filter((t) => t.needsCleaning).length,
      totalCapacity: allTables.reduce((acc, t) => acc + t.capacity, 0),
    };

    rooms.push({
      id: roomTpl.id,
      name: roomTpl.name,
      shortName: roomTpl.shortName,
      floorLabel: roomTpl.floorLabel,
      seatingTypeLabel: roomTpl.seatingTypeLabel,
      defaultZoneFile: roomTpl.defaultZoneFile,
      cameras: evaluatedCameras,
      tables: allTables,
      summary,
      classCounts: aggCounts,
      updatedAt: Date.now(),
    });
  }

  return rooms;
}

export function buildEvaluatedRoomFromTables(
  tables: EvaluatedTable[],
  name = "Uploaded Media Analysis",
  classCounts?: ClassCounts
): EvaluatedRoom {
  const summary = {
    free: tables.reduce((acc, t) => acc + t.free, 0),
    occupied: tables.reduce((acc, t) => acc + t.occupied, 0),
    reserved: tables.reduce((acc, t) => acc + t.reserved, 0),
    needsCleaningTables: tables.filter((t) => t.needsCleaning).length,
    totalCapacity: tables.reduce((acc, t) => acc + t.capacity, 0),
  };

  return {
    id: "upload-session",
    name,
    shortName: "Upload",
    floorLabel: "Offline Media Inference",
    seatingTypeLabel:
      tables.length > 0 ? "Zone-Matched Evaluation" : "Detection Only Mode",
    defaultZoneFile: "kantin_img4671.json",
    cameras: [],
    tables,
    summary,
    classCounts,
    updatedAt: Date.now(),
  };
}

export function getRoomTemplateIds(): string[] {
  return ROOM_TEMPLATES.map((r) => r.id);
}

/**
 * Runs real image or video inference via FastAPI (`/api/v1/infer/image` or `/api/v1/infer/video`).
 * Falls back cleanly to deterministic demo overlays ONLY when FastAPI is unreachable.
 */
export async function runMediaInference(
  file: File,
  config: InferenceConfig,
  mediaKind: "image" | "video",
  signal?: AbortSignal
): Promise<MediaInferenceResult> {
  if (cachedBackendOnline) {
    const endpoint =
      mediaKind === "video" ? "/api/v1/infer/video" : "/api/v1/infer/image";
    const body = new FormData();
    body.append("file", file);
    body.append("config", JSON.stringify(config));
    if (mediaKind === "video") {
      body.append("sample_fps", "2.0");
    }

    const res = await fetch(buildApiUrl(endpoint), {
      method: "POST",
      body,
      signal,
    });
    if (!res.ok) {
      let detail = `FastAPI returned HTTP ${res.status}`;
      try {
        const errJson = await res.json();
        if (errJson?.detail) detail = String(errJson.detail);
      } catch {
        // ignore JSON parse error
      }
      throw new Error(detail);
    }

    const data = await res.json();
    if (mediaKind === "video") {
      const frames = Array.isArray(data.frames) ? data.frames : [];
      const first = frames[0] ?? {
        timeSec: 0,
        detections: [],
        tables: [],
        classCounts: { person: 0, belonging: 0, tableware: 0 },
      };
      return {
        kind: "video",
        source: "fastapi",
        device: String(data.device || "cpu"),
        modelId: config.modelId,
        weights: data.weights,
        imageSize: Array.isArray(data.imageSize) ? data.imageSize : [1280, 720],
        latencyMs: Number(data.avgLatencyMs ?? 0),
        fps: Number(data.avgFps ?? 0),
        detections: first.detections ?? [],
        tables: first.tables ?? [],
        classCounts: first.classCounts ?? countDetectionClasses(first.detections ?? []),
        zoneApplied: Boolean(data.zoneApplied),
        zoneWarnings: Array.isArray(data.zoneWarnings) ? data.zoneWarnings : [],
        durationSec: Number(data.durationSec ?? 0),
        videoFps: Number(data.videoFps ?? 30),
        sampleFps: Number(data.sampleFps ?? 2),
        totalFramesSampled: Number(data.totalFramesSampled ?? frames.length),
        frames,
      };
    }

    return {
      kind: "image",
      source: "fastapi",
      device: String(data.device || "cpu"),
      modelId: config.modelId,
      weights: data.weights,
      imageSize: Array.isArray(data.imageSize) ? data.imageSize : [1280, 720],
      latencyMs: Number(data.latencyMs ?? 0),
      fps: Number(data.fps ?? 0),
      detections: Array.isArray(data.detections) ? data.detections : [],
      tables: Array.isArray(data.tables) ? data.tables : [],
      classCounts:
        data.classCounts ??
        countDetectionClasses(Array.isArray(data.detections) ? data.detections : []),
      zoneApplied: Boolean(data.zoneApplied),
      zoneWarnings: Array.isArray(data.zoneWarnings) ? data.zoneWarnings : [],
    };
  }

  // Deterministic demo fallback when FastAPI backend is offline
  const matchingRoom =
    ROOM_TEMPLATES.find((r) => r.defaultZoneFile === config.zoneConfigFile) ??
    ROOM_TEMPLATES[0];
  const rooms = evaluateAllRooms(config, 1);
  const evaluated = rooms.find((r) => r.id === matchingRoom.id) ?? rooms[0];
  const primaryCam = evaluated.cameras[0];
  const counts = countDetectionClasses(primaryCam.detections);

  return {
    kind: mediaKind,
    source: "demo",
    device: "demo",
    modelId: config.modelId,
    imageSize: primaryCam.resolution,
    latencyMs: primaryCam.latencyMs,
    fps: primaryCam.fps,
    detections: primaryCam.detections,
    tables: config.zoneConfigFile === "none" ? [] : primaryCam.tables,
    classCounts: counts,
    zoneApplied: config.zoneConfigFile !== "none",
    zoneWarnings: [],
  };
}

export async function inferLiveWebcamFrame(
  blob: Blob,
  cameraId: string,
  config: InferenceConfig,
  signal?: AbortSignal
): Promise<LiveCameraInferenceOverride> {
  const body = new FormData();
  body.append("file", blob, "frame.jpg");
  body.append("camera_id", cameraId);
  body.append("config", JSON.stringify(config));

  const res = await fetch(buildApiUrl("/api/v1/infer/frame"), {
    method: "POST",
    body,
    signal,
  });
  if (!res.ok) {
    throw new Error(`Live frame inference failed (HTTP ${res.status})`);
  }
  const data = await res.json();
  return {
    cameraId,
    detections: Array.isArray(data.detections) ? data.detections : [],
    tables: Array.isArray(data.tables) ? data.tables : [],
    classCounts: data.classCounts ?? { person: 0, belonging: 0, tableware: 0 },
    resolution: Array.isArray(data.imageSize) ? data.imageSize : [1280, 720],
    fps: Number(data.fps ?? 0),
    latencyMs: Number(data.latencyMs ?? 0),
    zoneApplied: Boolean(data.zoneApplied),
    device: String(data.device || "cpu"),
    updatedAt: Date.now(),
  };
}

export async function connectBackendStream(
  cameraId: string,
  streamUrl: string,
  config: InferenceConfig
): Promise<{
  streamId: string;
  mjpegUrl: string;
  imageSize: [number, number];
}> {
  const res = await fetch(buildApiUrl("/api/v1/streams/connect"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cameraId, streamUrl, config }),
  });
  if (!res.ok) {
    let detail = `Failed to connect CCTV stream (HTTP ${res.status})`;
    try {
      const errJson = await res.json();
      if (errJson?.detail) detail = String(errJson.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  const data = await res.json();
  return {
    streamId: String(data.streamId),
    mjpegUrl: buildApiUrl(String(data.mjpegUrl)),
    imageSize: Array.isArray(data.imageSize) ? data.imageSize : [1280, 720],
  };
}

export async function fetchBackendStreamState(
  streamId: string
): Promise<LiveCameraInferenceOverride | null> {
  const res = await fetch(
    buildApiUrl(`/api/v1/streams/${encodeURIComponent(streamId)}/state`)
  );
  if (!res.ok) return null;
  const data = await res.json();
  return {
    cameraId: streamId,
    detections: Array.isArray(data.detections) ? data.detections : [],
    tables: Array.isArray(data.tables) ? data.tables : [],
    classCounts: data.classCounts ?? { person: 0, belonging: 0, tableware: 0 },
    resolution: Array.isArray(data.imageSize) ? data.imageSize : [1280, 720],
    fps: Number(data.fps ?? 0),
    latencyMs: Number(data.latencyMs ?? 0),
    zoneApplied: Boolean(data.zoneApplied),
    device: String(data.device || "cpu"),
    updatedAt: Date.now(),
  };
}

export async function patchBackendStreamConfig(
  streamId: string,
  config: InferenceConfig
): Promise<void> {
  if (!cachedBackendOnline) return;
  await fetch(
    buildApiUrl(`/api/v1/streams/${encodeURIComponent(streamId)}/config`),
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config }),
    }
  ).catch(() => {
    // ignore transient errors
  });
}

export async function disconnectBackendStream(streamId: string): Promise<void> {
  if (!cachedBackendOnline) return;
  await fetch(buildApiUrl(`/api/v1/streams/${encodeURIComponent(streamId)}`), {
    method: "DELETE",
  }).catch(() => {
    // ignore
  });
}
