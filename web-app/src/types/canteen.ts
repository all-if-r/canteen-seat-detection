export type DetectionClass = "person" | "belonging" | "tableware";

export type SeatStatus = "free" | "occupied" | "reserved" | "cleaning";

export type SeatingKind = "bench" | "chair" | "lesehan";

export type SeatCountingMethod = "gap" | "slot" | "capacity";

export type AppMode = "connect" | "upload" | "live";

export type LiveGridLayout = "1x1" | "2x2" | "split";

export type CameraSourceKind = "webcam" | "stream" | "demo";

export type ModelId =
  | "yolo11s-p2"
  | "yolo11s"
  | "rtdetr-l"
  | "fasterrcnn-r50-fpn-v2";

export interface ClassCounts {
  person: number;
  belonging: number;
  tableware: number;
}

export interface ZoneOption {
  id: string;
  label: string;
  camera_id?: string | null;
  image_size?: [number, number] | null;
  bench_count?: number;
  table_count?: number;
  total_capacity?: number;
}

export interface BackendModelStatus {
  id: ModelId;
  label: string;
  paradigm: string;
  weights: string;
  exists: boolean;
  loaded: boolean;
  map50: number;
  gpuFps: number;
}

export interface BackendHealthInfo {
  online: boolean;
  baseUrl: string;
  device: "cuda" | "cpu" | "demo";
  models: BackendModelStatus[];
  zones: ZoneOption[];
}

export interface ModelSpec {
  id: ModelId;
  label: string;
  paradigm: string;
  weights: string;
  map50: number;
  gpuFps: number;
  latencyMs: number;
}

export interface InferenceConfig {
  modelId: ModelId;
  confThreshold: number;
  iouThreshold: number;
  method: SeatCountingMethod;
  seatWidthCm: number;
  minItemWidthCm: number;
  smoothingEnabled: boolean;
  smoothingSeconds: number;
  zoneConfigFile: string;
  showBoxes: boolean;
  showZonePolygons: boolean;
  showZoneCoords: boolean;
}

export interface ConnectedCamera {
  id: string;
  label: string;
  roomId: string;
  sourceKind: CameraSourceKind;
  zoneFile: string;
  streamUrl?: string;
  streamMjpegUrl?: string;
  deviceId?: string;
  mediaStream?: MediaStream;
  templateCameraId?: string;
  connectedAt: number;
}

export interface DetectionBox {
  id: string;
  cls: DetectionClass;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  benchId?: string;
  tableId?: string;
  axisStartCm?: number;
  axisEndCm?: number;
}

export interface BenchZoneDef {
  id: string;
  tableId: string;
  kind: SeatingKind;
  lengthCm: number;
  capacity: number;
  corners: Array<[number, number]>;
}

export interface TableZoneDef {
  id: string;
  label: string;
  kind: SeatingKind;
  benchIds: string[];
  polygon: Array<[number, number]>;
  mapRect: { x: number; y: number; w: number; h: number };
}

export interface SeatSlotVisual {
  index: number;
  status: "free" | "occupied" | "reserved" | "blocked";
}

export interface EvaluatedBench {
  id: string;
  tableId: string;
  kind: SeatingKind;
  lengthCm: number;
  capacity: number;
  free: number;
  occupied: number;
  reserved: number;
  slots: SeatSlotVisual[];
  corners: Array<[number, number]>;
}

export interface EvaluatedTable {
  id: string;
  label: string;
  kind: SeatingKind;
  benches: EvaluatedBench[];
  free: number;
  occupied: number;
  reserved: number;
  capacity: number;
  needsCleaning: boolean;
  tablewareCount: number;
  polygon: Array<[number, number]>;
  mapRect: { x: number; y: number; w: number; h: number };
}

export interface LiveCameraInferenceOverride {
  cameraId: string;
  detections: DetectionBox[];
  tables: EvaluatedTable[];
  classCounts: ClassCounts;
  resolution: [number, number];
  fps: number;
  latencyMs: number;
  zoneApplied: boolean;
  device: string;
  updatedAt: number;
}

export interface VideoTimelineFrame {
  timeSec: number;
  detections: DetectionBox[];
  tables: EvaluatedTable[];
  classCounts: ClassCounts;
}

export interface MediaInferenceResult {
  kind: "image" | "video";
  source: "demo" | "fastapi";
  device: string;
  modelId: ModelId;
  weights?: string;
  imageSize: [number, number];
  latencyMs: number;
  fps: number;
  detections: DetectionBox[];
  tables: EvaluatedTable[];
  classCounts: ClassCounts;
  zoneApplied: boolean;
  zoneWarnings: string[];
  // Video-only fields
  durationSec?: number;
  videoFps?: number;
  sampleFps?: number;
  totalFramesSampled?: number;
  frames?: VideoTimelineFrame[];
}

export interface CameraFeedEvaluated {
  cameraId: string;
  label: string;
  sourceKind: CameraSourceKind;
  streamUrl?: string;
  streamMjpegUrl?: string;
  mediaStream?: MediaStream;
  zoneFile: string;
  resolution: [number, number];
  fps: number;
  latencyMs: number;
  detections: DetectionBox[];
  tables: EvaluatedTable[];
  classCounts?: ClassCounts;
  backendPowered?: boolean;
  status: "online" | "standby";
  sceneStyle: "indoor" | "semi-outdoor" | "lesehan";
}

export interface RoomSummary {
  free: number;
  occupied: number;
  reserved: number;
  needsCleaningTables: number;
  totalCapacity: number;
}

export interface EvaluatedRoom {
  id: string;
  name: string;
  shortName: string;
  floorLabel: string;
  seatingTypeLabel: string;
  defaultZoneFile: string;
  cameras: CameraFeedEvaluated[];
  tables: EvaluatedTable[];
  summary: RoomSummary;
  classCounts?: ClassCounts;
  updatedAt: number;
}

export interface RoomOption {
  id: string;
  name: string;
  shortName: string;
  floorLabel: string;
  seatingTypeLabel: string;
  defaultZoneFile: string;
}

export interface DisplaySyncMessage {
  type: "ROOM_STATE_UPDATE";
  roomId: string;
  room: EvaluatedRoom;
  activeModel: ModelSpec;
  backendMode: "demo" | "fastapi";
  sentAt: number;
}
