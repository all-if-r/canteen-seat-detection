import { useEffect, useRef } from "react";
import {
  Columns2,
  Grid2x2,
  Maximize2,
  Plus,
  PowerOff,
  Unplug,
} from "lucide-react";
import { inferLiveWebcamFrame } from "../services/inferenceApi";
import type {
  CameraFeedEvaluated,
  DetectionClass,
  EvaluatedRoom,
  InferenceConfig,
  LiveCameraInferenceOverride,
  LiveGridLayout,
  ModelSpec,
} from "../types/canteen";

interface CameraFeedViewProps {
  room: EvaluatedRoom;
  config: InferenceConfig;
  activeModel: ModelSpec;
  backendOnline: boolean;
  layout: LiveGridLayout;
  onLayoutChange: (layout: LiveGridLayout) => void;
  selectedCameraId: string;
  onSelectCamera: (cameraId: string) => void;
  highlightedTableId: string | null;
  onSelectTable: (tableId: string | null) => void;
  onLiveInferenceUpdate: (
    cameraId: string,
    result: LiveCameraInferenceOverride
  ) => void;
  onAddCamera: () => void;
  onDisconnectCamera: (cameraId: string) => void;
  onDisconnectAll: () => void;
}

const CLASS_COLORS: Record<DetectionClass, string> = {
  person: "#EF4444",
  belonging: "#F59E0B",
  tableware: "#3B82F6",
};

function pointsToSvg(
  pts: Array<[number, number]>,
  svgW: number,
  svgH: number
): string {
  return pts
    .map(([x, y]) => `${(x * svgW).toFixed(1)},${(y * svgH).toFixed(1)}`)
    .join(" ");
}

function LiveWebcamVideo({
  cameraId,
  stream,
  zoneFile,
  config,
  backendOnline,
  onLiveInferenceUpdate,
}: {
  cameraId: string;
  stream: MediaStream;
  zoneFile: string;
  config: InferenceConfig;
  backendOnline: boolean;
  onLiveInferenceUpdate: (
    cameraId: string,
    result: LiveCameraInferenceOverride
  ) => void;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const configRef = useRef(config);
  configRef.current = config;
  const zoneRef = useRef(zoneFile);
  zoneRef.current = zoneFile;
  const callbackRef = useRef(onLiveInferenceUpdate);
  callbackRef.current = onLiveInferenceUpdate;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.srcObject = stream;
    void el.play().catch(() => {
      // ignore autoplay restriction
    });
    return () => {
      el.srcObject = null;
    };
  }, [stream]);

  // Sequential live frame inference loop -> FastAPI `/api/v1/infer/frame`
  useEffect(() => {
    if (!backendOnline) return undefined;

    let cancelled = false;
    let inFlight = false;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");

    const tick = async () => {
      if (cancelled || inFlight) return;
      const video = ref.current;
      if (!video || video.readyState < 2 || video.videoWidth === 0 || !ctx) {
        return;
      }

      inFlight = true;
      try {
        const maxW = 960;
        const scale = Math.min(1, maxW / video.videoWidth);
        const w = Math.max(160, Math.round(video.videoWidth * scale));
        const h = Math.max(90, Math.round(video.videoHeight * scale));
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
        ctx.drawImage(video, 0, 0, w, h);

        const blob = await new Promise<Blob | null>((resolve) =>
          canvas.toBlob(resolve, "image/jpeg", 0.78)
        );
        if (!blob || cancelled) return;

        const effectiveCfg: InferenceConfig = {
          ...configRef.current,
          zoneConfigFile: configRef.current.zoneConfigFile || zoneRef.current,
        };
        const res = await inferLiveWebcamFrame(blob, cameraId, effectiveCfg);
        if (!cancelled) {
          callbackRef.current(cameraId, res);
        }
      } catch {
        // tolerate transient frame error while webcam warms up
      } finally {
        inFlight = false;
      }
    };

    const intervalId = window.setInterval(() => {
      void tick();
    }, 350);
    void tick();

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [backendOnline, cameraId]);

  return (
    <video ref={ref} className="feed-webcam-video" autoPlay playsInline muted />
  );
}

function FeedTile({
  camera,
  config,
  activeModel,
  backendOnline,
  highlightedTableId,
  onSelectTable,
  onLiveInferenceUpdate,
  onDisconnect,
  compact = false,
  onFocus,
}: {
  camera: CameraFeedEvaluated;
  config: InferenceConfig;
  activeModel: ModelSpec;
  backendOnline: boolean;
  highlightedTableId: string | null;
  onSelectTable: (tableId: string | null) => void;
  onLiveInferenceUpdate: (
    cameraId: string,
    result: LiveCameraInferenceOverride
  ) => void;
  onDisconnect: (cameraId: string) => void;
  compact?: boolean;
  onFocus?: () => void;
}) {
  const freeInCam = camera.tables.reduce((acc, t) => acc + t.free, 0);
  const capInCam = camera.tables.reduce((acc, t) => acc + t.capacity, 0);
  const hasRealMedia =
    (camera.sourceKind === "webcam" && Boolean(camera.mediaStream)) ||
    (camera.sourceKind === "stream" && Boolean(camera.streamMjpegUrl));

  const svgW = 1000;
  const svgH = 562.5;

  return (
    <div
      className={`feed-tile ${compact ? "feed-tile--compact" : ""}`}
      onDoubleClick={onFocus}
    >
      {/* Top Camera Telemetry Strip + Per-Camera Disconnect */}
      <div className="feed-hud feed-hud--top">
        <div className="feed-hud__group">
          <span className="live-dot" aria-hidden="true" />
          <span className="feed-hud__cam">{camera.label}</span>
          <span className="feed-hud__zone tabular-mono">{camera.zoneFile}</span>
          {camera.backendPowered ? (
            <span className="pill-badge pill-badge--free">AI Live</span>
          ) : null}
        </div>
        <div className="feed-hud__group tabular-mono">
          <span>{activeModel.label}</span>
          <span>{camera.fps.toFixed(1)} FPS</span>
          <span>{camera.latencyMs.toFixed(1)} ms</span>
          <button
            type="button"
            className="cam-disconnect-btn"
            onClick={() => onDisconnect(camera.cameraId)}
            title={`Disconnect ${camera.cameraId}`}
          >
            <Unplug size={12} />
            <span>Disconnect</span>
          </button>
        </div>
      </div>

      {/* Live Video (webcam / backend MJPEG) or Demo Grid + SVG CV Overlay */}
      <div className={`feed-stage feed-stage--${camera.sceneStyle}`}>
        {camera.sourceKind === "webcam" && camera.mediaStream ? (
          <LiveWebcamVideo
            cameraId={camera.cameraId}
            stream={camera.mediaStream}
            zoneFile={camera.zoneFile}
            config={config}
            backendOnline={backendOnline}
            onLiveInferenceUpdate={onLiveInferenceUpdate}
          />
        ) : camera.sourceKind === "stream" && camera.streamMjpegUrl ? (
          <img
            src={camera.streamMjpegUrl}
            alt={`Live stream ${camera.label}`}
            className="feed-mjpeg-img"
          />
        ) : null}

        <svg
          className={`feed-svg ${hasRealMedia ? "feed-svg--overlay-only" : ""}`}
          viewBox={`0 0 ${svgW} ${svgH}`}
          preserveAspectRatio={hasRealMedia ? "none" : "xMidYMid slice"}
          role="img"
          aria-label={`Live detection overlay for ${camera.label}`}
        >
          {!hasRealMedia ? (
            <>
              <defs>
                <linearGradient
                  id={`floor-${camera.cameraId}`}
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="1"
                >
                  <stop
                    offset="0%"
                    stopColor={
                      camera.sceneStyle === "semi-outdoor"
                        ? "#1e2725"
                        : camera.sceneStyle === "lesehan"
                        ? "#25201b"
                        : "#1a2029"
                    }
                  />
                  <stop offset="100%" stopColor="#10141c" />
                </linearGradient>
                <pattern
                  id={`grid-${camera.cameraId}`}
                  width="48"
                  height="48"
                  patternUnits="userSpaceOnUse"
                >
                  <path
                    d="M 48 0 L 0 0 0 48"
                    fill="none"
                    stroke="rgba(148,163,184,0.08)"
                    strokeWidth="1"
                  />
                </pattern>
              </defs>

              <rect
                width={svgW}
                height={svgH}
                fill={`url(#floor-${camera.cameraId})`}
              />
              <rect width={svgW} height="170" fill="rgba(8, 11, 16, 0.55)" />
              <line
                x1="0"
                y1="170"
                x2={svgW}
                y2="170"
                stroke="rgba(148,163,184,0.16)"
                strokeWidth="1.5"
              />
              <rect
                y="170"
                width={svgW}
                height={svgH - 170}
                fill={`url(#grid-${camera.cameraId})`}
              />
              <line
                x1="500"
                y1="140"
                x2="40"
                y2={svgH}
                stroke="rgba(148,163,184,0.08)"
                strokeWidth="1"
              />
              <line
                x1="500"
                y1="140"
                x2="960"
                y2={svgH}
                stroke="rgba(148,163,184,0.08)"
                strokeWidth="1"
              />
              <line
                x1="500"
                y1="140"
                x2="500"
                y2={svgH}
                stroke="rgba(148,163,184,0.06)"
                strokeWidth="1"
              />
            </>
          ) : null}

          {/* Zone Polygons */}
          {config.showZonePolygons
            ? camera.tables.map((table) => {
                const isSelected = highlightedTableId === table.id;
                const tableStroke = table.needsCleaning
                  ? "#3B82F6"
                  : isSelected
                  ? "#F8FAFC"
                  : "rgba(148, 163, 184, 0.55)";
                const tableFill = table.needsCleaning
                  ? "rgba(59, 130, 246, 0.18)"
                  : "rgba(148, 163, 184, 0.12)";
                const cx =
                  (table.polygon.reduce((s, p) => s + p[0], 0) /
                    Math.max(1, table.polygon.length)) *
                  svgW;
                const cy =
                  (table.polygon.reduce((s, p) => s + p[1], 0) /
                    Math.max(1, table.polygon.length)) *
                  svgH;

                return (
                  <g
                    key={table.id}
                    className="zone-group"
                    onClick={() => onSelectTable(isSelected ? null : table.id)}
                  >
                    <polygon
                      points={pointsToSvg(table.polygon, svgW, svgH)}
                      fill={tableFill}
                      stroke={tableStroke}
                      strokeWidth={isSelected ? 2.5 : 1.5}
                    />
                    <text
                      x={cx}
                      y={cy}
                      textAnchor="middle"
                      fill="#E2E8F0"
                      fontSize="13"
                      fontFamily="IBM Plex Mono, monospace"
                      fontWeight="600"
                    >
                      {table.id} ({table.free}/{table.capacity})
                    </text>

                    {table.benches.map((bench) => {
                      const benchColor =
                        bench.free > 0
                          ? "#22C55E"
                          : bench.reserved > 0
                          ? "#F59E0B"
                          : "#EF4444";
                      const bx = bench.corners[0][0] * svgW + 8;
                      const by = bench.corners[0][1] * svgH - 6;

                      return (
                        <g key={bench.id}>
                          <polygon
                            points={pointsToSvg(bench.corners, svgW, svgH)}
                            fill={`${benchColor}22`}
                            stroke={benchColor}
                            strokeWidth="2"
                            strokeDasharray={
                              bench.kind === "lesehan" ? "6 4" : undefined
                            }
                          />
                          <text
                            x={bx}
                            y={by}
                            fill={benchColor}
                            fontSize="12"
                            fontFamily="IBM Plex Mono, monospace"
                            fontWeight="600"
                          >
                            {bench.id} · {bench.free} free
                          </text>

                          {config.showZoneCoords
                            ? bench.corners.map(([px, py], idx) => (
                                <g key={idx}>
                                  <circle
                                    cx={px * svgW}
                                    cy={py * svgH}
                                    r="3.5"
                                    fill="#F8FAFC"
                                  />
                                  <text
                                    x={px * svgW + 6}
                                    y={py * svgH - 4}
                                    fill="#CBD5E1"
                                    fontSize="9.5"
                                    fontFamily="IBM Plex Mono, monospace"
                                  >
                                    {Math.round(px * camera.resolution[0])},
                                    {Math.round(py * camera.resolution[1])}
                                  </text>
                                </g>
                              ))
                            : null}
                        </g>
                      );
                    })}
                  </g>
                );
              })
            : null}

          {/* Detection Bounding Boxes */}
          {config.showBoxes
            ? camera.detections.map((det) => {
                const x = det.x1 * svgW;
                const y = det.y1 * svgH;
                const w = (det.x2 - det.x1) * svgW;
                const h = (det.y2 - det.y1) * svgH;
                const col = CLASS_COLORS[det.cls];
                const label = `${det.cls} ${Math.round(det.confidence * 100)}%`;

                return (
                  <g key={det.id}>
                    <rect
                      x={x}
                      y={y}
                      width={w}
                      height={h}
                      fill={`${col}18`}
                      stroke={col}
                      strokeWidth="2"
                      rx="4"
                    />
                    <rect
                      x={x}
                      y={Math.max(2, y - 19)}
                      width={Math.max(82, label.length * 7.2)}
                      height="18"
                      fill={col}
                      rx="4"
                    />
                    <text
                      x={x + 5}
                      y={Math.max(14, y - 6)}
                      fill="#0B0E14"
                      fontSize="11"
                      fontFamily="IBM Plex Mono, monospace"
                      fontWeight="600"
                    >
                      {label}
                    </text>
                  </g>
                );
              })
            : null}
        </svg>
      </div>

      {/* Bottom Camera Status Strip */}
      <div className="feed-hud feed-hud--bottom">
        <span className="tabular-mono">
          {camera.sourceKind.toUpperCase()} · {camera.detections.length} objects ·{" "}
          {config.method.toUpperCase()} ({config.seatWidthCm}cm)
        </span>
        <span className="tabular-mono feed-hud__free">
          {capInCam > 0
            ? `${freeInCam}/${capInCam} seats free`
            : `${camera.classCounts?.person ?? 0}P · ${camera.classCounts?.belonging ?? 0}B · ${camera.classCounts?.tableware ?? 0}T`}
        </span>
      </div>
    </div>
  );
}

function InteractiveFloorplan({
  room,
  highlightedTableId,
  onSelectTable,
}: {
  room: EvaluatedRoom;
  highlightedTableId: string | null;
  onSelectTable: (tableId: string | null) => void;
}) {
  return (
    <div className="floorplan-card">
      <div className="floorplan-card__head">
        <span>Interactive Seat Map · {room.name}</span>
        <span className="tabular-mono">{room.seatingTypeLabel}</span>
      </div>
      {room.tables.length === 0 ? (
        <div className="empty-inline">
          No zone JSON active — select a calibrated Zone Config in the left sidebar to map benches.
        </div>
      ) : (
        <div className="floorplan-grid">
          {room.tables.map((table) => {
            const isSelected = highlightedTableId === table.id;
            return (
              <button
                key={table.id}
                type="button"
                className={`map-table-btn ${
                  isSelected ? "map-table-btn--selected" : ""
                } ${table.needsCleaning ? "map-table-btn--cleaning" : ""}`}
                onClick={() => onSelectTable(isSelected ? null : table.id)}
              >
                <div className="map-table-btn__top">
                  <strong className="tabular-mono">{table.id}</strong>
                  <span className="tabular-mono">
                    {table.free}/{table.capacity} free
                  </span>
                </div>
                <div className="map-table-btn__benches">
                  {table.benches.map((b) => (
                    <div key={b.id} className="map-bench-strip">
                      <span className="tabular-mono">{b.id}</span>
                      <div className="slot-bar">
                        {b.slots.map((s) => (
                          <span
                            key={s.index}
                            className={`slot-pip slot-pip--${s.status}`}
                          />
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
                {table.needsCleaning ? (
                  <span className="map-cleaning-tag">Needs Cleaning</span>
                ) : null}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function CameraFeedView({
  room,
  config,
  activeModel,
  backendOnline,
  layout,
  onLayoutChange,
  selectedCameraId,
  onSelectCamera,
  highlightedTableId,
  onSelectTable,
  onLiveInferenceUpdate,
  onAddCamera,
  onDisconnectCamera,
  onDisconnectAll,
}: CameraFeedViewProps) {
  const activeCamera =
    room.cameras.find((c) => c.cameraId === selectedCameraId) ??
    room.cameras[0];

  const multiCams = room.cameras.slice(0, 4);

  if (!activeCamera) return null;

  return (
    <section className="floating-card live-viewport-card">
      {/* Viewport Toolbar */}
      <div className="workspace-toolbar">
        <div className="toolbar-group">
          <div className="segmented-3" role="group" aria-label="Grid layout">
            <button
              type="button"
              className={`segmented-3__btn ${
                layout === "1x1" ? "segmented-3__btn--active" : ""
              }`}
              onClick={() => onLayoutChange("1x1")}
            >
              <Maximize2 size={13} />
              <span>1x1 Focus</span>
            </button>
            <button
              type="button"
              className={`segmented-3__btn ${
                layout === "2x2" ? "segmented-3__btn--active" : ""
              }`}
              onClick={() => onLayoutChange("2x2")}
            >
              <Grid2x2 size={13} />
              <span>2x2 Multi-Cam</span>
            </button>
            <button
              type="button"
              className={`segmented-3__btn ${
                layout === "split" ? "segmented-3__btn--active" : ""
              }`}
              onClick={() => onLayoutChange("split")}
            >
              <Columns2 size={13} />
              <span>Split View</span>
            </button>
          </div>

          {layout !== "2x2" && room.cameras.length > 1 ? (
            <div className="cam-selector-pills">
              {room.cameras.map((cam) => (
                <button
                  key={cam.cameraId}
                  type="button"
                  className={`cam-pill ${
                    activeCamera.cameraId === cam.cameraId
                      ? "cam-pill--active"
                      : ""
                  }`}
                  onClick={() => onSelectCamera(cam.cameraId)}
                >
                  {cam.cameraId}
                </button>
              ))}
            </div>
          ) : null}
        </div>

        <div className="toolbar-group">
          <button type="button" className="ghost-btn" onClick={onAddCamera}>
            <Plus size={14} />
            <span>Add Camera</span>
          </button>
          <button
            type="button"
            className="danger-btn danger-btn--compact"
            onClick={onDisconnectAll}
          >
            <PowerOff size={13} />
            <span>Disconnect All</span>
          </button>
        </div>
      </div>

      {/* Active Feeds (3D CCTV Widget is 100% unmounted in Live Monitoring!) */}
      {layout === "2x2" ? (
        <div
          className={`multi-cam-grid ${
            multiCams.length === 1 ? "multi-cam-grid--single" : ""
          }`}
        >
          {multiCams.map((cam) => (
            <FeedTile
              key={cam.cameraId}
              camera={cam}
              config={config}
              activeModel={activeModel}
              backendOnline={backendOnline}
              highlightedTableId={highlightedTableId}
              onSelectTable={onSelectTable}
              onLiveInferenceUpdate={onLiveInferenceUpdate}
              onDisconnect={onDisconnectCamera}
              compact
              onFocus={() => {
                onSelectCamera(cam.cameraId);
                onLayoutChange("1x1");
              }}
            />
          ))}
        </div>
      ) : layout === "split" ? (
        <div className="split-view-grid">
          <FeedTile
            camera={activeCamera}
            config={config}
            activeModel={activeModel}
            backendOnline={backendOnline}
            highlightedTableId={highlightedTableId}
            onSelectTable={onSelectTable}
            onLiveInferenceUpdate={onLiveInferenceUpdate}
            onDisconnect={onDisconnectCamera}
          />
          <InteractiveFloorplan
            room={room}
            highlightedTableId={highlightedTableId}
            onSelectTable={onSelectTable}
          />
        </div>
      ) : (
        <FeedTile
          camera={activeCamera}
          config={config}
          activeModel={activeModel}
          backendOnline={backendOnline}
          highlightedTableId={highlightedTableId}
          onSelectTable={onSelectTable}
          onLiveInferenceUpdate={onLiveInferenceUpdate}
          onDisconnect={onDisconnectCamera}
        />
      )}
    </section>
  );
}
