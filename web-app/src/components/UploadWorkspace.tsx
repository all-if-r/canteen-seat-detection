import {
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  AlertCircle,
  Download,
  Eye,
  EyeOff,
  FileVideo,
  Image as ImageIcon,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  Trash2,
  UploadCloud,
} from "lucide-react";
import {
  ALLOWED_IMAGE_EXTS,
  ALLOWED_VIDEO_EXTS,
  MAX_UPLOAD_MB,
  countDetectionClasses,
  runMediaInference,
} from "../services/inferenceApi";
import type {
  ClassCounts,
  DetectionBox,
  DetectionClass,
  EvaluatedTable,
  InferenceConfig,
  ModelSpec,
  VideoTimelineFrame,
} from "../types/canteen";

const CctvRigWidget = lazy(() => import("./CctvRigWidget"));

interface UploadWorkspaceProps {
  config: InferenceConfig;
  activeModel: ModelSpec;
  backendOnline: boolean;
  onEvaluationChange?: (
    tables: EvaluatedTable[] | null,
    fileName?: string,
    classCounts?: ClassCounts
  ) => void;
}

const CLASS_COLORS: Record<DetectionClass, string> = {
  person: "#EF4444",
  belonging: "#F59E0B",
  tableware: "#3B82F6",
};

function formatDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function findFrameIndexForTime(
  frames: VideoTimelineFrame[],
  timeSec: number
): number {
  if (frames.length <= 1) return 0;
  let lo = 0;
  let hi = frames.length - 1;
  let best = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].timeSec <= timeSec + 0.05) {
      best = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return best;
}

export function UploadWorkspace({
  config,
  activeModel,
  backendOnline,
  onEvaluationChange,
}: UploadWorkspaceProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  const [dragActive, setDragActive] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [inferError, setInferError] = useState<string | null>(null);
  const [mediaFile, setMediaFile] = useState<File | null>(null);
  const [mediaUrl, setMediaUrl] = useState<string | null>(null);
  const [mediaKind, setMediaKind] = useState<"image" | "video" | null>(null);
  const [mediaDims, setMediaDims] = useState<[number, number]>([1280, 720]);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [showOverlay, setShowOverlay] = useState(true);
  const [analyzing, setAnalyzing] = useState(false);

  // Single-frame (image) or synced current-frame (video) state
  const [timelineFrames, setTimelineFrames] = useState<VideoTimelineFrame[]>([]);
  const [activeFrameIdx, setActiveFrameIdx] = useState(0);
  const [detections, setDetections] = useState<DetectionBox[]>([]);
  const [tables, setTables] = useState<EvaluatedTable[]>([]);
  const [classCounts, setClassCounts] = useState<ClassCounts>({
    person: 0,
    belonging: 0,
    tableware: 0,
  });
  const [zoneWarnings, setZoneWarnings] = useState<string[]>([]);
  const [inferMeta, setInferMeta] = useState<{
    latencyMs: number;
    fps: number;
    source: "demo" | "fastapi";
    device: string;
    totalFramesSampled?: number;
    sampleFps?: number;
  } | null>(null);
  const [rerunNonce, setRerunNonce] = useState(0);

  // Only re-trigger backend inference when model/detection/seat params actually change
  // (toggling showBoxes / showZonePolygons / showZoneCoords shouldn't re-run Python!)
  const inferConfigKey = useMemo(
    () =>
      JSON.stringify({
        modelId: config.modelId,
        confThreshold: config.confThreshold,
        iouThreshold: config.iouThreshold,
        method: config.method,
        seatWidthCm: config.seatWidthCm,
        minItemWidthCm: config.minItemWidthCm,
        smoothingEnabled: config.smoothingEnabled,
        smoothingSeconds: config.smoothingSeconds,
        zoneConfigFile: config.zoneConfigFile,
      }),
    [
      config.modelId,
      config.confThreshold,
      config.iouThreshold,
      config.method,
      config.seatWidthCm,
      config.minItemWidthCm,
      config.smoothingEnabled,
      config.smoothingSeconds,
      config.zoneConfigFile,
    ]
  );

  const latestConfigRef = useRef(config);
  latestConfigRef.current = config;

  useEffect(() => {
    return () => {
      if (mediaUrl) URL.revokeObjectURL(mediaUrl);
    };
  }, [mediaUrl]);

  // Run real FastAPI inference (or demo fallback if backend is offline) when file or params change
  useEffect(() => {
    if (!mediaFile || !mediaKind) {
      onEvaluationChange?.(null);
      return;
    }

    const controller = new AbortController();
    let cancelled = false;

    setAnalyzing(true);
    setInferError(null);

    runMediaInference(mediaFile, latestConfigRef.current, mediaKind, controller.signal)
      .then((res) => {
        if (cancelled) return;
        setMediaDims(res.imageSize);
        setZoneWarnings(res.zoneWarnings ?? []);
        setInferMeta({
          latencyMs: res.latencyMs,
          fps: res.fps,
          source: res.source,
          device: res.device,
          totalFramesSampled: res.totalFramesSampled,
          sampleFps: res.sampleFps,
        });

        if (res.kind === "video" && res.frames && res.frames.length > 0) {
          setTimelineFrames(res.frames);
          const nowTime = videoRef.current?.currentTime ?? 0;
          const idx = findFrameIndexForTime(res.frames, nowTime);
          setActiveFrameIdx(idx);
          const frame = res.frames[idx];
          setDetections(frame.detections);
          setTables(frame.tables);
          setClassCounts(frame.classCounts);
          onEvaluationChange?.(frame.tables, mediaFile.name, frame.classCounts);
        } else {
          setTimelineFrames([]);
          setActiveFrameIdx(0);
          setDetections(res.detections);
          setTables(res.tables);
          setClassCounts(res.classCounts);
          onEvaluationChange?.(res.tables, mediaFile.name, res.classCounts);
        }
      })
      .catch((err) => {
        if (cancelled || (err instanceof DOMException && err.name === "AbortError")) {
          return;
        }
        setInferError(
          err instanceof Error
            ? err.message
            : "Inference gagal dijalankan pada backend FastAPI."
        );
      })
      .finally(() => {
        if (!cancelled) setAnalyzing(false);
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [mediaFile, mediaKind, inferConfigKey, backendOnline, rerunNonce, onEvaluationChange]);

  // Sync video timeline detections smoothly during playback & scrubbing
  const syncVideoFrameAt = useCallback(
    (timeSec: number) => {
      if (timelineFrames.length === 0) return;
      const idx = findFrameIndexForTime(timelineFrames, timeSec);
      if (idx === activeFrameIdx) return;
      setActiveFrameIdx(idx);
      const frame = timelineFrames[idx];
      setDetections(frame.detections);
      setTables(frame.tables);
      setClassCounts(frame.classCounts);
      onEvaluationChange?.(
        frame.tables,
        mediaFile?.name,
        frame.classCounts
      );
    },
    [timelineFrames, activeFrameIdx, mediaFile?.name, onEvaluationChange]
  );

  // Smooth rAF sync while video is playing so bounding boxes move responsively
  useEffect(() => {
    if (mediaKind !== "video" || !isPlaying || timelineFrames.length === 0) {
      return undefined;
    }
    let rafId = 0;
    const step = () => {
      const v = videoRef.current;
      if (v) {
        setCurrentTime(v.currentTime);
        syncVideoFrameAt(v.currentTime);
      }
      rafId = window.requestAnimationFrame(step);
    };
    rafId = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(rafId);
  }, [mediaKind, isPlaying, timelineFrames.length, syncVideoFrameAt]);

  const handleFile = useCallback(
    (file: File) => {
      setErrorMsg(null);
      setInferError(null);
      const lower = file.name.toLowerCase();
      const isImg = ALLOWED_IMAGE_EXTS.some((ext) => lower.endsWith(ext));
      const isVid = ALLOWED_VIDEO_EXTS.some((ext) => lower.endsWith(ext));

      if (!isImg && !isVid) {
        setErrorMsg(
          "Format tidak didukung. Gunakan foto (.jpg, .png) atau video (.mp4, .avi, .mov)."
        );
        return;
      }
      if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
        setErrorMsg(
          `Ukuran file melebihi batas maksimum ${MAX_UPLOAD_MB} MB (configs/app.yaml).`
        );
        return;
      }

      if (mediaUrl) URL.revokeObjectURL(mediaUrl);
      const nextUrl = URL.createObjectURL(file);
      setMediaFile(file);
      setMediaUrl(nextUrl);
      setMediaKind(isImg ? "image" : "video");
      setIsPlaying(false);
      setCurrentTime(0);
      setDuration(0);
      setTimelineFrames([]);
      setActiveFrameIdx(0);
      setDetections([]);
      setTables([]);
      setClassCounts({ person: 0, belonging: 0, tableware: 0 });
      setZoneWarnings([]);
    },
    [mediaUrl]
  );

  const handleClear = useCallback(() => {
    if (mediaUrl) URL.revokeObjectURL(mediaUrl);
    setMediaFile(null);
    setMediaUrl(null);
    setMediaKind(null);
    setTimelineFrames([]);
    setActiveFrameIdx(0);
    setDetections([]);
    setTables([]);
    setClassCounts({ person: 0, belonging: 0, tableware: 0 });
    setInferMeta(null);
    setErrorMsg(null);
    setInferError(null);
    setZoneWarnings([]);
    onEvaluationChange?.(null);
  }, [mediaUrl, onEvaluationChange]);

  const togglePlay = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      void v.play();
      setIsPlaying(true);
    } else {
      v.pause();
      setIsPlaying(false);
    }
  }, []);

  const handleDownloadAnnotated = useCallback(() => {
    if (!mediaFile) return;
    const canvas = document.createElement("canvas");
    let w = mediaDims[0] || 1280;
    let h = mediaDims[1] || 720;

    if (mediaKind === "image" && imgRef.current) {
      w = imgRef.current.naturalWidth || w;
      h = imgRef.current.naturalHeight || h;
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(imgRef.current, 0, 0, w, h);
      drawOverlayToCanvas(ctx, w, h, detections, tables, showOverlay, config);
    } else if (mediaKind === "video" && videoRef.current) {
      w = videoRef.current.videoWidth || w;
      h = videoRef.current.videoHeight || h;
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(videoRef.current, 0, 0, w, h);
      drawOverlayToCanvas(ctx, w, h, detections, tables, showOverlay, config);
    } else {
      return;
    }

    const link = document.createElement("a");
    link.download = `annotated_${mediaFile.name.replace(/\.[^.]+$/, "")}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }, [mediaFile, mediaKind, mediaDims, detections, tables, showOverlay, config]);

  if (!mediaFile || !mediaUrl) {
    return (
      <div className="workspace-pane">
        <div className="upload-empty-grid">
          <div
            className={`floating-card dropzone-card ${
              dragActive ? "dropzone-card--active" : ""
            }`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const f = e.dataTransfer.files?.[0];
              if (f) handleFile(f);
            }}
          >
            <input
              ref={inputRef}
              type="file"
              data-testid="upload-file-input"
              accept=".jpg,.jpeg,.png,.mp4,.avi,.mov"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFile(f);
                e.target.value = "";
              }}
            />
            <div className="dropzone-icon">
              <UploadCloud size={26} />
            </div>
            <h2>Upload Canteen Video or Photo</h2>
            <p>
              {backendOnline
                ? `Terhubung ke FastAPI (${activeModel.label}). Unggah foto atau video kantin untuk menjalankan deteksi nyata pada model hasil training Anda.`
                : "FastAPI backend sedang offline (Demo Mode). Jalankan server Python agar unggahan foto/video diproses langsung oleh model hasil training Anda."}
            </p>
            <div className="dropzone-specs tabular-mono">
              <span className="pill-badge pill-badge--neutral">
                .JPG · .PNG · .MP4 · .AVI · .MOV
              </span>
              <span className="pill-badge pill-badge--neutral">
                Max {MAX_UPLOAD_MB} MB
              </span>
            </div>
            <button
              type="button"
              className="primary-btn"
              onClick={() => inputRef.current?.click()}
            >
              Select File from Device
            </button>
            {errorMsg ? (
              <div className="inline-error" role="alert">
                <AlertCircle size={14} />
                <span>{errorMsg}</span>
              </div>
            ) : null}
          </div>

          <div className="floating-card rig-preview-card">
            <div className="panel-header">
              <div className="panel-header__title">
                <span>Camera Rig Preview (Standby)</span>
              </div>
              <span className="pill-badge pill-badge--neutral tabular-mono">
                Auto-Pause
              </span>
            </div>
            <div className="rig-preview-card__body">
              <p className="panel-note-inline">
                Widget 3D CCTV otomatis di-unmount begitu foto/video diunggah
                agar GPU fokus penuh pada pemutaran media dan overlay deteksi.
              </p>
              <Suspense
                fallback={
                  <div className="widget-skeleton">Loading 3D CCTV…</div>
                }
              >
                <CctvRigWidget compact />
              </Suspense>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const totalFree = tables.reduce((s, t) => s + t.free, 0);
  const totalCap = tables.reduce((s, t) => s + t.capacity, 0);
  const liveCounts = classCounts ?? countDetectionClasses(detections);
  const [svgW, svgH] = mediaDims;
  const strokeScale = Math.max(1.5, Math.min(svgW, svgH) / 380);
  const fontSize = Math.max(11, Math.min(svgW, svgH) / 48);

  return (
    <section className="floating-card live-viewport-card">
      <div className="workspace-toolbar">
        <div className="toolbar-group">
          <span className="file-pill">
            {mediaKind === "video" ? (
              <FileVideo size={14} />
            ) : (
              <ImageIcon size={14} />
            )}
            <span className="file-pill__name">{mediaFile.name}</span>
            <span className="tabular-mono">
              ({(mediaFile.size / (1024 * 1024)).toFixed(1)} MB)
            </span>
          </span>

          {inferMeta ? (
            <span className="tabular-mono toolbar-stat" data-testid="upload-infer-stats">
              {inferMeta.source === "fastapi"
                ? `${activeModel.label} (${inferMeta.device.toUpperCase()})`
                : `${activeModel.label} (Demo)`}{" "}
              · {inferMeta.latencyMs} ms
              {totalCap > 0 ? ` · ${totalFree}/${totalCap} free` : ""}
              {mediaKind === "video" && inferMeta.totalFramesSampled
                ? ` · ${inferMeta.totalFramesSampled} frames synced`
                : ""}
            </span>
          ) : null}
        </div>

        <div className="toolbar-group">
          <button
            type="button"
            className="ghost-btn"
            onClick={() => setRerunNonce((n) => n + 1)}
            disabled={analyzing}
            title="Re-run inference"
          >
            <RefreshCw size={13} className={analyzing ? "spin-icon" : ""} />
            <span>Re-run</span>
          </button>
          <button
            type="button"
            className="ghost-btn"
            onClick={() => setShowOverlay((s) => !s)}
          >
            {showOverlay ? <Eye size={14} /> : <EyeOff size={14} />}
            <span>{showOverlay ? "Overlay On" : "Overlay Off"}</span>
          </button>
          <button
            type="button"
            className="primary-btn"
            onClick={handleDownloadAnnotated}
            disabled={analyzing}
          >
            <Download size={14} />
            <span>Download PNG</span>
          </button>
          <button
            type="button"
            className="icon-chip-btn"
            onClick={handleClear}
            aria-label="Remove uploaded media"
          >
            <Trash2 size={14} />
          </button>
        </div>
      </div>

      {/* Live Class Counts Strip */}
      <div className="class-count-strip tabular-mono">
        <span className="class-chip class-chip--person">
          person: {liveCounts.person}
        </span>
        <span className="class-chip class-chip--belonging">
          belonging: {liveCounts.belonging}
        </span>
        <span className="class-chip class-chip--tableware">
          tableware: {liveCounts.tableware}
        </span>
        <span className="class-chip class-chip--meta">
          {svgW}×{svgH}px
          {mediaKind === "video" && timelineFrames.length > 0
            ? ` · Frame ${activeFrameIdx + 1}/${timelineFrames.length}`
            : ""}
        </span>
      </div>

      {inferError ? (
        <div className="inline-error" role="alert">
          <AlertCircle size={14} />
          <span>{inferError}</span>
        </div>
      ) : null}

      {zoneWarnings.length > 0 ? (
        <div className="inline-warn" role="status">
          <AlertCircle size={14} />
          <span>{zoneWarnings[0]}</span>
        </div>
      ) : null}

      {/* Pixel-Accurate Aspect-Fitted Media & SVG Overlay Stage */}
      <div className="media-viewer-shell">
        <div className="media-stage-fit">
          {mediaKind === "image" ? (
            <img
              ref={imgRef}
              src={mediaUrl}
              alt="Uploaded canteen snapshot"
              className="media-element"
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                  setMediaDims([img.naturalWidth, img.naturalHeight]);
                }
              }}
            />
          ) : (
            <video
              ref={videoRef}
              src={mediaUrl}
              className="media-element"
              playsInline
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                setDuration(v.duration);
                if (v.videoWidth > 0 && v.videoHeight > 0) {
                  setMediaDims([v.videoWidth, v.videoHeight]);
                }
              }}
              onTimeUpdate={(e) => {
                const t = e.currentTarget.currentTime;
                setCurrentTime(t);
                syncVideoFrameAt(t);
              }}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              onEnded={() => setIsPlaying(false)}
            />
          )}

          {showOverlay ? (
            <svg
              className="media-overlay-svg"
              viewBox={`0 0 ${svgW} ${svgH}`}
              preserveAspectRatio="none"
            >
              {config.showZonePolygons
                ? tables.map((t) => (
                    <g key={t.id}>
                      <polygon
                        points={t.polygon
                          .map(([x, y]) => `${x * svgW},${y * svgH}`)
                          .join(" ")}
                        fill={
                          t.needsCleaning
                            ? "rgba(59,130,246,0.20)"
                            : "rgba(148,163,184,0.10)"
                        }
                        stroke={
                          t.needsCleaning
                            ? "#3B82F6"
                            : "rgba(226,232,240,0.55)"
                        }
                        strokeWidth={strokeScale}
                      />
                      {t.benches.map((b) => {
                        const col =
                          b.free > 0
                            ? "#22C55E"
                            : b.reserved > 0
                            ? "#F59E0B"
                            : "#EF4444";
                        return (
                          <g key={b.id}>
                            <polygon
                              points={b.corners
                                .map(([x, y]) => `${x * svgW},${y * svgH}`)
                                .join(" ")}
                              fill={`${col}28`}
                              stroke={col}
                              strokeWidth={strokeScale * 1.2}
                            />
                            <text
                              x={b.corners[0][0] * svgW + 6}
                              y={Math.max(fontSize + 4, b.corners[0][1] * svgH - 6)}
                              fill={col}
                              fontSize={fontSize}
                              fontFamily="IBM Plex Mono, monospace"
                              fontWeight="700"
                            >
                              {b.id} ({b.free}F)
                            </text>
                          </g>
                        );
                      })}
                    </g>
                  ))
                : null}

              {config.showBoxes
                ? detections.map((d) => {
                    const col = CLASS_COLORS[d.cls];
                    const x = d.x1 * svgW;
                    const y = d.y1 * svgH;
                    const w = Math.max(1, (d.x2 - d.x1) * svgW);
                    const h = Math.max(1, (d.y2 - d.y1) * svgH);
                    const tagText = `${d.cls} ${Math.round(d.confidence * 100)}%`;
                    const tagH = fontSize * 1.35;
                    const tagW = tagText.length * fontSize * 0.62 + fontSize * 0.6;
                    const tagY = Math.max(2, y - tagH);

                    return (
                      <g key={d.id}>
                        <rect
                          x={x}
                          y={y}
                          width={w}
                          height={h}
                          fill={`${col}1c`}
                          stroke={col}
                          strokeWidth={strokeScale * 1.15}
                          rx={strokeScale * 1.5}
                        />
                        <rect
                          x={x}
                          y={tagY}
                          width={tagW}
                          height={tagH}
                          fill={col}
                          rx={strokeScale * 1.2}
                        />
                        <text
                          x={x + fontSize * 0.3}
                          y={tagY + fontSize * 1.0}
                          fill="#0B0E14"
                          fontSize={fontSize * 0.85}
                          fontFamily="IBM Plex Mono, monospace"
                          fontWeight="700"
                        >
                          {tagText}
                        </text>
                      </g>
                    );
                  })
                : null}
            </svg>
          ) : null}
        </div>

        {analyzing ? (
          <div className="analyzing-pill" role="status">
            <Loader2 size={15} className="spin-icon" />
            <span>
              {mediaKind === "video"
                ? `Analyzing video frames with ${activeModel.label}…`
                : `Running ${activeModel.label} inference…`}
            </span>
          </div>
        ) : null}
      </div>

      {mediaKind === "video" ? (
        <div className="video-transport">
          <button
            type="button"
            className="icon-chip-btn"
            onClick={togglePlay}
            aria-label={isPlaying ? "Pause video" : "Play video"}
          >
            {isPlaying ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <span className="tabular-mono">{formatDuration(currentTime)}</span>
          <input
            type="range"
            min={0}
            max={duration || 1}
            step={0.05}
            value={currentTime}
            onChange={(e) => {
              const t = Number(e.target.value);
              setCurrentTime(t);
              if (videoRef.current) videoRef.current.currentTime = t;
              syncVideoFrameAt(t);
            }}
            className="range-input video-scrubber"
            aria-label="Video timeline"
          />
          <span className="tabular-mono">{formatDuration(duration)}</span>
        </div>
      ) : null}
    </section>
  );
}

function drawOverlayToCanvas(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  detections: DetectionBox[],
  tables: EvaluatedTable[],
  showOverlay: boolean,
  config: InferenceConfig
) {
  if (!showOverlay) return;

  if (config.showZonePolygons) {
    for (const table of tables) {
      for (const bench of table.benches) {
        ctx.beginPath();
        bench.corners.forEach(([nx, ny], idx) => {
          if (idx === 0) ctx.moveTo(nx * w, ny * h);
          else ctx.lineTo(nx * w, ny * h);
        });
        ctx.closePath();
        ctx.fillStyle =
          bench.free > 0 ? "rgba(34,197,94,0.18)" : "rgba(239,68,68,0.18)";
        ctx.strokeStyle = bench.free > 0 ? "#22C55E" : "#EF4444";
        ctx.lineWidth = Math.max(2, w / 480);
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  if (config.showBoxes) {
    const fontPx = Math.max(13, Math.round(Math.min(w, h) / 48));
    ctx.font = `700 ${fontPx}px monospace`;
    for (const d of detections) {
      const col = CLASS_COLORS[d.cls];
      const x = d.x1 * w;
      const y = d.y1 * h;
      const bw = (d.x2 - d.x1) * w;
      const bh = (d.y2 - d.y1) * h;
      ctx.strokeStyle = col;
      ctx.lineWidth = Math.max(2, w / 480);
      ctx.strokeRect(x, y, bw, bh);

      const label = `${d.cls} ${Math.round(d.confidence * 100)}%`;
      const textW = ctx.measureText(label).width + 10;
      const tagY = Math.max(0, y - fontPx - 6);
      ctx.fillStyle = col;
      ctx.fillRect(x, tagY, textW, fontPx + 6);
      ctx.fillStyle = "#0B0E14";
      ctx.fillText(label, x + 5, tagY + fontPx + 1);
    }
  }
}
