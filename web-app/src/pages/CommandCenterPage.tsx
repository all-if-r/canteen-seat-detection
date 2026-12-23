import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  Activity,
  Camera,
  CameraOff,
  MonitorUp,
  Moon,
  SlidersHorizontal,
  Sun,
  Upload,
} from "lucide-react";
import {
  DEFAULT_INFERENCE_CONFIG,
  MODEL_SPECS,
  ZONE_CONFIG_FILES,
  buildEvaluatedRoomFromTables,
  createDemoConnectedCameras,
  disconnectBackendStream,
  evaluateConnectedRooms,
  fetchBackendStreamState,
  patchBackendStreamConfig,
  probeBackendHealth,
} from "../services/inferenceApi";
import { broadcastRoomSnapshot } from "../services/displaySync";
import { ConfigSidebar } from "../components/ConfigSidebar";
import { SeatStatusPanel } from "../components/SeatStatusPanel";
import { CameraFeedView } from "../components/CameraFeedView";
import { UploadWorkspace } from "../components/UploadWorkspace";
import { ConnectWorkspace } from "../components/ConnectWorkspace";
import type {
  AppMode,
  BackendHealthInfo,
  ClassCounts,
  ConnectedCamera,
  EvaluatedTable,
  InferenceConfig,
  LiveCameraInferenceOverride,
  LiveGridLayout,
} from "../types/canteen";

function parseInitialMode(raw: string | null): AppMode {
  if (raw === "upload") return "upload";
  return "connect";
}

export function CommandCenterPage() {
  const [searchParams, setSearchParams] = useSearchParams();

  // Live FastAPI backend discovery state
  const [backendHealth, setBackendHealth] = useState<BackendHealthInfo>({
    online: false,
    baseUrl: "",
    device: "demo",
    models: [],
    zones: ZONE_CONFIG_FILES,
  });

  const refreshBackendHealth = useCallback(async () => {
    const info = await probeBackendHealth();
    setBackendHealth(info);
  }, []);

  useEffect(() => {
    void refreshBackendHealth();
  }, [refreshBackendHealth]);

  // Dynamic camera connection state — starts empty (0 simulated cameras on initial load!)
  const [connectedCameras, setConnectedCameras] = useState<ConnectedCamera[]>(
    []
  );
  const camerasRef = useRef<ConnectedCamera[]>([]);
  camerasRef.current = connectedCameras;

  // Real-time inference overrides from live Webcam / Backend CCTV streams
  const [liveOverrides, setLiveOverrides] = useState<
    Record<string, LiveCameraInferenceOverride>
  >({});

  const [mode, setMode] = useState<AppMode>(() =>
    parseInitialMode(searchParams.get("mode"))
  );

  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      const saved = window.localStorage.getItem("ayd_theme");
      return saved === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });

  const [config, setConfig] = useState<InferenceConfig>(DEFAULT_INFERENCE_CONFIG);
  const [tick, setTick] = useState(0);
  const [activeRoomId, setActiveRoomId] = useState("kantin-utama");
  const [layout, setLayout] = useState<LiveGridLayout>("1x1");
  const [selectedCameraId, setSelectedCameraId] = useState("");
  const [highlightedTableId, setHighlightedTableId] = useState<string | null>(
    null
  );

  // Uploaded media evaluation state (independent from live connected cameras)
  const [uploadTables, setUploadTables] = useState<EvaluatedTable[] | null>(
    null
  );
  const [uploadFileName, setUploadFileName] = useState<string | undefined>(
    undefined
  );
  const [uploadClassCounts, setUploadClassCounts] = useState<
    ClassCounts | undefined
  >(undefined);

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileConfigOpen, setMobileConfigOpen] = useState(false);

  const backendMode: "demo" | "fastapi" = backendHealth.online
    ? "fastapi"
    : "demo";
  const activeModel = MODEL_SPECS[config.modelId];
  const hasConnectedCameras = connectedCameras.length > 0;

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("ayd_theme", theme);
    } catch {
      // ignore
    }
  }, [theme]);

  // Clean up any open webcam streams or backend RTSP streams on unmount
  useEffect(() => {
    return () => {
      for (const cam of camerasRef.current) {
        cam.mediaStream?.getTracks().forEach((t) => t.stop());
        if (cam.sourceKind === "stream" && cam.streamMjpegUrl) {
          void disconnectBackendStream(cam.id);
        }
      }
    };
  }, []);

  // Tick demo animations only for demo streams when viewing Live Monitoring
  useEffect(() => {
    if (!hasConnectedCameras || mode !== "live") return undefined;
    const hasDemoCam = connectedCameras.some((c) => c.sourceKind === "demo");
    if (!hasDemoCam) return undefined;
    const id = window.setInterval(() => {
      setTick((t) => t + 1);
    }, 1800);
    return () => window.clearInterval(id);
  }, [hasConnectedCameras, connectedCameras, mode]);

  // Poll live backend RTSP/HTTP CCTV stream state
  useEffect(() => {
    if (!backendHealth.online || mode !== "live") return undefined;
    const streamCams = connectedCameras.filter(
      (c) => c.sourceKind === "stream" && Boolean(c.streamMjpegUrl)
    );
    if (streamCams.length === 0) return undefined;

    let cancelled = false;
    const poll = async () => {
      for (const cam of streamCams) {
        try {
          const state = await fetchBackendStreamState(cam.id);
          if (state && !cancelled) {
            setLiveOverrides((prev) => ({ ...prev, [cam.id]: state }));
          }
        } catch {
          // ignore transient poll errors
        }
      }
    };

    const id = window.setInterval(() => {
      void poll();
    }, 450);
    void poll();
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [backendHealth.online, connectedCameras, mode]);

  // Push config slider updates to active backend network CCTV streams
  useEffect(() => {
    if (!backendHealth.online) return;
    const streamCams = connectedCameras.filter(
      (c) => c.sourceKind === "stream" && Boolean(c.streamMjpegUrl)
    );
    for (const cam of streamCams) {
      void patchBackendStreamConfig(cam.id, config);
    }
  }, [backendHealth.online, connectedCameras, config]);

  // Safety guard: if all cameras disconnect while in `live`, return immediately to `connect`
  useEffect(() => {
    if (!hasConnectedCameras && mode === "live") {
      setMode("connect");
      const next = new URLSearchParams(searchParams);
      next.delete("mode");
      setSearchParams(next, { replace: true });
    }
  }, [hasConnectedCameras, mode, searchParams, setSearchParams]);

  const evaluatedRooms = useMemo(
    () =>
      evaluateConnectedRooms(connectedCameras, config, tick, liveOverrides),
    [connectedCameras, config, tick, liveOverrides]
  );

  const activeRoom = useMemo(() => {
    if (evaluatedRooms.length === 0) return null;
    return (
      evaluatedRooms.find((r) => r.id === activeRoomId) ?? evaluatedRooms[0]
    );
  }, [evaluatedRooms, activeRoomId]);

  const uploadEvaluatedRoom = useMemo(() => {
    if (uploadTables === null && !uploadClassCounts) return null;
    return buildEvaluatedRoomFromTables(
      uploadTables ?? [],
      uploadFileName ? `Upload · ${uploadFileName}` : "Uploaded Media Analysis",
      uploadClassCounts
    );
  }, [uploadTables, uploadFileName, uploadClassCounts]);

  // Sync activeRoomId and selectedCameraId when cameras change
  useEffect(() => {
    if (!activeRoom) return;
    if (activeRoom.id !== activeRoomId) {
      setActiveRoomId(activeRoom.id);
    }
    if (!activeRoom.cameras.some((c) => c.cameraId === selectedCameraId)) {
      setSelectedCameraId(activeRoom.cameras[0]?.cameraId ?? "");
    }
  }, [activeRoom, activeRoomId, selectedCameraId]);

  // Broadcast connected rooms to `/display/:roomId` kiosk tabs
  useEffect(() => {
    if (!hasConnectedCameras) return;
    for (const r of evaluatedRooms) {
      broadcastRoomSnapshot(r, activeModel, backendMode);
    }
  }, [hasConnectedCameras, evaluatedRooms, activeModel, backendMode]);

  const handleModeChange = useCallback(
    (nextMode: AppMode) => {
      if (nextMode === "live" && connectedCameras.length === 0) return;
      setMode(nextMode);
      const next = new URLSearchParams(searchParams);
      if (nextMode === "connect") {
        next.delete("mode");
      } else {
        next.set("mode", nextMode);
      }
      setSearchParams(next, { replace: true });
    },
    [connectedCameras.length, searchParams, setSearchParams]
  );

  const handleConnectCamera = useCallback(
    (cam: ConnectedCamera) => {
      setConnectedCameras((prev) => {
        const filtered = prev.filter((c) => c.id !== cam.id);
        return [...filtered, cam];
      });
      setActiveRoomId(cam.roomId);
      setSelectedCameraId(cam.id);
      setConfig((prev) => ({ ...prev, zoneConfigFile: cam.zoneFile }));
      setMode("live");
      const next = new URLSearchParams(searchParams);
      next.set("mode", "live");
      setSearchParams(next, { replace: true });
    },
    [searchParams, setSearchParams]
  );

  const handleSimulateDemo = useCallback(() => {
    const demoCams = createDemoConnectedCameras();
    setConnectedCameras((prev) => {
      const existingIds = new Set(prev.map((c) => c.id));
      const toAdd = demoCams.filter((c) => !existingIds.has(c.id));
      return [...prev, ...toAdd];
    });
    setActiveRoomId("kantin-utama");
    setSelectedCameraId("CAM-01");
    setConfig((prev) => ({ ...prev, zoneConfigFile: "kantin_img4671.json" }));
    setMode("live");
    const next = new URLSearchParams(searchParams);
    next.set("mode", "live");
    setSearchParams(next, { replace: true });
  }, [searchParams, setSearchParams]);

  const handleDisconnectCamera = useCallback((cameraId: string) => {
    setConnectedCameras((prev) => {
      const target = prev.find((c) => c.id === cameraId);
      target?.mediaStream?.getTracks().forEach((t) => t.stop());
      if (target?.sourceKind === "stream" && target.streamMjpegUrl) {
        void disconnectBackendStream(target.id);
      }
      return prev.filter((c) => c.id !== cameraId);
    });
    setLiveOverrides((prev) => {
      if (!(cameraId in prev)) return prev;
      const next = { ...prev };
      delete next[cameraId];
      return next;
    });
  }, []);

  const handleDisconnectAll = useCallback(() => {
    setConnectedCameras((prev) => {
      for (const cam of prev) {
        cam.mediaStream?.getTracks().forEach((t) => t.stop());
        if (cam.sourceKind === "stream" && cam.streamMjpegUrl) {
          void disconnectBackendStream(cam.id);
        }
      }
      return [];
    });
    setLiveOverrides({});
    setHighlightedTableId(null);
  }, []);

  const handleLiveInferenceUpdate = useCallback(
    (cameraId: string, result: LiveCameraInferenceOverride) => {
      setLiveOverrides((prev) => ({ ...prev, [cameraId]: result }));
    },
    []
  );

  const handleRoomSwitch = useCallback(
    (roomId: string) => {
      setActiveRoomId(roomId);
      setHighlightedTableId(null);
      const target = evaluatedRooms.find((r) => r.id === roomId);
      const firstCamZone = target?.cameras[0]?.zoneFile;
      if (firstCamZone) {
        setConfig((prev) => ({
          ...prev,
          zoneConfigFile:
            prev.zoneConfigFile === "auto" || prev.zoneConfigFile === "none"
              ? prev.zoneConfigFile
              : firstCamZone,
        }));
      }
    },
    [evaluatedRooms]
  );

  const handleConfigChange = useCallback((patch: Partial<InferenceConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleUploadEvaluation = useCallback(
    (
      tables: EvaluatedTable[] | null,
      fileName?: string,
      classCounts?: ClassCounts
    ) => {
      setUploadTables(tables);
      setUploadFileName(fileName);
      setUploadClassCounts(classCounts);
    },
    []
  );

  const handleOpenDisplay = useCallback(() => {
    if (!activeRoom) return;
    window.open(
      `/display/${encodeURIComponent(activeRoom.id)}`,
      `ayd_display_${activeRoom.id}`,
      "noopener"
    );
  }, [activeRoom]);

  const showLeftConfig = mode === "live" || mode === "upload";
  const showRightStatus = mode === "live" || mode === "upload";
  const bodyLayoutClass = !showLeftConfig
    ? "cc-body cc-body--connect"
    : sidebarCollapsed
    ? "cc-body cc-body--sidebar-collapsed"
    : "cc-body";

  return (
    <div className="cc-shell">
      {/* 1. Floating Rounded Top Command Bar */}
      <header className="floating-card top-bar">
        <div className="top-bar__brand">
          {showLeftConfig ? (
            <button
              type="button"
              className="icon-chip-btn mobile-only-btn"
              onClick={() => setMobileConfigOpen(true)}
              aria-label="Open detection settings"
            >
              <SlidersHorizontal size={15} />
            </button>
          ) : null}
          <div className="brand-lockup">
            <span className="brand-title">Ada Yang Duduk?</span>
            <button
              type="button"
              data-testid="backend-status-badge"
              className={`pill-badge backend-badge-btn ${
                backendHealth.online
                  ? "pill-badge--free"
                  : "pill-badge--neutral"
              }`}
              onClick={() => void refreshBackendHealth()}
              title={
                backendHealth.online
                  ? `Connected to FastAPI (${backendHealth.device.toUpperCase()}). Click to refresh.`
                  : "FastAPI offline (Demo Mode). Click to retry connection."
              }
            >
              <span
                className={`backend-badge__dot ${
                  backendHealth.online
                    ? "backend-badge__dot--live"
                    : "backend-badge__dot--offline"
                }`}
                aria-hidden="true"
              />
              {backendHealth.online
                ? `FastAPI Live · ${backendHealth.device.toUpperCase()}`
                : "Demo · Retry API"}
            </button>
          </div>
        </div>

        {/* Dynamic Mode Switcher: Live Monitoring ONLY exists in DOM when >= 1 camera is connected */}
        <nav className="mode-switcher" aria-label="Workspace modes">
          {hasConnectedCameras ? (
            <button
              type="button"
              data-testid="tab-live-monitoring"
              className={`mode-tab ${mode === "live" ? "mode-tab--active" : ""}`}
              onClick={() => handleModeChange("live")}
            >
              <Activity size={14} />
              <span className="tab-label-long">Live Monitoring</span>
              <span className="tab-label-short">Live</span>
              <span className="live-count-pill tabular-mono">
                <span className="live-dot live-dot--sm" aria-hidden="true" />
                Live · {connectedCameras.length} cam
              </span>
            </button>
          ) : null}

          <button
            type="button"
            data-testid="tab-connect"
            className={`mode-tab ${mode === "connect" ? "mode-tab--active" : ""}`}
            onClick={() => handleModeChange("connect")}
          >
            <Camera size={14} />
            <span className="tab-label-long">Connect CCTV / Camera</span>
            <span className="tab-label-short">Connect</span>
          </button>

          <button
            type="button"
            data-testid="tab-upload"
            className={`mode-tab ${mode === "upload" ? "mode-tab--active" : ""}`}
            onClick={() => handleModeChange("upload")}
          >
            <Upload size={14} />
            <span className="tab-label-long">Upload Video / Photo</span>
            <span className="tab-label-short">Upload</span>
          </button>
        </nav>

        <div className="top-bar__actions">
          <button
            type="button"
            className="icon-chip-btn"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            title={
              theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Slate"
            }
            aria-label={
              theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Slate"
            }
          >
            {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
          </button>

          {hasConnectedCameras && activeRoom ? (
            <button
              type="button"
              className="display-launch-btn"
              onClick={handleOpenDisplay}
            >
              <MonitorUp size={14} />
              <span>Open Monitor Display</span>
            </button>
          ) : (
            <span className="no-camera-pill">
              <CameraOff size={13} />
              <span>No Active Camera</span>
            </span>
          )}
        </div>
      </header>

      {/* 2. Multi-Room Switcher Strip — ONLY visible in Live Monitoring when cameras are connected */}
      {hasConnectedCameras && mode === "live" ? (
        <div className="room-strip" role="tablist" aria-label="Connected Canteen Rooms">
          {evaluatedRooms.map((r) => {
            const isCurrent = activeRoom?.id === r.id;
            return (
              <button
                key={r.id}
                type="button"
                role="tab"
                aria-selected={isCurrent}
                className={`room-chip ${isCurrent ? "room-chip--active" : ""}`}
                onClick={() => handleRoomSwitch(r.id)}
              >
                <div className="room-chip__text">
                  <span className="room-chip__name">{r.name}</span>
                  <span className="room-chip__meta">
                    {r.cameras.length} cam · {r.seatingTypeLabel}
                  </span>
                </div>
                <span
                  className={`pill-badge tabular-mono ${
                    r.summary.free > 0
                      ? "pill-badge--free"
                      : "pill-badge--occupied"
                  }`}
                >
                  {r.summary.free} free
                </span>
              </button>
            );
          })}
        </div>
      ) : null}

      {/* 3. Airy Floating-Card Body */}
      <div className={bodyLayoutClass}>
        {showLeftConfig ? (
          <ConfigSidebar
            config={config}
            zoneOptions={backendHealth.zones}
            onChange={handleConfigChange}
            collapsed={sidebarCollapsed}
            onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
            mobileOpen={mobileConfigOpen}
            onCloseMobile={() => setMobileConfigOpen(false)}
          />
        ) : null}

        <main className="cc-main">
          {mode === "live" && activeRoom ? (
            <CameraFeedView
              room={activeRoom}
              config={config}
              activeModel={activeModel}
              backendOnline={backendHealth.online}
              layout={layout}
              onLayoutChange={setLayout}
              selectedCameraId={selectedCameraId}
              onSelectCamera={setSelectedCameraId}
              highlightedTableId={highlightedTableId}
              onSelectTable={setHighlightedTableId}
              onLiveInferenceUpdate={handleLiveInferenceUpdate}
              onAddCamera={() => handleModeChange("connect")}
              onDisconnectCamera={handleDisconnectCamera}
              onDisconnectAll={handleDisconnectAll}
            />
          ) : mode === "upload" ? (
            <UploadWorkspace
              config={config}
              activeModel={activeModel}
              backendOnline={backendHealth.online}
              onEvaluationChange={handleUploadEvaluation}
            />
          ) : (
            <ConnectWorkspace
              config={config}
              connectedCameras={connectedCameras}
              backendOnline={backendHealth.online}
              zoneOptions={backendHealth.zones}
              onConnectCamera={handleConnectCamera}
              onSimulateDemo={handleSimulateDemo}
              onDisconnectCamera={handleDisconnectCamera}
              onConfigChange={handleConfigChange}
            />
          )}
        </main>

        {showRightStatus ? (
          <SeatStatusPanel
            room={mode === "live" ? activeRoom : uploadEvaluatedRoom}
            highlightedTableId={highlightedTableId}
            onSelectTable={setHighlightedTableId}
            emptyTitle="Waiting for Media"
            emptyDescription="Unggah foto atau video kantin untuk menampilkan ringkasan Free, Occupied, Reserved, dan Needs Cleaning per meja."
          />
        ) : null}
      </div>
    </div>
  );
}
