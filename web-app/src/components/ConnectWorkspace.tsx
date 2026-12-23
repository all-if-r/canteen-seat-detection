import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  Camera,
  ChevronDown,
  ChevronUp,
  Link2,
  Loader2,
  Play,
  Plus,
  Radio,
  RefreshCw,
  Trash2,
  Video,
} from "lucide-react";
import {
  ROOM_OPTIONS,
  ZONE_CONFIG_FILES,
  connectBackendStream,
} from "../services/inferenceApi";
import type {
  ConnectedCamera,
  InferenceConfig,
  ZoneOption,
} from "../types/canteen";

const CctvRigWidget = lazy(() => import("./CctvRigWidget"));

interface ConnectWorkspaceProps {
  config: InferenceConfig;
  connectedCameras: ConnectedCamera[];
  backendOnline: boolean;
  zoneOptions: ZoneOption[];
  onConnectCamera: (camera: ConnectedCamera) => void;
  onSimulateDemo: () => void;
  onDisconnectCamera: (cameraId: string) => void;
  onConfigChange: (patch: Partial<InferenceConfig>) => void;
}

type SourceKind = "webcam" | "stream";

export function ConnectWorkspace({
  config,
  connectedCameras,
  backendOnline,
  zoneOptions,
  onConnectCamera,
  onSimulateDemo,
  onDisconnectCamera,
  onConfigChange,
}: ConnectWorkspaceProps) {
  const zones = zoneOptions.length > 0 ? zoneOptions : ZONE_CONFIG_FILES;
  const [sourceKind, setSourceKind] = useState<SourceKind>("webcam");
  const [targetRoomId, setTargetRoomId] = useState(ROOM_OPTIONS[0].id);
  const [zoneFile, setZoneFile] = useState(config.zoneConfigFile);

  // Local webcam device enumeration
  const [videoDevices, setVideoDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState("");
  const [webcamBusy, setWebcamBusy] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);

  // Network CCTV stream form
  const [streamName, setStreamName] = useState("CAM-RTSP-01");
  const [streamUrl, setStreamUrl] = useState("rtsp://192.168.1.40:554/h264/ch1");
  const [streamBusy, setStreamBusy] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);

  const [rigCollapsed, setRigCollapsed] = useState(false);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const cams = list.filter((d) => d.kind === "videoinput");
      setVideoDevices(cams);
      if (cams.length > 0 && !selectedDeviceId) {
        setSelectedDeviceId(cams[0].deviceId);
      }
    } catch {
      // Ignore enumeration errors before permission
    }
  }, [selectedDeviceId]);

  useEffect(() => {
    void refreshDevices();
  }, [refreshDevices]);

  const handleRoomChange = useCallback(
    (nextRoomId: string) => {
      setTargetRoomId(nextRoomId);
      const roomMeta = ROOM_OPTIONS.find((r) => r.id === nextRoomId);
      if (roomMeta && zones.some((z) => z.id === roomMeta.defaultZoneFile)) {
        setZoneFile(roomMeta.defaultZoneFile);
        onConfigChange({ zoneConfigFile: roomMeta.defaultZoneFile });
      }
    },
    [onConfigChange, zones]
  );

  const handleConnectWebcam = useCallback(async () => {
    setWebcamError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setWebcamError(
        "Browser tidak mendukung akses getUserMedia atau konteks belum HTTPS/localhost."
      );
      return;
    }
    setWebcamBusy(true);
    try {
      const videoConstraint: MediaTrackConstraints = selectedDeviceId
        ? {
            deviceId: { exact: selectedDeviceId },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          }
        : { width: { ideal: 1280 }, height: { ideal: 720 } };

      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraint,
        audio: false,
      });
      await refreshDevices();

      const trackLabel =
        mediaStream.getVideoTracks()[0]?.label || "Local Device Camera";
      const camId = `WEBCAM-${connectedCameras.length + 1}`;

      onConnectCamera({
        id: camId,
        label: `${camId} · ${trackLabel}`,
        roomId: targetRoomId,
        sourceKind: "webcam",
        zoneFile,
        deviceId: selectedDeviceId || undefined,
        mediaStream,
        connectedAt: Date.now(),
      });
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Izin kamera ditolak atau perangkat tidak tersedia.";
      setWebcamError(
        `Tidak dapat mengakses kamera: ${msg}. Anda dapat mencoba tombol "Simulate Demo Stream" di bawah untuk pengujian UI.`
      );
    } finally {
      setWebcamBusy(false);
    }
  }, [
    selectedDeviceId,
    refreshDevices,
    connectedCameras.length,
    targetRoomId,
    zoneFile,
    onConnectCamera,
  ]);

  const handleConnectStream = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      setStreamError(null);
      const trimmed = streamUrl.trim();
      if (
        !trimmed.startsWith("rtsp://") &&
        !trimmed.startsWith("http://") &&
        !trimmed.startsWith("https://")
      ) {
        setStreamError(
          "URL stream harus diawali rtsp://, http:// (MJPEG), atau https:// (HLS .m3u8)."
        );
        return;
      }

      const cleanId =
        streamName.trim() || `CCTV-${connectedCameras.length + 1}`;

      if (backendOnline) {
        setStreamBusy(true);
        try {
          const connected = await connectBackendStream(cleanId, trimmed, {
            ...config,
            zoneConfigFile: zoneFile,
          });
          onConnectCamera({
            id: connected.streamId,
            label: `${connected.streamId} · Network Stream`,
            roomId: targetRoomId,
            sourceKind: "stream",
            zoneFile,
            streamUrl: trimmed,
            streamMjpegUrl: connected.mjpegUrl,
            connectedAt: Date.now(),
          });
        } catch (err) {
          setStreamError(
            err instanceof Error
              ? err.message
              : "Gagal terhubung ke stream CCTV melalui FastAPI."
          );
        } finally {
          setStreamBusy(false);
        }
        return;
      }

      // Offline demo fallback
      onConnectCamera({
        id: cleanId,
        label: `${cleanId} · Network Stream (Demo)`,
        roomId: targetRoomId,
        sourceKind: "stream",
        zoneFile,
        streamUrl: trimmed,
        connectedAt: Date.now(),
      });
    },
    [
      streamUrl,
      streamName,
      connectedCameras.length,
      backendOnline,
      config,
      targetRoomId,
      zoneFile,
      onConnectCamera,
    ]
  );

  return (
    <div className="workspace-pane">
      <div className="connect-hero-grid">
        {/* Left: Real Camera & CCTV Stream Connection Card */}
        <section className="floating-card connect-main-card">
          <div className="card-heading">
            <div>
              <h1 className="card-title">Connect CCTV / Camera</h1>
              <p className="card-subtitle">
                Hubungkan kamera perangkat atau URL stream CCTV untuk membuka
                tab <strong>Live Monitoring</strong> secara otomatis.
                {backendOnline
                  ? " FastAPI backend aktif — frame kamera langsung dideteksi dengan model hasil training Anda."
                  : " Jalankan FastAPI backend untuk deteksi real-time."}
              </p>
            </div>
            <span className="pill-badge pill-badge--neutral tabular-mono">
              {connectedCameras.length === 0
                ? "0 active"
                : `${connectedCameras.length} connected`}
            </span>
          </div>

          {/* Source Switcher */}
          <div className="segmented-pill-bar" role="group" aria-label="Camera source type">
            <button
              type="button"
              className={`seg-btn ${sourceKind === "webcam" ? "seg-btn--active" : ""}`}
              onClick={() => setSourceKind("webcam")}
            >
              <Camera size={15} />
              <span>Local Webcam / Device Camera</span>
            </button>
            <button
              type="button"
              className={`seg-btn ${sourceKind === "stream" ? "seg-btn--active" : ""}`}
              onClick={() => setSourceKind("stream")}
            >
              <Link2 size={15} />
              <span>Add CCTV Stream (RTSP / HLS / MJPEG)</span>
            </button>
          </div>

          {/* Shared Room & Zone Target Selectors */}
          <div className="form-grid-2">
            <div className="form-field">
              <label htmlFor="connect-room-select">Target Canteen Room</label>
              <select
                id="connect-room-select"
                className="field-select"
                value={targetRoomId}
                onChange={(e) => handleRoomChange(e.target.value)}
              >
                {ROOM_OPTIONS.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} ({r.seatingTypeLabel})
                  </option>
                ))}
              </select>
            </div>

            <div className="form-field">
              <label htmlFor="connect-zone-select">Camera Zone Config (.json)</label>
              <select
                id="connect-zone-select"
                className="field-select"
                value={zoneFile}
                onChange={(e) => {
                  setZoneFile(e.target.value);
                  onConfigChange({ zoneConfigFile: e.target.value });
                }}
              >
                {zones.map((z) => (
                  <option key={z.id} value={z.id}>
                    {z.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {sourceKind === "webcam" ? (
            <div className="connect-source-panel">
              <div className="form-field">
                <div className="field-label-row">
                  <label htmlFor="device-camera-select">Select Camera Device</label>
                  <button
                    type="button"
                    className="text-action-btn"
                    onClick={() => void refreshDevices()}
                  >
                    <RefreshCw size={12} />
                    <span>Refresh Devices</span>
                  </button>
                </div>
                <select
                  id="device-camera-select"
                  className="field-select"
                  value={selectedDeviceId}
                  onChange={(e) => setSelectedDeviceId(e.target.value)}
                >
                  {videoDevices.length === 0 ? (
                    <option value="">Default System Camera (auto-detect)</option>
                  ) : (
                    videoDevices.map((d, i) => (
                      <option key={d.deviceId || i} value={d.deviceId}>
                        {d.label || `Camera Device ${i + 1}`}
                      </option>
                    ))
                  )}
                </select>
              </div>

              {webcamError ? (
                <div className="inline-error" role="alert">
                  <AlertCircle size={15} />
                  <span>{webcamError}</span>
                </div>
              ) : null}

              <div className="connect-action-row">
                <button
                  type="button"
                  className="primary-btn"
                  disabled={webcamBusy}
                  onClick={() => void handleConnectWebcam()}
                >
                  <Video size={15} />
                  <span>
                    {webcamBusy
                      ? "Requesting Camera Access…"
                      : "Connect Local Webcam"}
                  </span>
                </button>
              </div>
            </div>
          ) : (
            <form
              className="connect-source-panel"
              onSubmit={(e) => void handleConnectStream(e)}
            >
              <div className="form-grid-stream">
                <div className="form-field">
                  <label htmlFor="stream-name-input">Camera ID / Label</label>
                  <input
                    id="stream-name-input"
                    type="text"
                    className="field-input tabular-mono"
                    value={streamName}
                    onChange={(e) => setStreamName(e.target.value)}
                    placeholder="CAM-01"
                  />
                </div>
                <div className="form-field">
                  <label htmlFor="stream-url-input">
                    Stream URL (RTSP / HLS / HTTP MJPEG)
                  </label>
                  <input
                    id="stream-url-input"
                    type="text"
                    className="field-input tabular-mono"
                    value={streamUrl}
                    onChange={(e) => setStreamUrl(e.target.value)}
                    placeholder="rtsp://192.168.1.40:554/h264/ch1"
                  />
                </div>
              </div>

              <div className="preset-row">
                <button
                  type="button"
                  className="pill-filter"
                  onClick={() =>
                    setStreamUrl("rtsp://192.168.1.40:554/h264/ch1")
                  }
                >
                  RTSP Preset
                </button>
                <button
                  type="button"
                  className="pill-filter"
                  onClick={() =>
                    setStreamUrl("https://canteen.local/hls/cam01.m3u8")
                  }
                >
                  HLS (.m3u8)
                </button>
                <button
                  type="button"
                  className="pill-filter"
                  onClick={() =>
                    setStreamUrl("http://192.168.1.40:8080/video.mjpeg")
                  }
                >
                  HTTP MJPEG
                </button>
              </div>

              {streamError ? (
                <div className="inline-error" role="alert">
                  <AlertCircle size={15} />
                  <span>{streamError}</span>
                </div>
              ) : null}

              <div className="connect-action-row">
                <button
                  type="submit"
                  className="primary-btn"
                  disabled={streamBusy}
                >
                  {streamBusy ? (
                    <Loader2 size={15} className="spin-icon" />
                  ) : (
                    <Plus size={15} />
                  )}
                  <span>
                    {streamBusy
                      ? "Connecting to CCTV Stream…"
                      : "Connect CCTV Stream"}
                  </span>
                </button>
              </div>
            </form>
          )}

          {/* Optional Explicit Secondary Action: Simulate Demo Stream */}
          <div className="demo-trigger-box">
            <div className="demo-trigger-box__text">
              <strong>Testing without physical CCTV hardware?</strong>
              <span>
                Aktifkan simulasi multi-ruangan secara manual untuk menguji
                Live Monitoring, layout grid, dan sinkronisasi Monitor Display.
              </span>
            </div>
            <button
              type="button"
              className="secondary-btn"
              onClick={onSimulateDemo}
            >
              <Play size={14} />
              <span>Simulate Demo Stream</span>
            </button>
          </div>

          {/* Active Connected Cameras Summary */}
          {connectedCameras.length > 0 ? (
            <div className="connected-list-box">
              <div className="connected-list-box__head">
                <span className="connected-list-box__title">
                  <Radio size={13} />
                  Active Cameras ({connectedCameras.length})
                </span>
              </div>
              <div className="connected-cam-chips">
                {connectedCameras.map((cam) => (
                  <div key={cam.id} className="connected-cam-chip">
                    <span className="live-dot" />
                    <span className="tabular-mono">{cam.id}</span>
                    <span className="connected-cam-chip__room">
                      {ROOM_OPTIONS.find((r) => r.id === cam.roomId)?.shortName ??
                        cam.roomId}
                    </span>
                    <button
                      type="button"
                      className="chip-remove-btn"
                      onClick={() => onDisconnectCamera(cam.id)}
                      aria-label={`Disconnect ${cam.id}`}
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </section>

        {/* Right: Rounded 3D CCTV Camera Rig Preview Card */}
        <aside className="floating-card rig-preview-card">
          <div className="panel-header">
            <div className="panel-header__title">
              <span>Camera Rig 3D Preview</span>
            </div>
            <button
              type="button"
              className="icon-chip-btn"
              onClick={() => setRigCollapsed((c) => !c)}
              aria-expanded={!rigCollapsed}
              aria-label={
                rigCollapsed ? "Expand Camera Rig 3D" : "Collapse Camera Rig 3D"
              }
            >
              {rigCollapsed ? <ChevronDown size={15} /> : <ChevronUp size={15} />}
            </button>
          </div>

          {!rigCollapsed ? (
            <div className="rig-preview-card__body">
              <p className="panel-note-inline">
                Inspeksi sudut pemasangan CCTV fixed-mount (~45° overhead) agar
                poligon bangku panjang, kursi, dan area lesehan terdeteksi
                optimal. Widget 3D otomatis di-unmount saat masuk ke Live
                Monitoring.
              </p>
              <Suspense
                fallback={
                  <div className="widget-skeleton">Loading 3D CCTV rig…</div>
                }
              >
                <CctvRigWidget />
              </Suspense>
            </div>
          ) : (
            <div className="rig-collapsed-note">
              3D Camera Rig disembunyikan. Klik panah untuk menampilkan pratinjau
              perangkat.
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
