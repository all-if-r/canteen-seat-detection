import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, useProgress } from "@react-three/drei";
import { EffectComposer, Vignette } from "@react-three/postprocessing";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { Gauge, RotateCcw, Volume2, VolumeX } from "lucide-react";
import { CanteenEnvironment } from "../scene/CanteenEnvironment";
import {
  CctvCenterpiece,
  DEFAULT_CCTV_PITCH,
  DEFAULT_CCTV_YAW,
} from "../scene/CctvCenterpiece";
import { AmbientWindAudio } from "../audio/ambientWind";

const DEFAULT_CAM_POS = new THREE.Vector3(3.15, 2.24, 8.65);
const DEFAULT_CAM_TARGET = new THREE.Vector3(0, 1.6, 0.85);

function LoadingCurtain({
  liteMode,
  onToggleLite,
}: {
  liteMode: boolean;
  onToggleLite: () => void;
}) {
  const { active, progress } = useProgress();
  const [ready, setReady] = useState(false);

  useEffect(() => {
    if (!active && progress >= 100) {
      const id = window.setTimeout(() => setReady(true), 220);
      return () => window.clearTimeout(id);
    }
    return undefined;
  }, [active, progress]);

  useEffect(() => {
    const fallback = window.setTimeout(() => setReady(true), 15000);
    return () => window.clearTimeout(fallback);
  }, []);

  const pct = Math.min(100, Math.round(progress));

  return (
    <div
      className={`loading-curtain ${ready ? "loading-curtain--done" : ""}`}
      aria-hidden={ready}
    >
      <div className="loading-inner">
        <div className="loading-row">
          <span>ADA YANG DUDUK?</span>
          <span>{pct}%</span>
        </div>
        <div className="loading-track">
          <div className="loading-fill" style={{ width: `${pct}%` }} />
        </div>
        <div className="loading-lite-row">
          <span>Loading 3D campus canteen &amp; HDRI</span>
          <button
            type="button"
            className="hud-toggle-btn"
            aria-pressed={liteMode}
            onClick={onToggleLite}
          >
            Lite Mode: {liteMode ? "On" : "Off"}
          </button>
        </div>
      </div>
    </div>
  );
}

function SceneOrbitRig({
  controlsRef,
  resetNonce,
  onCameraTelemetry,
}: {
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
  resetNonce: number;
  onCameraTelemetry?: (azimuthDeg: number, dist: number) => void;
}) {
  const { camera } = useThree();
  const resettingRef = useRef(false);
  const lastReportRef = useRef("");

  useEffect(() => {
    if (resetNonce > 0) {
      resettingRef.current = true;
    }
  }, [resetNonce]);

  // Cancel smooth camera reset immediately if user begins a manual drag or wheel zoom
  useEffect(() => {
    const ctrl = controlsRef.current;
    if (!ctrl) return undefined;
    const stopReset = () => {
      resettingRef.current = false;
    };
    ctrl.addEventListener("start", stopReset);
    return () => {
      ctrl.removeEventListener("start", stopReset);
    };
  }, [controlsRef]);

  useFrame((_, delta) => {
    const ctrl = controlsRef.current;
    if (!ctrl) return;

    if (resettingRef.current) {
      camera.position.lerp(DEFAULT_CAM_POS, 1 - Math.exp(-8 * delta));
      ctrl.target.lerp(DEFAULT_CAM_TARGET, 1 - Math.exp(-8 * delta));
      ctrl.update();
      if (
        camera.position.distanceTo(DEFAULT_CAM_POS) < 0.015 &&
        ctrl.target.distanceTo(DEFAULT_CAM_TARGET) < 0.015
      ) {
        camera.position.copy(DEFAULT_CAM_POS);
        ctrl.target.copy(DEFAULT_CAM_TARGET);
        ctrl.update();
        resettingRef.current = false;
      }
    }

    if (onCameraTelemetry) {
      const az = Math.round(THREE.MathUtils.radToDeg(ctrl.getAzimuthalAngle()));
      const dist = Number(camera.position.distanceTo(ctrl.target).toFixed(2));
      const key = `${az}:${dist}`;
      if (key !== lastReportRef.current) {
        lastReportRef.current = key;
        onCameraTelemetry(az, dist);
      }
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      target={[DEFAULT_CAM_TARGET.x, DEFAULT_CAM_TARGET.y, DEFAULT_CAM_TARGET.z]}
      enableRotate
      enableZoom
      enablePan={false}
      enableDamping
      dampingFactor={0.06}
      rotateSpeed={0.72}
      zoomSpeed={0.9}
      minDistance={1.85}
      maxDistance={23.5}
      minPolarAngle={0.18}
      maxPolarAngle={Math.PI / 2 - 0.05}
    />
  );
}

export function LandingScenePage() {
  const navigate = useNavigate();
  const [liteMode, setLiteMode] = useState<boolean>(() => {
    try {
      return window.sessionStorage.getItem("ayd_lite_mode") === "1";
    } catch {
      return false;
    }
  });
  const [soundOn, setSoundOn] = useState(false);
  const [resetNonce, setResetNonce] = useState(0);
  const [cctvAngles, setCctvAngles] = useState(() => ({
    yaw: Math.round(THREE.MathUtils.radToDeg(DEFAULT_CCTV_YAW)),
    pitch: Math.round(THREE.MathUtils.radToDeg(DEFAULT_CCTV_PITCH)),
    dragging: false,
  }));
  const [camState, setCamState] = useState({ azimuth: 0, distance: 6.52 });

  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const windAudioRef = useRef<AmbientWindAudio | null>(null);

  useEffect(() => {
    windAudioRef.current = new AmbientWindAudio();
    return () => {
      windAudioRef.current?.stop();
      windAudioRef.current = null;
    };
  }, []);

  const handleToggleLite = useCallback(() => {
    setLiteMode((prev) => {
      const next = !prev;
      try {
        window.sessionStorage.setItem("ayd_lite_mode", next ? "1" : "0");
      } catch {
        // ignore storage restrictions
      }
      return next;
    });
  }, []);

  const handleToggleSound = useCallback(async () => {
    if (!windAudioRef.current) {
      windAudioRef.current = new AmbientWindAudio();
    }
    const next = !soundOn;
    const active = await windAudioRef.current.setEnabled(next);
    setSoundOn(active);
  }, [soundOn]);

  const handleResetView = useCallback(() => {
    setResetNonce((n) => n + 1);
  }, []);

  const handleCctvTelemetry = useCallback(
    (yaw: number, pitch: number, dragging: boolean) => {
      setCctvAngles({ yaw, pitch, dragging });
    },
    []
  );

  const handleCameraTelemetry = useCallback((azimuth: number, distance: number) => {
    setCamState({ azimuth, distance });
  }, []);

  return (
    <div
      className="stage-viewport"
      data-cctv-yaw={cctvAngles.yaw}
      data-cctv-pitch={cctvAngles.pitch}
      data-cctv-dragging={cctvAngles.dragging ? "true" : "false"}
      data-cam-azimuth={camState.azimuth}
      data-cam-distance={camState.distance}
    >
      <LoadingCurtain liteMode={liteMode} onToggleLite={handleToggleLite} />

      <div className="stage-canvas-wrap">
        <Canvas
          shadows={liteMode ? false : "percentage"}
          dpr={liteMode ? 1 : [1, 2]}
          camera={{
            position: [DEFAULT_CAM_POS.x, DEFAULT_CAM_POS.y, DEFAULT_CAM_POS.z],
            fov: 44,
            near: 0.1,
            far: 140,
          }}
          gl={{
            antialias: !liteMode,
            powerPreference: "high-performance",
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.04,
          }}
        >
          <Suspense fallback={null}>
            <CanteenEnvironment liteMode={liteMode} />
            <CctvCenterpiece
              liteMode={liteMode}
              controlsRef={controlsRef}
              resetNonce={resetNonce}
              onRotationTelemetry={handleCctvTelemetry}
            />
            <SceneOrbitRig
              controlsRef={controlsRef}
              resetNonce={resetNonce}
              onCameraTelemetry={handleCameraTelemetry}
            />
            {!liteMode ? (
              <EffectComposer multisampling={0}>
                <Vignette eskil={false} offset={0.3} darkness={0.28} />
              </EffectComposer>
            ) : null}
          </Suspense>
        </Canvas>
      </div>

      <div className="stage-atmosphere-scrim" />

      {/* Minimalist Editorial HUD Overlay */}
      <div className="hud-layer">
        <header className="hud-top-left">
          <h1 className="brand-wordmark">
            ADA YANG DUDUK?
            {liteMode ? <span className="lite-stage-indicator">LITE</span> : null}
          </h1>
          <p className="brand-sublabel">
            // Canteen Seat Availability Detection · GAB01
          </p>
          <p className="brand-meta">
            Semi-Outdoor Campus Canteen
            <br />
            Shared Benches, Chairs &amp; Lesehan
          </p>
        </header>

        <aside className="hud-top-right" aria-label="Project manifesto">
          <p className="manifesto-tag">////// Manifesto</p>
          <p className="manifesto-copy">
            Real-time seat intelligence from a single fixed camera—mapping free
            space, reserved belongings, and tables awaiting clearing across
            campus canteens.
          </p>
        </aside>

        <div className="hud-bottom-left">
          <p className="hud-hint">
            Hold &amp; drag CCTV to rotate · Hold &amp; drag background to look
            around · Scroll to zoom
          </p>
          <div className="hud-toggles">
            <button
              type="button"
              className="hud-toggle-btn"
              aria-pressed={soundOn}
              onClick={handleToggleSound}
            >
              {soundOn ? (
                <Volume2 size={13} strokeWidth={1.8} />
              ) : (
                <VolumeX size={13} strokeWidth={1.8} />
              )}
              <span>Sound: {soundOn ? "On" : "Off"}</span>
            </button>
            <button
              type="button"
              className="hud-toggle-btn"
              aria-pressed={liteMode}
              onClick={handleToggleLite}
            >
              <Gauge size={13} strokeWidth={1.8} />
              <span>Lite Mode: {liteMode ? "On" : "Off"}</span>
            </button>
            <button
              type="button"
              className="hud-toggle-btn hud-reset-btn"
              onClick={handleResetView}
            >
              <RotateCcw size={13} strokeWidth={1.8} />
              <span>Reset View</span>
            </button>
          </div>
        </div>

        <nav className="hud-bottom-center" aria-label="Primary actions">
          <button
            type="button"
            className="action-btn action-btn--primary"
            onClick={() => navigate("/app")}
          >
            <span className="signal-pip" aria-hidden="true" />
            <span>Start Monitoring</span>
          </button>
          <button
            type="button"
            className="action-btn"
            onClick={() => navigate("/app?mode=upload")}
          >
            <span>Upload Video / Photo</span>
          </button>
          <button
            type="button"
            className="action-btn"
            onClick={() => navigate("/app?mode=live")}
          >
            <span>Connect CCTV / Camera</span>
          </button>
        </nav>
      </div>
    </div>
  );
}
