import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, ThreeEvent, useFrame } from "@react-three/fiber";
import { ContactShadows, useGLTF } from "@react-three/drei";
import { RotateCcw } from "lucide-react";

const DEFAULT_YAW = -0.45;
const DEFAULT_PITCH = 0.14;

interface CctvModelProps {
  resetNonce: number;
  onAngleChange?: (yawDeg: number, pitchDeg: number) => void;
}

function CctvStudioModel({ resetNonce, onAngleChange }: CctvModelProps) {
  const gltf = useGLTF("/models/cctv.glb");
  const rigRef = useRef<THREE.Group>(null);
  const draggingRef = useRef(false);
  const hoveredRef = useRef(false);
  const lastPtrRef = useRef({ x: 0, y: 0 });
  const targetYawRef = useRef(DEFAULT_YAW);
  const targetPitchRef = useRef(DEFAULT_PITCH);

  const parts = useMemo(() => {
    const meshes: THREE.Mesh[] = [];
    let lensMesh: THREE.Mesh | null = null;

    gltf.scene.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (!m.isMesh || !m.geometry) return;
      meshes.push(m);
      const name = (m.geometry.name || m.name || "").toLowerCase();
      if (name.includes("lens") || m.name.toLowerCase() === "object_8") {
        lensMesh = m;
      }
    });

    if (meshes.length === 0) return null;

    const box = new THREE.Box3();
    for (const m of meshes) {
      m.geometry.computeBoundingBox();
      if (m.geometry.boundingBox) box.union(m.geometry.boundingBox);
    }

    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxSpan = Math.max(size.x, size.y, size.z, 1);
    const scale = 2.0 / maxSpan;

    const bodyMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#475569"),
      roughness: 0.3,
      metalness: 0.52,
    });

    const lensMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#0f172a"),
      roughness: 0.14,
      metalness: 0.85,
    });

    return {
      meshes,
      lensMesh,
      center,
      scale,
      bodyMat,
      lensMat,
      boundsHalf: size.clone().multiplyScalar(scale * 0.5),
    };
  }, [gltf.scene]);

  useEffect(() => {
    targetYawRef.current = DEFAULT_YAW;
    targetPitchRef.current = DEFAULT_PITCH;
    onAngleChange?.(
      Math.round(THREE.MathUtils.radToDeg(DEFAULT_YAW)),
      Math.round(THREE.MathUtils.radToDeg(DEFAULT_PITCH))
    );
  }, [resetNonce, onAngleChange]);

  useEffect(() => {
    const onMove = (ev: PointerEvent) => {
      if (!draggingRef.current) return;
      const dx = ev.clientX - lastPtrRef.current.x;
      const dy = ev.clientY - lastPtrRef.current.y;
      lastPtrRef.current = { x: ev.clientX, y: ev.clientY };

      targetYawRef.current += dx * 0.012;
      targetPitchRef.current = THREE.MathUtils.clamp(
        targetPitchRef.current + dy * 0.01,
        -Math.PI * 0.45,
        Math.PI * 0.45
      );
    };

    const onUp = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      document.body.style.cursor = hoveredRef.current ? "grab" : "auto";
      onAngleChange?.(
        Math.round(THREE.MathUtils.radToDeg(targetYawRef.current)),
        Math.round(THREE.MathUtils.radToDeg(targetPitchRef.current))
      );
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      document.body.style.cursor = "auto";
    };
  }, [onAngleChange]);

  const handleDown = useCallback((e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    draggingRef.current = true;
    lastPtrRef.current = { x: e.clientX, y: e.clientY };
    document.body.style.cursor = "grabbing";
  }, []);

  const handleDblClick = useCallback(
    (e: ThreeEvent<MouseEvent>) => {
      e.stopPropagation();
      targetYawRef.current = DEFAULT_YAW;
      targetPitchRef.current = DEFAULT_PITCH;
      onAngleChange?.(
        Math.round(THREE.MathUtils.radToDeg(DEFAULT_YAW)),
        Math.round(THREE.MathUtils.radToDeg(DEFAULT_PITCH))
      );
    },
    [onAngleChange]
  );

  useFrame((_, delta) => {
    if (!rigRef.current) return;
    rigRef.current.rotation.order = "YXZ";
    rigRef.current.rotation.y = THREE.MathUtils.damp(
      rigRef.current.rotation.y,
      targetYawRef.current,
      14,
      delta
    );
    rigRef.current.rotation.x = THREE.MathUtils.damp(
      rigRef.current.rotation.x,
      targetPitchRef.current,
      14,
      delta
    );
    rigRef.current.rotation.z = 0;
  });

  if (!parts) return null;

  const { scale: s, center: c } = parts;

  return (
    <>
      <group
        ref={rigRef}
        position={[0, 0.12, 0]}
        rotation={[DEFAULT_PITCH, DEFAULT_YAW, 0, "YXZ"]}
        onPointerDown={handleDown}
        onDoubleClick={handleDblClick}
        onPointerOver={(e) => {
          e.stopPropagation();
          hoveredRef.current = true;
          if (!draggingRef.current) document.body.style.cursor = "grab";
        }}
        onPointerOut={() => {
          hoveredRef.current = false;
          if (!draggingRef.current) document.body.style.cursor = "auto";
        }}
      >
        <mesh visible={false}>
          <boxGeometry
            args={[
              parts.boundsHalf.x * 2.3,
              parts.boundsHalf.y * 2.3,
              parts.boundsHalf.z * 2.3,
            ]}
          />
          <meshBasicMaterial transparent opacity={0} />
        </mesh>

        {parts.meshes.map((m, idx) => (
          <mesh
            key={idx}
            geometry={m.geometry}
            material={m === parts.lensMesh ? parts.lensMat : parts.bodyMat}
            scale={s}
            position={[-c.x * s, -c.y * s, -c.z * s]}
          />
        ))}

        {/* Emerald status LED */}
        <mesh
          position={[
            (7.58 - c.x) * s,
            (44.6 - c.y) * s,
            (36.5 - c.z) * s,
          ]}
        >
          <sphereGeometry args={[0.025, 14, 14]} />
          <meshStandardMaterial
            color="#22c55e"
            emissive="#22c55e"
            emissiveIntensity={1.6}
          />
        </mesh>
      </group>

      <ContactShadows
        position={[0, -0.82, 0]}
        opacity={0.35}
        scale={4.2}
        blur={2.2}
        far={2.4}
        resolution={256}
        color="#05070a"
      />
    </>
  );
}

export interface CctvRigWidgetProps {
  compact?: boolean;
  caption?: string;
}

export default function CctvRigWidget({
  compact = false,
  caption = "Hold & drag to inspect 360° · Double-click to reset",
}: CctvRigWidgetProps) {
  const [resetNonce, setResetNonce] = useState(0);
  const [angles, setAngles] = useState({ yaw: -26, pitch: 8 });

  const handleAngleChange = useCallback((yaw: number, pitch: number) => {
    setAngles({ yaw, pitch });
  }, []);

  return (
    <div
      className={`cctv-widget ${compact ? "cctv-widget--compact" : ""}`}
      data-widget-yaw={angles.yaw}
      data-widget-pitch={angles.pitch}
    >
      <div className="cctv-widget__canvas">
        <Canvas
          dpr={[1, 1.5]}
          camera={{ position: [0, 0.28, 3.35], fov: 36, near: 0.1, far: 30 }}
          gl={{
            antialias: true,
            alpha: true,
            powerPreference: "low-power",
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.08,
          }}
        >
          {/* Crisp lightweight 3-point studio lighting — zero 4K HDRI download */}
          <ambientLight intensity={1.35} />
          <directionalLight position={[4, 6, 5]} intensity={2.6} color="#ffffff" />
          <directionalLight position={[-4, 4, 4]} intensity={1.6} color="#dbeafe" />
          <directionalLight position={[0, -3, 4]} intensity={0.75} color="#94a3b8" />
          <Suspense fallback={null}>
            <CctvStudioModel
              resetNonce={resetNonce}
              onAngleChange={handleAngleChange}
            />
          </Suspense>
        </Canvas>
      </div>

      <div className="cctv-widget__footer">
        <span className="cctv-widget__hint">{caption}</span>
        <div className="cctv-widget__meta">
          <span className="tabular-mono">
            {angles.yaw}° / {angles.pitch}°
          </span>
          <button
            type="button"
            className="icon-chip-btn"
            onClick={() => setResetNonce((n) => n + 1)}
            title="Reset CCTV angle"
            aria-label="Reset CCTV angle"
          >
            <RotateCcw size={12} />
          </button>
        </div>
      </div>
    </div>
  );
}
