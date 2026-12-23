import { useCallback, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { ThreeEvent, useFrame } from "@react-three/fiber";
import { ContactShadows, useGLTF } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { CANTEEN_FLOOR_Y } from "./CanteenArchitecture";

export const DEFAULT_CCTV_POS: [number, number, number] = [0, 1.68, 0.85];
export const DEFAULT_CCTV_YAW = -0.06;
export const DEFAULT_CCTV_PITCH = 0.08;

interface CctvCenterpieceProps {
  liteMode: boolean;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
  resetNonce: number;
  onRotationTelemetry?: (yawDeg: number, pitchDeg: number, dragging: boolean) => void;
}

interface ExtractedCctvParts {
  baseGeo: THREE.BufferGeometry;
  stemGeo: THREE.BufferGeometry;
  bodyGeo: THREE.BufferGeometry;
  lensGeo: THREE.BufferGeometry;
  bodyMat: THREE.MeshStandardMaterial;
  lensMat: THREE.MeshStandardMaterial;
  center: THREE.Vector3;
  unitScale: number;
  boundsHalf: THREE.Vector3;
}

function makeCharcoalMaterial(
  srcMat: THREE.Material | THREE.Material[] | undefined,
  isLens: boolean
): THREE.MeshStandardMaterial {
  const first = Array.isArray(srcMat) ? srcMat[0] : srcMat;
  const std = first as THREE.MeshStandardMaterial | undefined;

  if (isLens) {
    return new THREE.MeshStandardMaterial({
      color: new THREE.Color("#111615"),
      map: std?.map ?? null,
      normalMap: std?.normalMap ?? null,
      roughness: 0.14,
      metalness: 0.88,
      envMapIntensity: 1.45,
    });
  }

  return new THREE.MeshStandardMaterial({
    color: new THREE.Color("#252928"),
    map: std?.map ?? null,
    normalMap: std?.normalMap ?? null,
    roughnessMap: std?.roughnessMap ?? null,
    metalnessMap: std?.metalnessMap ?? null,
    roughness: 0.36,
    metalness: 0.58,
    envMapIntensity: 1.15,
  });
}

export function CctvCenterpiece({
  liteMode,
  controlsRef,
  resetNonce,
  onRotationTelemetry,
}: CctvCenterpieceProps) {
  const gltf = useGLTF("/models/cctv.glb");
  const rigRef = useRef<THREE.Group>(null);

  const isPointerOverRef = useRef(false);
  const isDraggingRef = useRef(false);
  const lastPointerRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const targetYawRef = useRef(DEFAULT_CCTV_YAW);
  const targetPitchRef = useRef(DEFAULT_CCTV_PITCH);

  const parts = useMemo<ExtractedCctvParts | null>(() => {
    let baseMesh: THREE.Mesh | null = null;
    let stemMesh: THREE.Mesh | null = null;
    let bodyMesh: THREE.Mesh | null = null;
    let lensMesh: THREE.Mesh | null = null;

    gltf.scene.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (!m.isMesh || !m.geometry) return;
      const gName = (m.geometry.name || m.name || "").toLowerCase();
      const oName = (m.name || "").toLowerCase();
      if (gName.includes("lens") || oName === "object_8") {
        lensMesh = m;
      } else if (gName.includes("stem") || oName === "object_10") {
        stemMesh = m;
      } else if (gName.includes("base") || oName === "object_12") {
        baseMesh = m;
      } else if (gName.includes("camera") || oName === "object_7") {
        bodyMesh = m;
      }
    });

    if (!bodyMesh || !lensMesh || !stemMesh || !baseMesh) {
      return null;
    }

    const found: THREE.Mesh[] = [baseMesh, stemMesh, bodyMesh, lensMesh];
    const totalBox = new THREE.Box3();
    for (const m of found) {
      m.geometry.computeBoundingBox();
      if (m.geometry.boundingBox) {
        totalBox.union(m.geometry.boundingBox);
      }
    }

    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    totalBox.getSize(size);
    totalBox.getCenter(center);

    const maxSpan = Math.max(size.x, size.y, size.z, 1);
    const unitScale = 1.88 / maxSpan;

    return {
      baseGeo: (baseMesh as THREE.Mesh).geometry,
      stemGeo: (stemMesh as THREE.Mesh).geometry,
      bodyGeo: (bodyMesh as THREE.Mesh).geometry,
      lensGeo: (lensMesh as THREE.Mesh).geometry,
      bodyMat: makeCharcoalMaterial((bodyMesh as THREE.Mesh).material, false),
      lensMat: makeCharcoalMaterial((lensMesh as THREE.Mesh).material, true),
      center,
      unitScale,
      boundsHalf: size.clone().multiplyScalar(unitScale * 0.5),
    };
  }, [gltf.scene]);

  const emitTelemetry = useCallback(
    (dragging: boolean) => {
      onRotationTelemetry?.(
        Math.round(THREE.MathUtils.radToDeg(targetYawRef.current)),
        Math.round(THREE.MathUtils.radToDeg(targetPitchRef.current)),
        dragging
      );
    },
    [onRotationTelemetry]
  );

  // External Reset View button resets CCTV rotation smoothly back to default
  useEffect(() => {
    targetYawRef.current = DEFAULT_CCTV_YAW;
    targetPitchRef.current = DEFAULT_CCTV_PITCH;
    emitTelemetry(false);
  }, [resetNonce, emitTelemetry]);

  useEffect(() => {
    if (rigRef.current) {
      rigRef.current.rotation.order = "YXZ";
      rigRef.current.rotation.set(DEFAULT_CCTV_PITCH, DEFAULT_CCTV_YAW, 0, "YXZ");
    }
    return () => {
      document.body.style.cursor = "auto";
    };
  }, []);

  // Global window pointermove / pointerup listeners while hold-dragging CCTV
  useEffect(() => {
    const handlePointerMove = (ev: PointerEvent) => {
      if (!isDraggingRef.current) return;
      const dx = ev.clientX - lastPointerRef.current.x;
      const dy = ev.clientY - lastPointerRef.current.y;
      lastPointerRef.current = { x: ev.clientX, y: ev.clientY };

      // Full 360° unbounded horizontal yaw + smooth vertical pitch inspection
      targetYawRef.current += dx * 0.011;
      targetPitchRef.current = THREE.MathUtils.clamp(
        targetPitchRef.current + dy * 0.009,
        -Math.PI * 0.47,
        Math.PI * 0.47
      );
    };

    const finishDrag = () => {
      if (!isDraggingRef.current) return;
      isDraggingRef.current = false;
      if (controlsRef.current) {
        controlsRef.current.enabled = true;
      }
      document.body.style.cursor = isPointerOverRef.current ? "grab" : "auto";
      emitTelemetry(false);
    };

    window.addEventListener("pointermove", handlePointerMove);
    window.addEventListener("pointerup", finishDrag);
    window.addEventListener("pointercancel", finishDrag);
    return () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", finishDrag);
      window.removeEventListener("pointercancel", finishDrag);
    };
  }, [controlsRef, emitTelemetry]);

  const handlePointerDown = useCallback(
    (e: ThreeEvent<PointerEvent>) => {
      e.stopPropagation();
      isDraggingRef.current = true;
      lastPointerRef.current = { x: e.clientX, y: e.clientY };
      if (controlsRef.current) {
        controlsRef.current.enabled = false;
      }
      document.body.style.cursor = "grabbing";
      emitTelemetry(true);
    },
    [controlsRef, emitTelemetry]
  );

  const handleDoubleClick = useCallback(
    (e: ThreeEvent<MouseEvent>) => {
      e.stopPropagation();
      targetYawRef.current = DEFAULT_CCTV_YAW;
      targetPitchRef.current = DEFAULT_CCTV_PITCH;
      emitTelemetry(false);
    },
    [emitTelemetry]
  );

  const handlePointerOver = useCallback((e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    isPointerOverRef.current = true;
    if (!isDraggingRef.current) {
      document.body.style.cursor = "grab";
    }
  }, []);

  const handlePointerOut = useCallback(() => {
    isPointerOverRef.current = false;
    if (!isDraggingRef.current) {
      document.body.style.cursor = "auto";
    }
  }, []);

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

  if (!parts) {
    return null;
  }

  const s = parts.unitScale;
  const c = parts.center;

  return (
    <>
      <group
        ref={rigRef}
        name="cctv-centerpiece"
        position={DEFAULT_CCTV_POS}
        onPointerDown={handlePointerDown}
        onDoubleClick={handleDoubleClick}
        onPointerOver={handlePointerOver}
        onPointerOut={handlePointerOut}
      >
        {/* Tight invisible hit-box around the CCTV body for effortless grab & 360° drag */}
        <mesh visible={false}>
          <boxGeometry
            args={[
              parts.boundsHalf.x * 2.15,
              parts.boundsHalf.y * 2.15,
              parts.boundsHalf.z * 2.1,
            ]}
          />
          <meshBasicMaterial transparent opacity={0} />
        </mesh>

        {/* Sub-mesh 1: Mounting Base */}
        <mesh
          geometry={parts.baseGeo}
          material={parts.bodyMat}
          scale={s}
          position={[-c.x * s, -c.y * s, -c.z * s]}
          castShadow={!liteMode}
          receiveShadow={!liteMode}
        />

        {/* Sub-mesh 2: Articulated Stem */}
        <mesh
          geometry={parts.stemGeo}
          material={parts.bodyMat}
          scale={s}
          position={[-c.x * s, -c.y * s, -c.z * s]}
          castShadow={!liteMode}
          receiveShadow={!liteMode}
        />

        {/* Sub-mesh 3: Main Camera Housing */}
        <mesh
          geometry={parts.bodyGeo}
          material={parts.bodyMat}
          scale={s}
          position={[-c.x * s, -c.y * s, -c.z * s]}
          castShadow={!liteMode}
          receiveShadow={!liteMode}
        >
          {/* Subtle emerald power indicator LED on housing side */}
          <mesh position={[7.58, 44.6, 36.5]}>
            <sphereGeometry args={[0.55, 16, 16]} />
            <meshStandardMaterial
              color="#10b981"
              emissive="#10b981"
              emissiveIntensity={1.25}
              roughness={0.2}
            />
          </mesh>
        </mesh>

        {/* Sub-mesh 4: Optical Lens Barrel */}
        <mesh
          geometry={parts.lensGeo}
          material={parts.lensMat}
          scale={s}
          position={[-c.x * s, -c.y * s, -c.z * s]}
          castShadow={!liteMode}
        />
      </group>

      {/* Soft contact shadow anchored directly onto the raised ceramic tile canteen floor */}
      <ContactShadows
        position={[DEFAULT_CCTV_POS[0], CANTEEN_FLOOR_Y + 0.004, DEFAULT_CCTV_POS[2]]}
        opacity={liteMode ? 0.3 : 0.44}
        scale={4.6}
        blur={2.4}
        far={2.6}
        resolution={liteMode ? 256 : 512}
        color="#1a1d1a"
      />
    </>
  );
}

useGLTF.preload("/models/cctv.glb");
