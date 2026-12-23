import { useMemo } from "react";
import * as THREE from "three";
import { useThree } from "@react-three/fiber";
import { useTexture } from "@react-three/drei";

export const ROAD_Y = 0.0;
export const SIDEWALK_Y = 0.14;
export const CANTEEN_FLOOR_Y = 0.26;
export const CANTEEN_HALF_W = 10.6; // X in [-10.6, +10.6] -> 21.2m wide
export const CANTEEN_BACK_Z = -10.6;
export const CANTEEN_FRONT_Z = 3.6; // 14.2m deep canteen hall

interface PbrTextureTriplet {
  map: THREE.Texture;
  normalMap: THREE.Texture;
  armMap: THREE.Texture;
}

function cloneRepeatedTriplet(
  base: PbrTextureTriplet,
  repeatX: number,
  repeatY: number,
  anisotropy: number
): PbrTextureTriplet {
  const cloneOne = (src: THREE.Texture, isColor: boolean) => {
    const t = src.clone();
    t.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(repeatX, repeatY);
    t.anisotropy = anisotropy;
    t.needsUpdate = true;
    return t;
  };
  return {
    map: cloneOne(base.map, true),
    normalMap: cloneOne(base.normalMap, false),
    armMap: cloneOne(base.armMap, false),
  };
}

/**
 * Helper computes roof underside height at any Z coordinate along the gentle monopitch canopy.
 * Rises from y = 4.28m at the rear wall (z = -10.8) to y = 4.86m at the front overhang (z = +4.4).
 */
export function getRoofHeightAtZ(z: number): number {
  const t = THREE.MathUtils.clamp((z - -10.8) / (4.4 - -10.8), 0, 1);
  return 4.28 + t * 0.58;
}

const PENDANT_POSITIONS: Array<[number, number]> = [
  [-5.1, -5.4],
  [-5.1, -0.9],
  [5.1, -5.4],
  [5.1, -0.9],
  [-3.1, -7.2],
  [3.1, -7.2],
];

const COLUMN_COORDS: Array<[number, number]> = [
  // Left structural colonnade
  [-10.42, -10.42],
  [-10.42, -5.8],
  [-10.42, -1.2],
  [-10.42, 3.45],
  // Right structural colonnade
  [10.42, -10.42],
  [10.42, -5.8],
  [10.42, -1.2],
  [10.42, 3.45],
  // Rear intermediate columns
  [-5.4, -10.42],
  [5.4, -10.42],
  // Front facade outer-bay columns (leaving central 10.8m span wide open!)
  [-5.4, 3.45],
  [5.4, 3.45],
];

export function CanteenArchitecture({ liteMode }: { liteMode: boolean }) {
  const { gl } = useThree();
  const maxAniso = useMemo(
    () => Math.min(8, gl.capabilities.getMaxAnisotropy()),
    [gl]
  );

  const rawTiles = useTexture({
    map: "/textures/tiles/interior_tiles_diff_2k.jpg",
    normalMap: "/textures/tiles/interior_tiles_nor_gl_2k.jpg",
    armMap: "/textures/tiles/interior_tiles_arm_2k.jpg",
  });

  const rawWall = useTexture({
    map: "/textures/wall/plastered_wall_02_diff_2k.jpg",
    normalMap: "/textures/wall/plastered_wall_02_nor_gl_2k.jpg",
    armMap: "/textures/wall/plastered_wall_02_arm_2k.jpg",
  });

  const rawAsphalt = useTexture({
    map: "/textures/asphalt/asphalt_03_diff_2k.jpg",
    normalMap: "/textures/asphalt/asphalt_03_nor_gl_2k.jpg",
    armMap: "/textures/asphalt/asphalt_03_arm_2k.jpg",
  });

  const texSets = useMemo(() => {
    return {
      floorTiles: cloneRepeatedTriplet(rawTiles, 14, 9.5, maxAniso),
      backsplashTiles: cloneRepeatedTriplet(rawTiles, 3.2, 1.8, maxAniso),
      rearWall: cloneRepeatedTriplet(rawWall, 8.5, 1.7, maxAniso),
      sideRearWall: cloneRepeatedTriplet(rawWall, 3.4, 1.7, maxAniso),
      parapetWall: cloneRepeatedTriplet(rawWall, 2.8, 0.55, maxAniso),
      sidewalk: cloneRepeatedTriplet(rawWall, 26, 2.1, maxAniso),
      curb: cloneRepeatedTriplet(rawWall, 36, 0.35, maxAniso),
      asphaltRoad: cloneRepeatedTriplet(rawAsphalt, 28, 4.8, maxAniso),
    };
  }, [rawTiles, rawWall, rawAsphalt, maxAniso]);

  const materials = useMemo(() => {
    const steelDark = new THREE.MeshStandardMaterial({
      color: "#25292a",
      roughness: 0.42,
      metalness: 0.72,
    });
    const steelTruss = new THREE.MeshStandardMaterial({
      color: "#333839",
      roughness: 0.48,
      metalness: 0.65,
    });
    const roofSoffit = new THREE.MeshStandardMaterial({
      color: "#ded8cc",
      roughness: 0.76,
      metalness: 0.12,
    });
    const roofTop = new THREE.MeshStandardMaterial({
      color: "#4a5152",
      roughness: 0.58,
      metalness: 0.42,
    });
    const concreteTrim = new THREE.MeshStandardMaterial({
      color: "#9a958b",
      roughness: 0.85,
      metalness: 0.05,
    });
    const roadPaintWhite = new THREE.MeshStandardMaterial({
      color: "#f2efe6",
      roughness: 0.72,
      metalness: 0.02,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const lampShade = new THREE.MeshStandardMaterial({
      color: "#1f2322",
      roughness: 0.36,
      metalness: 0.68,
      side: THREE.DoubleSide,
    });
    const lampBulb = new THREE.MeshStandardMaterial({
      color: "#fff4dc",
      emissive: "#ffbe6b",
      emissiveIntensity: 2.8,
      roughness: 0.15,
    });
    return {
      steelDark,
      steelTruss,
      roofSoffit,
      roofTop,
      concreteTrim,
      roadPaintWhite,
      lampShade,
      lampBulb,
    };
  }, []);

  // Roof slope angle & center coordinates
  const roofBackZ = -10.9;
  const roofFrontZ = 4.45;
  const roofDepth = roofFrontZ - roofBackZ; // 15.35m
  const roofCenterZ = (roofBackZ + roofFrontZ) * 0.5; // -3.225
  const roofBackY = getRoofHeightAtZ(roofBackZ);
  const roofFrontY = getRoofHeightAtZ(roofFrontZ);
  const roofCenterY = (roofBackY + roofFrontY) * 0.5;
  const roofPitchRad = Math.atan2(roofFrontY - roofBackY, roofDepth); // ~ +2.16 deg upward toward front

  // Dashed centerline road segments
  const dashXPositions = useMemo(() => {
    const arr: number[] = [];
    for (let x = -42; x <= 42; x += 3.6) {
      arr.push(x);
    }
    return arr;
  }, []);

  // Curb expansion-joint grooves along the sidewalk edge
  const curbJointXPositions = useMemo(() => {
    const arr: number[] = [];
    for (let x = -32; x <= 32; x += 1.2) {
      arr.push(x);
    }
    return arr;
  }, []);

  const floorWidth = CANTEEN_HALF_W * 2; // 21.2m
  const floorDepth = CANTEEN_FRONT_Z - CANTEEN_BACK_Z; // 14.2m
  const floorCenterZ = (CANTEEN_BACK_Z + CANTEEN_FRONT_Z) * 0.5; // -3.5m

  return (
    <group name="canteen-architecture">
      {/* Surrounding campus earth/paving base plane so 360° orbit never sees empty void */}
      <mesh
        rotation={[-Math.PI / 2, 0, 0]}
        position={[0, -0.02, -2]}
        receiveShadow
      >
        <planeGeometry args={[150, 150]} />
        <meshStandardMaterial color="#b9b3a6" roughness={0.95} metalness={0} />
      </mesh>

      {/* ================= 1. CANTEEN RAISED TILED FLOOR ================= */}
      <mesh
        position={[0, CANTEEN_FLOOR_Y * 0.5, floorCenterZ]}
        receiveShadow
      >
        <boxGeometry args={[floorWidth, CANTEEN_FLOOR_Y, floorDepth]} />
        <meshStandardMaterial
          map={texSets.floorTiles.map}
          normalMap={texSets.floorTiles.normalMap}
          normalScale={new THREE.Vector2(0.65, 0.65)}
          roughnessMap={texSets.floorTiles.armMap}
          aoMap={texSets.floorTiles.armMap}
          aoMapIntensity={0.65}
          roughness={0.58}
          metalness={0.04}
          color="#ebe6dc"
        />
      </mesh>

      {/* Front terrace step anti-slip nosing trim */}
      <mesh
        position={[0, CANTEEN_FLOOR_Y - 0.015, CANTEEN_FRONT_Z + 0.02]}
        material={materials.steelDark}
        receiveShadow
      >
        <boxGeometry args={[floorWidth + 0.06, 0.04, 0.08]} />
      </mesh>

      {/* ================= 2. PLASTERED BACK & SEMI-OUTDOOR SIDE WALLS ================= */}
      {/* Full Rear Wall (z = -10.58) */}
      <mesh
        position={[0, CANTEEN_FLOOR_Y + 2.02, CANTEEN_BACK_Z + 0.12]}
        castShadow={!liteMode}
        receiveShadow
      >
        <boxGeometry args={[floorWidth, 4.04, 0.24]} />
        <meshStandardMaterial
          map={texSets.rearWall.map}
          normalMap={texSets.rearWall.normalMap}
          normalScale={new THREE.Vector2(0.75, 0.75)}
          roughnessMap={texSets.rearWall.armMap}
          aoMap={texSets.rearWall.armMap}
          roughness={0.88}
          color="#e5dfd3"
        />
      </mesh>

      {/* Left & Right Rear Wing Walls (enclosing stalls & washbasin zone: Z in [-10.6, -2.5]) */}
      {([-1, 1] as const).map((side) => (
        <group key={`wing-${side}`}>
          <mesh
            position={[
              side * (CANTEEN_HALF_W - 0.12),
              CANTEEN_FLOOR_Y + 2.02,
              -6.55,
            ]}
            castShadow={!liteMode}
            receiveShadow
          >
            <boxGeometry args={[0.24, 4.04, 8.1]} />
            <meshStandardMaterial
              map={texSets.sideRearWall.map}
              normalMap={texSets.sideRearWall.normalMap}
              normalScale={new THREE.Vector2(0.75, 0.75)}
              roughnessMap={texSets.sideRearWall.armMap}
              aoMap={texSets.sideRearWall.armMap}
              roughness={0.88}
              color="#e3ddd1"
            />
          </mesh>

          {/* Semi-outdoor front dining breeze parapet half-wall (Z in [-2.5, +3.5], height 1.05m) */}
          <mesh
            position={[
              side * (CANTEEN_HALF_W - 0.12),
              CANTEEN_FLOOR_Y + 0.525,
              0.5,
            ]}
            castShadow={!liteMode}
            receiveShadow
          >
            <boxGeometry args={[0.22, 1.05, 6.0]} />
            <meshStandardMaterial
              map={texSets.parapetWall.map}
              normalMap={texSets.parapetWall.normalMap}
              roughnessMap={texSets.parapetWall.armMap}
              roughness={0.86}
              color="#dfd9cd"
            />
          </mesh>

          {/* Parapet concrete coping cap */}
          <mesh
            position={[
              side * (CANTEEN_HALF_W - 0.12),
              CANTEEN_FLOOR_Y + 1.08,
              0.5,
            ]}
            material={materials.concreteTrim}
            castShadow={!liteMode}
            receiveShadow
          >
            <boxGeometry args={[0.28, 0.06, 6.06]} />
          </mesh>
        </group>
      ))}

      {/* Ceramic Tile Backsplash Panel on Left Wall behind Hand-Washing Station */}
      <mesh
        position={[-CANTEEN_HALF_W + 0.255, CANTEEN_FLOOR_Y + 0.96, -4.35]}
        receiveShadow
      >
        <boxGeometry args={[0.03, 1.65, 2.95]} />
        <meshStandardMaterial
          map={texSets.backsplashTiles.map}
          normalMap={texSets.backsplashTiles.normalMap}
          roughnessMap={texSets.backsplashTiles.armMap}
          roughness={0.35}
          metalness={0.05}
          color="#f0ece3"
        />
      </mesh>

      {/* ================= 3. COLUMNS, SLOPED ROOF CANOPY & LIGHT-STEEL TRUSSES ================= */}
      {COLUMN_COORDS.map(([cx, cz], idx) => {
        const topY = getRoofHeightAtZ(cz);
        const steelH = topY - (CANTEEN_FLOOR_Y + 1.05);
        return (
          <group key={`col-${idx}`} position={[cx, 0, cz]}>
            {/* Concrete column pedestal plinth */}
            <mesh
              position={[0, CANTEEN_FLOOR_Y + 0.525, 0]}
              material={materials.concreteTrim}
              castShadow={!liteMode}
              receiveShadow
            >
              <boxGeometry args={[0.36, 1.05, 0.36]} />
            </mesh>
            {/* Structural steel column */}
            <mesh
              position={[0, CANTEEN_FLOOR_Y + 1.05 + steelH * 0.5, 0]}
              material={materials.steelDark}
              castShadow={!liteMode}
              receiveShadow
            >
              <boxGeometry args={[0.2, steelH, 0.2]} />
            </mesh>
          </group>
        );
      })}

      {/* Sloped Canopy Roof Group */}
      <group
        position={[0, roofCenterY, roofCenterZ]}
        rotation={[-roofPitchRad, 0, 0]}
      >
        {/* Insulated underside soffit deck */}
        <mesh
          position={[0, 0.04, 0]}
          material={materials.roofSoffit}
          receiveShadow
        >
          <boxGeometry args={[floorWidth + 1.1, 0.06, roofDepth]} />
        </mesh>
        {/* Exterior metal roof sheet */}
        <mesh
          position={[0, 0.1, 0]}
          material={materials.roofTop}
          castShadow={!liteMode}
          receiveShadow
        >
          <boxGeometry args={[floorWidth + 1.2, 0.06, roofDepth + 0.12]} />
        </mesh>
        {/* Perimeter steel fascia trim */}
        <mesh
          position={[0, 0.05, roofDepth * 0.5]}
          material={materials.steelDark}
        >
          <boxGeometry args={[floorWidth + 1.24, 0.18, 0.1]} />
        </mesh>

        {/* Longitudinal steel rafters (Rangka Baja Ringan) */}
        {[-10.42, -5.4, -1.8, 1.8, 5.4, 10.42].map((rx) => (
          <mesh
            key={`rafter-${rx}`}
            position={[rx, -0.08, 0]}
            material={materials.steelTruss}
            castShadow={!liteMode}
          >
            <boxGeometry args={[0.12, 0.18, roofDepth - 0.15]} />
          </mesh>
        ))}

        {/* Transverse steel purlins */}
        {[-7.2, -4.8, -2.4, 0.0, 2.4, 4.8, 7.2].map((pz) => (
          <mesh
            key={`purlin-${pz}`}
            position={[0, -0.04, pz]}
            material={materials.steelTruss}
          >
            <boxGeometry args={[floorWidth + 0.9, 0.09, 0.08]} />
          </mesh>
        ))}
      </group>

      {/* ================= 4. WARM INDUSTRIAL PENDANT LAMPS ================= */}
      {PENDANT_POSITIONS.map(([lx, lz], idx) => {
        const ceilingY = getRoofHeightAtZ(lz) - 0.06;
        const shadeY = 3.52;
        const rodLen = ceilingY - shadeY;
        return (
          <group key={`lamp-${idx}`} position={[lx, 0, lz]}>
            {/* Suspension conduit rod */}
            <mesh
              position={[0, shadeY + rodLen * 0.5, 0]}
              material={materials.steelDark}
            >
              <cylinderGeometry args={[0.014, 0.014, rodLen, 8]} />
            </mesh>
            {/* Industrial dome shade */}
            <mesh
              position={[0, shadeY, 0]}
              material={materials.lampShade}
              castShadow={!liteMode}
            >
              <coneGeometry args={[0.28, 0.22, 24, 1, true]} />
            </mesh>
            {/* Top cap */}
            <mesh position={[0, shadeY + 0.12, 0]} material={materials.steelDark}>
              <cylinderGeometry args={[0.05, 0.07, 0.06, 12]} />
            </mesh>
            {/* Warm glowing bulb */}
            <mesh position={[0, shadeY - 0.06, 0]} material={materials.lampBulb}>
              <sphereGeometry args={[0.065, 14, 14]} />
            </mesh>
          </group>
        );
      })}

      {/* Warm indoor point lights (pooled cleanly for high GPU FPS) */}
      <pointLight
        position={[-4.8, 3.28, -3.5]}
        color="#ffd394"
        intensity={liteMode ? 5.5 : 8.5}
        distance={14}
        decay={1.8}
      />
      <pointLight
        position={[4.8, 3.28, -3.5]}
        color="#ffd394"
        intensity={liteMode ? 5.5 : 8.5}
        distance={14}
        decay={1.8}
      />
      <pointLight
        position={[0, 3.35, -7.4]}
        color="#ffcf8a"
        intensity={liteMode ? 6.0 : 9.5}
        distance={15}
        decay={1.8}
      />

      {/* ================= 5. FRONT SIDEWALK, CONCRETE CURBS & STRIPED ASPHALT ROAD ================= */}
      {/* Near Sidewalk in front of canteen (Z in [+3.6, +6.42]) */}
      <mesh position={[0, SIDEWALK_Y * 0.5, 5.01]} receiveShadow>
        <boxGeometry args={[76, SIDEWALK_Y, 2.82]} />
        <meshStandardMaterial
          map={texSets.sidewalk.map}
          normalMap={texSets.sidewalk.normalMap}
          roughnessMap={texSets.sidewalk.armMap}
          aoMap={texSets.sidewalk.armMap}
          roughness={0.88}
          color="#d5cfc3"
        />
      </mesh>

      {/* Near Concrete Kerbstone (Kanstin Beton at z = +6.48) */}
      <mesh
        position={[0, 0.085, 6.48]}
        castShadow={!liteMode}
        receiveShadow
      >
        <boxGeometry args={[76, 0.17, 0.18]} />
        <meshStandardMaterial
          map={texSets.curb.map}
          normalMap={texSets.curb.normalMap}
          roughnessMap={texSets.curb.armMap}
          roughness={0.82}
          color="#c4beb2"
        />
      </mesh>

      {/* Far Concrete Kerbstone (across the road at z = +14.52) */}
      <mesh
        position={[0, 0.085, 14.52]}
        castShadow={!liteMode}
        receiveShadow
      >
        <boxGeometry args={[76, 0.17, 0.18]} />
        <meshStandardMaterial
          map={texSets.curb.map}
          normalMap={texSets.curb.normalMap}
          roughnessMap={texSets.curb.armMap}
          roughness={0.82}
          color="#c4beb2"
        />
      </mesh>

      {/* Precast Curb Expansion Joints for realistic kanstin detail */}
      {curbJointXPositions.map((jx) => (
        <mesh
          key={`curb-joint-${jx}`}
          position={[jx, 0.088, 6.48]}
          material={materials.steelDark}
        >
          <boxGeometry args={[0.02, 0.174, 0.186]} />
        </mesh>
      ))}

      {/* Far Sidewalk across the street (Z in [+14.58, +17.5]) */}
      <mesh position={[0, SIDEWALK_Y * 0.5, 16.04]} receiveShadow>
        <boxGeometry args={[76, SIDEWALK_Y, 2.92]} />
        <meshStandardMaterial
          map={texSets.sidewalk.map}
          normalMap={texSets.sidewalk.normalMap}
          roughnessMap={texSets.sidewalk.armMap}
          roughness={0.88}
          color="#d2ccc0"
        />
      </mesh>

      {/* Two-Lane Asphalt Campus Road (Z in [+6.56, +14.44], y = 0.00m) */}
      <mesh
        rotation={[-Math.PI / 2, 0, 0]}
        position={[0, ROAD_Y, 10.5]}
        receiveShadow
      >
        <planeGeometry args={[76, 7.9]} />
        <meshStandardMaterial
          map={texSets.asphaltRoad.map}
          normalMap={texSets.asphaltRoad.normalMap}
          normalScale={new THREE.Vector2(0.9, 0.9)}
          roughnessMap={texSets.asphaltRoad.armMap}
          aoMap={texSets.asphaltRoad.armMap}
          aoMapIntensity={0.8}
          roughness={0.86}
          metalness={0.03}
          color="#555759"
        />
      </mesh>

      {/* Continuous White Road Edge Markings */}
      <mesh
        rotation={[-Math.PI / 2, 0, 0]}
        position={[0, ROAD_Y + 0.004, 6.92]}
        material={materials.roadPaintWhite}
        receiveShadow
      >
        <planeGeometry args={[74, 0.13]} />
      </mesh>
      <mesh
        rotation={[-Math.PI / 2, 0, 0]}
        position={[0, ROAD_Y + 0.004, 14.08]}
        material={materials.roadPaintWhite}
        receiveShadow
      >
        <planeGeometry args={[74, 0.13]} />
      </mesh>

      {/* Dashed White Center Lane Divider (z = +10.50) */}
      {dashXPositions.map((dx) => (
        <mesh
          key={`dash-${dx}`}
          rotation={[-Math.PI / 2, 0, 0]}
          position={[dx, ROAD_Y + 0.004, 10.5]}
          material={materials.roadPaintWhite}
          receiveShadow
        >
          <planeGeometry args={[1.85, 0.14]} />
        </mesh>
      ))}
    </group>
  );
}
