import { useMemo } from "react";
import * as THREE from "three";
import { Environment, useGLTF } from "@react-three/drei";
import { buildGroundedPrototype } from "./meshUtils";
import {
  CANTEEN_BACK_Z,
  CANTEEN_FLOOR_Y,
  CANTEEN_HALF_W,
  CanteenArchitecture,
  SIDEWALK_Y,
} from "./CanteenArchitecture";

interface CanteenEnvironmentProps {
  liteMode: boolean;
}

const PICNIC_TABLE_PLACEMENTS: Array<{
  pos: [number, number];
  rotY: number;
  hasBackpack?: "benchLeft" | "benchRight" | "top";
  hasTray?: boolean;
  hasFastFood?: boolean;
}> = [
  // Left dining aisle (clear central corridor for CCTV centerpiece)
  { pos: [-5.15, -4.65], rotY: 0, hasBackpack: "benchRight", hasTray: true },
  { pos: [-5.15, -1.25], rotY: 0, hasTray: true, hasFastFood: true },
  // Outer-left breeze-wall bay
  { pos: [-8.25, -0.45], rotY: 0, hasBackpack: "benchRight" },
  // Right dining aisle
  { pos: [5.15, -4.65], rotY: 0, hasFastFood: true, hasTray: true },
  { pos: [5.15, -1.25], rotY: 0, hasBackpack: "top", hasTray: true },
  // Outer-right breeze-wall bay
  { pos: [8.25, -0.45], rotY: 0, hasFastFood: true },
];

const PATIO_UMBRELLA_TABLES: Array<{
  pos: [number, number];
  rotY: number;
  hasTray?: boolean;
  hasFastFood?: boolean;
}> = [
  // Front semi-outdoor terrace edge overlooking the sidewalk & road
  { pos: [-5.55, 2.05], rotY: 0.35, hasTray: true },
  { pos: [5.55, 2.05], rotY: -0.45, hasFastFood: true },
];

const ROADSIDE_TREES: Array<{
  kind: "oak" | "maple";
  variant: number;
  pos: [number, number];
  scale: number;
  rotY: number;
}> = [
  // Near sidewalk campus trees flanking outside the canteen pavilion
  { kind: "oak", variant: 0, pos: [-12.6, 5.05], scale: 1.05, rotY: 0.5 },
  { kind: "maple", variant: 0, pos: [-18.2, 5.05], scale: 1.0, rotY: 1.7 },
  { kind: "oak", variant: 1, pos: [12.6, 5.05], scale: 1.06, rotY: -0.8 },
  { kind: "maple", variant: 2, pos: [18.4, 5.05], scale: 1.02, rotY: -1.4 },
  // Across the striped asphalt road along the far campus sidewalk
  { kind: "oak", variant: 2, pos: [-14.2, 16.05], scale: 1.12, rotY: 0.9 },
  { kind: "maple", variant: 1, pos: [-6.4, 16.05], scale: 1.04, rotY: 2.1 },
  { kind: "oak", variant: 0, pos: [1.2, 16.05], scale: 1.1, rotY: -0.4 },
  { kind: "maple", variant: 0, pos: [8.4, 16.05], scale: 1.05, rotY: 1.2 },
  { kind: "oak", variant: 1, pos: [15.4, 16.05], scale: 1.14, rotY: -1.9 },
];

function CanteenFurnishings({ liteMode }: { liteMode: boolean }) {
  // Food stalls & refrigerator
  const warungGltf = useGLTF("/models/warung_stall.glb");
  const foodStallGltf = useGLTF("/models/food_stall.glb");
  const streetStallGltf = useGLTF("/models/street_stall.glb");
  const thelaStallGltf = useGLTF("/models/thela_street_food_stall.glb");
  const fridgeGltf = useGLTF("/models/coca_cola_refrigerator.glb");

  // Sinks & trash bin
  const sinkShelfGltf = useGLTF("/models/wall_sink_with_shelf.glb");
  const modernSinkGltf = useGLTF("/models/modern_wall_sink.glb");
  const trashBinGltf = useGLTF("/models/trash_bin.glb");

  // Tables & CV detection props
  const picnicTableGltf = useGLTF("/models/picnic_table.glb");
  const beachTableGltf = useGLTF("/models/beach_table.glb");
  const backpackGltf = useGLTF("/models/backpack.glb");
  const trayGltf = useGLTF("/models/food_tray.glb");
  const fastFoodGltf = useGLTF("/models/fast_food.glb");

  // Roadside trees
  const oakGltf = useGLTF("/models/oak_trees.glb");
  const mapleGltf = useGLTF("/models/maple_trees.glb");

  const prototypes = useMemo(() => {
    const warungProto = buildGroundedPrototype(warungGltf.scene, {
      targetHeight: 2.52,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    // food_stall.glb was exported Z-up tilted on its back; preRotateX -90° stands it upright on y = 0
    const foodStallProto = buildGroundedPrototype(foodStallGltf.scene, {
      targetHeight: 2.34,
      preRotateX: -Math.PI / 2,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    const streetStallProto = buildGroundedPrototype(streetStallGltf.scene, {
      targetHeight: 2.48,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    const thelaStallProto = buildGroundedPrototype(thelaStallGltf.scene, {
      targetHeight: 2.26,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    const fridgeProto = buildGroundedPrototype(fridgeGltf.scene, {
      targetHeight: 2.08,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    // Wall sinks aligned so min.z = 0 presses flush against wall surface
    const sinkShelfProto = buildGroundedPrototype(sinkShelfGltf.scene, {
      targetHeight: 1.18,
      alignZ: "min",
      castShadow: !liteMode,
      receiveShadow: true,
    });

    const modernSinkProto = buildGroundedPrototype(modernSinkGltf.scene, {
      targetWidthX: 0.92,
      alignZ: "min",
      castShadow: !liteMode,
      receiveShadow: true,
    });

    const trashBinProto = buildGroundedPrototype(trashBinGltf.scene, {
      targetHeight: 0.86,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    const picnicTableProto = buildGroundedPrototype(picnicTableGltf.scene, {
      targetHeight: 0.8,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    // beach_table.glb includes a parasol canopy (top = 21.08, tabletop = 6.37 -> ratio 0.3016)
    const beachTableProto = buildGroundedPrototype(beachTableGltf.scene, {
      targetHeight: 2.48,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    const backpackProto = buildGroundedPrototype(backpackGltf.scene, {
      targetHeight: 0.45,
      ignoreRootRotation: true,
      castShadow: !liteMode,
      receiveShadow: true,
    });

    const trayProto = buildGroundedPrototype(trayGltf.scene, {
      targetMaxSpan: 0.48,
      ignoreRootRotation: true,
      castShadow: false,
      receiveShadow: true,
    });

    const fastFoodProto = buildGroundedPrototype(fastFoodGltf.scene, {
      targetMaxSpan: 0.36,
      castShadow: false,
      receiveShadow: true,
    });

    // Realistic Maple tree variants (~5.8m street canopy)
    const mapleVariants: THREE.Group[] = [];
    const mapleRoot =
      mapleGltf.scene.getObjectByName("GLTF_SceneRootNode") ?? mapleGltf.scene;
    if (mapleRoot.children.length >= 6) {
      for (let i = 0; i < 6; i += 2) {
        const pair = new THREE.Group();
        pair.add(mapleRoot.children[i].clone(true));
        pair.add(mapleRoot.children[i + 1].clone(true));
        mapleVariants.push(
          buildGroundedPrototype(pair, {
            targetHeight: 5.8,
            castShadow: false,
            receiveShadow: false,
          }).group
        );
      }
    } else {
      mapleVariants.push(
        buildGroundedPrototype(mapleGltf.scene, {
          targetHeight: 5.8,
          castShadow: false,
          receiveShadow: false,
        }).group
      );
    }

    // Realistic Oak tree variants (~6.1m street canopy)
    const oakVariants: THREE.Group[] = [];
    const oakRoot = oakGltf.scene.getObjectByName("RootNode") ?? oakGltf.scene;
    if (oakRoot.children.length >= 2) {
      for (const child of oakRoot.children.slice(0, 3)) {
        oakVariants.push(
          buildGroundedPrototype(child, {
            targetHeight: 6.1,
            castShadow: false,
            receiveShadow: false,
          }).group
        );
      }
    } else {
      oakVariants.push(
        buildGroundedPrototype(oakGltf.scene, {
          targetHeight: 6.1,
          castShadow: false,
          receiveShadow: false,
        }).group
      );
    }

    return {
      warungProto,
      foodStallProto,
      streetStallProto,
      thelaStallProto,
      fridgeProto,
      sinkShelfProto,
      modernSinkProto,
      trashBinProto,
      picnicTableProto,
      beachTableProto,
      backpackProto,
      trayProto,
      fastFoodProto,
      mapleVariants,
      oakVariants,
    };
  }, [
    warungGltf.scene,
    foodStallGltf.scene,
    streetStallGltf.scene,
    thelaStallGltf.scene,
    fridgeGltf.scene,
    sinkShelfGltf.scene,
    modernSinkGltf.scene,
    trashBinGltf.scene,
    picnicTableGltf.scene,
    beachTableGltf.scene,
    backpackGltf.scene,
    trayGltf.scene,
    fastFoodGltf.scene,
    mapleGltf.scene,
    oakGltf.scene,
    liteMode,
  ]);

  const assembled = useMemo(() => {
    const root = new THREE.Group();
    const stallRowZ = CANTEEN_BACK_Z + 1.95; // -8.65m, leaving rear wall clearance

    // ---------- 1. FOUR FOOD STALLS & COCA-COLA REFRIGERATOR ----------
    const warung = prototypes.warungProto.group.clone(true);
    warung.position.set(-7.85, CANTEEN_FLOOR_Y, stallRowZ);
    warung.rotation.y = 0;
    root.add(warung);

    // Red Coca-Cola Refrigerator positioned prominently right beside the Warung stall (+Z glass door facing dining hall)
    const fridge = prototypes.fridgeProto.group.clone(true);
    fridge.position.set(-5.55, CANTEEN_FLOOR_Y, CANTEEN_BACK_Z + 1.28);
    fridge.rotation.y = 0.08;
    root.add(fridge);

    const foodStall = prototypes.foodStallProto.group.clone(true);
    foodStall.position.set(-2.45, CANTEEN_FLOOR_Y, stallRowZ - 0.05);
    foodStall.rotation.y = 0;
    root.add(foodStall);

    // street_stall.glb has its long serving counter facing +X, so rotY = -Math.PI / 2 faces +Z
    const streetStall = prototypes.streetStallProto.group.clone(true);
    streetStall.position.set(2.85, CANTEEN_FLOOR_Y, stallRowZ + 0.05);
    streetStall.rotation.y = -Math.PI / 2;
    root.add(streetStall);

    const thelaStall = prototypes.thelaStallProto.group.clone(true);
    thelaStall.position.set(7.45, CANTEEN_FLOOR_Y, stallRowZ + 0.1);
    thelaStall.rotation.y = 0;
    root.add(thelaStall);

    // ---------- 2. HAND-WASHING STATION ON LEFT WALL + TRASH BINS ----------
    const leftWallInnerX = -CANTEEN_HALF_W + 0.27; // flush with ceramic backsplash face

    const sinkWithShelf = prototypes.sinkShelfProto.group.clone(true);
    sinkWithShelf.position.set(leftWallInnerX, CANTEEN_FLOOR_Y, -4.95);
    sinkWithShelf.rotation.y = Math.PI / 2;
    root.add(sinkWithShelf);

    const modernSink = prototypes.modernSinkProto.group.clone(true);
    modernSink.position.set(leftWallInnerX, CANTEEN_FLOOR_Y + 0.74, -3.72);
    modernSink.rotation.y = Math.PI / 2;
    root.add(modernSink);

    // Chrome drain pipe under wall-mounted modern_wall_sink so plumbing connects realistically
    const pipeMat = new THREE.MeshStandardMaterial({
      color: "#b8bec2",
      roughness: 0.25,
      metalness: 0.85,
    });
    const drainPipe = new THREE.Mesh(
      new THREE.CylinderGeometry(0.022, 0.022, 0.56, 12),
      pipeMat
    );
    drainPipe.position.set(leftWallInnerX + 0.18, CANTEEN_FLOOR_Y + 0.46, -3.72);
    root.add(drainPipe);

    // Trash Bin #1 right beside hand-washing station
    const binWash = prototypes.trashBinProto.group.clone(true);
    binWash.position.set(-9.92, CANTEEN_FLOOR_Y, -2.75);
    binWash.rotation.y = Math.PI / 2;
    root.add(binWash);

    // Trash Bin #2 at front-right terrace pillar
    const binFrontRight = prototypes.trashBinProto.group.clone(true);
    binFrontRight.position.set(9.85, CANTEEN_FLOOR_Y, 2.8);
    binFrontRight.rotation.y = -Math.PI * 0.72;
    root.add(binFrontRight);

    // Trash Bin #3 near back-right food stall pillar
    const binBackRight = prototypes.trashBinProto.group.clone(true);
    binBackRight.position.set(9.88, CANTEEN_FLOOR_Y, -6.15);
    binBackRight.rotation.y = -Math.PI / 2;
    root.add(binBackRight);

    // ---------- 3. DINING TABLES & DETECTION PROPS (BELONGING & TABLEWARE) ----------
    const picnicTopY = prototypes.picnicTableProto.size.y;
    const picnicBenchY = picnicTopY * 0.54;
    const picnicBenchOffsetX = prototypes.picnicTableProto.size.x * 0.35;

    for (const item of PICNIC_TABLE_PLACEMENTS) {
      const unit = new THREE.Group();
      unit.position.set(item.pos[0], CANTEEN_FLOOR_Y, item.pos[1]);
      unit.rotation.y = item.rotY;
      unit.add(prototypes.picnicTableProto.group.clone(true));

      if (item.hasBackpack === "benchRight") {
        const bp = prototypes.backpackProto.group.clone(true);
        bp.position.set(picnicBenchOffsetX, picnicBenchY, 0.15);
        bp.rotation.y = Math.PI - 0.5;
        unit.add(bp);
      } else if (item.hasBackpack === "benchLeft") {
        const bp = prototypes.backpackProto.group.clone(true);
        bp.position.set(-picnicBenchOffsetX, picnicBenchY, -0.15);
        bp.rotation.y = Math.PI + 0.55;
        unit.add(bp);
      } else if (item.hasBackpack === "top") {
        const bp = prototypes.backpackProto.group.clone(true);
        bp.position.set(-0.08, picnicTopY, 0.18);
        bp.rotation.y = Math.PI - 0.3;
        unit.add(bp);
      }

      if (item.hasTray) {
        const tray = prototypes.trayProto.group.clone(true);
        tray.position.set(0.06, picnicTopY + 0.003, -0.26);
        tray.rotation.y = 0.16;
        unit.add(tray);
      }

      if (item.hasFastFood) {
        const food = prototypes.fastFoodProto.group.clone(true);
        food.position.set(-0.06, picnicTopY + 0.005, 0.24);
        food.rotation.y = -0.35;
        unit.add(food);
      }

      root.add(unit);
    }

    // Front terrace umbrella patio tables (tabletop surface is at 30.16% of total parasol height)
    const beachTableSurfaceY = prototypes.beachTableProto.size.y * 0.3016;
    for (const pItem of PATIO_UMBRELLA_TABLES) {
      const unit = new THREE.Group();
      unit.position.set(pItem.pos[0], CANTEEN_FLOOR_Y, pItem.pos[1]);
      unit.rotation.y = pItem.rotY;
      unit.add(prototypes.beachTableProto.group.clone(true));

      if (pItem.hasTray) {
        const tray = prototypes.trayProto.group.clone(true);
        tray.position.set(0.18, beachTableSurfaceY + 0.004, 0.12);
        tray.rotation.y = 0.4;
        unit.add(tray);
      }
      if (pItem.hasFastFood) {
        const food = prototypes.fastFoodProto.group.clone(true);
        food.position.set(-0.18, beachTableSurfaceY + 0.005, 0.14);
        food.rotation.y = -0.25;
        unit.add(food);
      }

      root.add(unit);
    }

    // ---------- 4. ROADSIDE TREES IN SIDEWALK TREE PITS ----------
    const pitBorderMat = new THREE.MeshStandardMaterial({
      color: "#8e887e",
      roughness: 0.88,
    });
    const soilMat = new THREE.MeshStandardMaterial({
      color: "#4d4033",
      roughness: 0.96,
    });

    const activeTrees = liteMode ? ROADSIDE_TREES.slice(0, 5) : ROADSIDE_TREES;
    for (const tSpec of activeTrees) {
      const pool =
        tSpec.kind === "oak"
          ? prototypes.oakVariants
          : prototypes.mapleVariants;
      const src = pool[tSpec.variant % pool.length];
      if (!src) continue;

      const treeWrap = new THREE.Group();
      treeWrap.position.set(tSpec.pos[0], SIDEWALK_Y, tSpec.pos[1]);

      // Recessed sidewalk tree-pit planter frame
      const border = new THREE.Mesh(
        new THREE.BoxGeometry(1.35, 0.05, 1.35),
        pitBorderMat
      );
      border.position.y = 0.025;
      border.receiveShadow = true;
      treeWrap.add(border);

      const soil = new THREE.Mesh(
        new THREE.BoxGeometry(1.12, 0.06, 1.12),
        soilMat
      );
      soil.position.y = 0.028;
      treeWrap.add(soil);

      const treeClone = src.clone(true);
      treeClone.rotation.y = tSpec.rotY;
      treeClone.scale.setScalar(tSpec.scale);
      treeWrap.add(treeClone);

      root.add(treeWrap);
    }

    return root;
  }, [prototypes, liteMode]);

  return <primitive object={assembled} />;
}

export function CanteenEnvironment({ liteMode }: CanteenEnvironmentProps) {
  return (
    <>
      {/* Warm late-afternoon campus sky & subtle distant haze so canteen interior stays sharp */}
      <color attach="background" args={["#e4dfd3"]} />
      <fogExp2 attach="fog" args={["#e2ddd1", 0.0065]} />

      {/* Realistic outdoor HDRI reflections */}
      <Environment
        files="/hdr/rooitou_park_4k.hdr"
        environmentIntensity={0.78}
      />

      {/* Warm afternoon directional sunlight entering from the front-right street side */}
      <hemisphereLight args={["#f7f1e3", "#6a6458", 0.62]} />
      <directionalLight
        position={[16, 21, 18]}
        intensity={2.4}
        color="#ffefd1"
        castShadow={!liteMode}
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-near={1}
        shadow-camera-far={65}
        shadow-camera-left={-22}
        shadow-camera-right={22}
        shadow-camera-top={22}
        shadow-camera-bottom={-22}
        shadow-bias={-0.0004}
      />

      <CanteenArchitecture liteMode={liteMode} />
      <CanteenFurnishings liteMode={liteMode} />
    </>
  );
}

useGLTF.preload("/models/warung_stall.glb");
useGLTF.preload("/models/food_stall.glb");
useGLTF.preload("/models/street_stall.glb");
useGLTF.preload("/models/thela_street_food_stall.glb");
useGLTF.preload("/models/coca_cola_refrigerator.glb");
useGLTF.preload("/models/wall_sink_with_shelf.glb");
useGLTF.preload("/models/modern_wall_sink.glb");
useGLTF.preload("/models/trash_bin.glb");
useGLTF.preload("/models/picnic_table.glb");
useGLTF.preload("/models/beach_table.glb");
useGLTF.preload("/models/backpack.glb");
useGLTF.preload("/models/food_tray.glb");
useGLTF.preload("/models/fast_food.glb");
useGLTF.preload("/models/oak_trees.glb");
useGLTF.preload("/models/maple_trees.glb");
