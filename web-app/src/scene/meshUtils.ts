import * as THREE from "three";

export interface NormalizedPrototype {
  group: THREE.Group;
  size: THREE.Vector3;
}

/**
 * Extracts all Mesh drawables under `sourceRoot`, optionally applies pre-rotations
 * (e.g. fixing Z-up exports before measuring bounds), computes exact vertex-level Box3,
 * aligns bottom (min Y) to y = 0, centers X and Z (or aligns min/max Z for flush wall mounting),
 * and uniformly scales to `targetHeight`, `targetWidthX`, or `targetMaxSpan`.
 */
export function buildGroundedPrototype(
  sourceRoot: THREE.Object3D,
  options: {
    targetHeight?: number;
    targetMaxSpan?: number;
    targetWidthX?: number;
    ignoreRootRotation?: boolean;
    preRotateX?: number;
    preRotateY?: number;
    preRotateZ?: number;
    alignZ?: "center" | "min" | "max";
    castShadow?: boolean;
    receiveShadow?: boolean;
  }
): NormalizedPrototype {
  sourceRoot.updateWorldMatrix(true, true);
  const rootInverse = sourceRoot.matrixWorld.clone().invert();

  const preRotMatrix = new THREE.Matrix4();
  if (options.preRotateX || options.preRotateY || options.preRotateZ) {
    const euler = new THREE.Euler(
      options.preRotateX ?? 0,
      options.preRotateY ?? 0,
      options.preRotateZ ?? 0,
      "XYZ"
    );
    preRotMatrix.makeRotationFromEuler(euler);
  }

  const rawMeshes: Array<{
    geometry: THREE.BufferGeometry;
    material: THREE.Material | THREE.Material[];
    matrix: THREE.Matrix4;
  }> = [];
  const vertexBox = new THREE.Box3();
  const tempVec = new THREE.Vector3();

  sourceRoot.traverse((child) => {
    const asMesh = child as THREE.Mesh;
    if (!asMesh.isMesh || !asMesh.geometry) {
      return;
    }
    const baseRel = options.ignoreRootRotation
      ? new THREE.Matrix4()
      : rootInverse.clone().multiply(asMesh.matrixWorld);

    const finalRel = preRotMatrix.clone().multiply(baseRel);

    const pos = asMesh.geometry.attributes.position;
    if (!pos) {
      return;
    }
    const step = pos.count > 15000 ? 4 : 1;
    for (let i = 0; i < pos.count; i += step) {
      tempVec.fromBufferAttribute(pos, i).applyMatrix4(finalRel);
      vertexBox.expandByPoint(tempVec);
    }
    rawMeshes.push({
      geometry: asMesh.geometry,
      material: asMesh.material,
      matrix: finalRel,
    });
  });

  const rawSize = new THREE.Vector3();
  const rawCenter = new THREE.Vector3();
  vertexBox.getSize(rawSize);
  vertexBox.getCenter(rawCenter);

  let scale = 1;
  if (options.targetHeight && rawSize.y > 1e-6) {
    scale = options.targetHeight / rawSize.y;
  } else if (options.targetWidthX && rawSize.x > 1e-6) {
    scale = options.targetWidthX / rawSize.x;
  } else if (options.targetMaxSpan) {
    const maxDim = Math.max(rawSize.x, rawSize.y, rawSize.z, 1e-6);
    scale = options.targetMaxSpan / maxDim;
  }

  const wrapper = new THREE.Group();
  const inner = new THREE.Group();

  for (const item of rawMeshes) {
    const mesh = new THREE.Mesh(item.geometry, item.material);
    mesh.applyMatrix4(item.matrix);
    mesh.castShadow = options.castShadow ?? true;
    mesh.receiveShadow = options.receiveShadow ?? true;
    inner.add(mesh);
  }

  let anchorZ = rawCenter.z;
  if (options.alignZ === "min") {
    anchorZ = vertexBox.min.z;
  } else if (options.alignZ === "max") {
    anchorZ = vertexBox.max.z;
  }

  inner.position.set(
    -rawCenter.x * scale,
    -vertexBox.min.y * scale,
    -anchorZ * scale
  );
  inner.scale.setScalar(scale);
  wrapper.add(inner);

  return {
    group: wrapper,
    size: rawSize.clone().multiplyScalar(scale),
  };
}
