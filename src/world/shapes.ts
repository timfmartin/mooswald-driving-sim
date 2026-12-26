import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

/** Paints one flat colour onto a geometry so that several parts can share one draw call. */
export function tint(g: THREE.BufferGeometry, color: number): THREE.BufferGeometry {
  const c = new THREE.Color(color), n = g.attributes.position.count, a = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) c.toArray(a, i * 3);
  g.setAttribute('color', new THREE.BufferAttribute(a, 3)); g.deleteAttribute('uv');
  return g.index ? g.toNonIndexed() : g;
}
export const box = (w: number, h: number, d: number, x = 0, y = 0, z = 0, color = 0xffffff, rx = 0, ry = 0, rz = 0) =>
  tint(new THREE.BoxGeometry(w, h, d).rotateX(rx).rotateY(ry).rotateZ(rz).translate(x, y, z), color);
export function tube(a: number[], b: number[], r: number, color: number, r2 = r, seg = 7) {
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), d = B.clone().sub(A);
  const g = new THREE.CylinderGeometry(r2, r, d.length(), seg);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize())).translate(...A.add(B).multiplyScalar(.5).toArray());
  return tint(g, color);
}
/** Joins parts into one geometry. `smooth` keeps the parts' own normals (round shapes), otherwise faces are flat. */
export const merge = (parts: THREE.BufferGeometry[], smooth = false) => { const g = mergeGeometries(parts.map((p) => p.index ? p.toNonIndexed() : p)); if (!smooth) g.computeVertexNormals(); return g; };
export const painted = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .75 });
export function mesh(g: THREE.BufferGeometry, m: THREE.Material = painted) { const o = new THREE.Mesh(g, m); o.castShadow = o.receiveShadow = true; return o; }
