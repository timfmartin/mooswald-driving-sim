import * as THREE from 'three';
import { heightAt } from './data';
import { merge, tint, tube } from './shapes';
import type { Obstacle } from './street';

type P2 = [number, number];
/** Corners in world metres, measured in the aerial photo: outer edge of the roof and edge of the opening above the pitch. */
const OUT: P2[] = [[779.9, -487], [845.6, -297], [693.6, -244.2], [627.7, -433.8]], IN: P2[] = [[752.4, -429.4], [787.9, -325], [720.8, -300.6], [684.4, -407]];
const ROOF = 23.2, STEEL = 0xe3e4df, SOLAR = 0x232b35;

const mix = (f: number): P2[] => OUT.map((o, i) => [o[0] + (IN[i][0] - o[0]) * f, o[1] + (IN[i][1] - o[1]) * f]);
/** A band between two four-cornered loops at two heights. */
function band(a: P2[], ya: number, b: P2[], yb: number, color: number, sides = [0, 1, 2, 3]) {
  const p: number[] = []; for (const i of sides) { const j = (i + 1) % 4, A = [a[i][0], ya, a[i][1]], B = [a[j][0], ya, a[j][1]], C = [b[j][0], yb, b[j][1]], D = [b[i][0], yb, b[i][1]]; p.push(...A, ...D, ...C, ...A, ...C, ...B); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.computeVertexNormals(); return tint(g, color);
}
const at = (a: P2, b: P2, t: number): P2 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];

/** The football stadium at the edge of the map: white rim on slim posts, solar roof with a glass band, and stands around the pitch. */
export function buildStadium() {
  const group = new THREE.Group(), obstacles: Obstacle[] = [], y0 = Math.min(...OUT.map(([x, z]) => heightAt(x, z))) - .3, solid: THREE.BufferGeometry[] = [], posts: THREE.BufferGeometry[] = [], rows: THREE.BufferGeometry[] = [], glass: THREE.BufferGeometry[] = [], Y = y0 + ROOF;
  // roof: rim, solar fields, glass band
  const rim = mix(.13), lens = mix(.74); solid.push(band(OUT, Y, rim, Y + .5, STEEL), band(OUT, Y - 2.1, OUT, Y, STEEL), band(rim, Y + .5, lens, Y + 2.2, SOLAR), band(IN, Y + 2.6, IN, Y + 1.6, STEEL), band(lens, Y + 1.1, OUT, Y - 2.1, 0x8d9294), band(lens, Y + 2.2, lens, Y + 1.1, STEEL)); glass.push(band(lens, Y + 2.2, IN, Y + 2.6, 0xc4d6e0));
  const h = (f: number) => Y + (f < .13 ? .5 * f / .13 : f < .74 ? .5 + 1.7 * (f - .13) / .61 : 2.2 + .4 * (f - .74) / .26) + .12, along = (i: number, t: number, a: number, b: number, r: number) => { const j = (i + 1) % 4, A = at(mix(a)[i], mix(a)[j], t), B = at(mix(b)[i], mix(b)[j], t); posts.push(tube([A[0], h(a), A[1]], [B[0], h(b), B[1]], r, STEEL, r, 6)); };
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4, L = Math.hypot(OUT[j][0] - OUT[i][0], OUT[j][1] - OUT[i][1]), n = Math.round(L / 6.2); along(i, 0, .1, 1, .34); for (const t of [1 / 3, 2 / 3]) along(i, t, .1, .74, .22);
    { const a = mix(.4)[i], b = mix(.4)[j]; posts.push(tube([a[0], h(.4), a[1]], [b[0], h(.4), b[1]], .3, STEEL, .3, 6)); }
    for (let k = 0; k <= n; k++) { const t = k / n, a = at(mix(.02)[i], mix(.02)[j], t), b = at(mix(.09)[i], mix(.09)[j], t), g = heightAt(a[0], a[1]) - .2; posts.push(tube([a[0], g, a[1]], [a[0], Y - 1.6, a[1]], .17, STEEL, .14, 8), tube([b[0], g + 9, b[1]], [a[0], Y - 2, a[1]], .1, STEEL, .1, 6)); obstacles.push({ x: a[0], y: g + 1.5, z: a[1], r: .25, h: 3 }); }
    for (let k = 0; k < 28; k++) for (const f of [.75, .8, .85, .9, .95]) if (!k) { const a = mix(f)[i], b = mix(f)[j]; posts.push(tube([a[0], h(f) - .1, a[1]], [b[0], h(f) - .1, b[1]], .07, STEEL, .07, 4)); }
  }
  // outer walls: concrete, a glazed gallery, dark cladding above
  const wall = mix(.1); solid.push(band(wall, y0 + 3.4, wall, y0 - .5, 0x9c9d99), band(wall, y0 + 4.3, wall, y0 + 3.4, STEEL), band(wall, y0 + 9.2, wall, y0 + 8.6, STEEL), band(wall, Y - 2.4, wall, y0 + 9.2, 0x53585c)); const panes = band(wall, y0 + 8.6, wall, y0 + 4.3, 0x1d262c);
  for (let i = 0; i < 4; i++) { const a = wall[i], b = wall[(i + 1) % 4], L = Math.hypot(b[0] - a[0], b[1] - a[1]); obstacles.push({ x: (a[0] + b[0]) / 2, y: y0 + 5, z: (a[1] + b[1]) / 2, h: 12, hx: L / 2, hz: .4, yaw: -Math.atan2(b[1] - a[1], b[0] - a[0]) }); }
  // stands: rows of seats rising from the pitch to the wall
  const n = 30; for (let k = 0; k < n; k++) { const f0 = 1.02 - k / n * .84, f1 = 1.02 - (k + 1) / n * .84, y = y0 + 1.4 + k * .5 + k * k * .004, y1 = y0 + 1.4 + (k + 1) * .5 + (k + 1) ** 2 * .004, aisle = k === 14 || k === 15; rows.push(band(mix(f0 - .012), y + .42, mix(f0), y, aisle ? 0x85888a : k % 7 === 3 ? 0xb9bcbd : 0x8e1d22), band(mix(f1), y + .42, mix(f0 - .012), y + .42, aisle ? 0x9a9c9b : 0x55595c), band(mix(f1 - .001), y1, mix(f1), y + .42, 0x55595c)); }
  rows.push(band(mix(1.03), y0 + 1.4, mix(1.03), y0 - .3, 0xd8dad8)); const pitch = band(mix(1.03), y0 + .42, mix(1.9), y0 + .42, 0x3f6b2c);
  // goals
  const mid = [0, 1].map((d) => IN.reduce((t, p) => t + p[d], 0) / 4) as P2, dx = IN[1][0] - IN[0][0], dz = IN[1][1] - IN[0][1], L = Math.hypot(dx, dz), ux = dx / L, uz = dz / L; for (const s of [-1, 1]) { const c = [mid[0] + ux * s * 48, mid[1] + uz * s * 48], l = [c[0] - uz * 3.66, y0 + .4, c[1] + ux * 3.66], r = [c[0] + uz * 3.66, y0 + .4, c[1] - ux * 3.66]; posts.push(tube(l, [l[0], l[1] + 2.44, l[2]], .06, 0xffffff), tube(r, [r[0], r[1] + 2.44, r[2]], .06, 0xffffff), tube([l[0], l[1] + 2.44, l[2]], [r[0], r[1] + 2.44, r[2]], .06, 0xffffff)); }
  const paint = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .62, side: THREE.DoubleSide }), add = (g: THREE.BufferGeometry[], m: THREE.Material, cast: boolean) => { const o = new THREE.Mesh(merge(g), m); o.castShadow = cast; o.receiveShadow = true; group.add(o); };
  add([...solid, ...posts], paint, true); add([...rows, pitch], paint, false); add([panes], new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .12, metalness: .3, side: THREE.DoubleSide }), false); add(glass, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .2, transparent: true, opacity: .45, side: THREE.DoubleSide, depthWrite: false }), false);
  return { group, obstacles };
}
