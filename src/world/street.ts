import * as THREE from 'three';
import { loadCars } from './carkit';
import { deckAt, HALF, heightAt, rng, type WorldData } from './data';
import { Q } from './quality';
import { shadowOnly } from './render';
import { box, merge, painted, tint, tube } from './shapes';

export interface Obstacle { x: number; y: number; z: number; r?: number; h: number; hx?: number; hz?: number; yaw?: number; /** a low platform to step onto, not a wall */ floor?: boolean }

/** A car as it is drawn. k: model, c: its colour, tilt: nose down, spin and steer: turn of the wheels, lights: see LIT in traffic.ts, plate: 0 to 15. */
export interface ShownCar { x: number; y: number; z: number; yaw: number; k: number; c: number; tilt: number; spin: number; steer: number; lights: number; plate: number }

const Y = new THREE.Vector3(0, 1, 0);

/** Instances grouped in 80 m squares, so squares that are far away can be switched off. */
class Scatter {
  readonly group = new THREE.Group();
  private cells = new Map<string, { x: number; z: number; list: { m: THREE.Matrix4; c: THREE.Color }[] }>();
  private made: { o: THREE.InstancedMesh; x: number; z: number }[] = [];
  constructor(private geo: THREE.BufferGeometry, private reach: number, private size = 80) {}
  add(m: THREE.Matrix4, c: THREE.Color) {
    const x = Math.floor(m.elements[12] / this.size), z = Math.floor(m.elements[14] / this.size), k = `${x},${z}`;
    if (!this.cells.has(k)) this.cells.set(k, { x: (x + .5) * this.size, z: (z + .5) * this.size, list: [] });
    this.cells.get(k)!.list.push({ m: m.clone(), c: c.clone() });
  }
  build() {
    for (const { x, z, list } of this.cells.values()) {
      const o = new THREE.InstancedMesh(this.geo, painted, list.length);
      list.forEach((t, i) => { o.setMatrixAt(i, t.m); o.setColorAt(i, t.c); });
      o.computeBoundingSphere(); o.receiveShadow = true; this.group.add(o); this.made.push({ o, x, z });
    }
    this.cells.clear(); return this;
  }
  update(p: THREE.Vector3) {
    for (const { o, x, z } of this.made) { const d = Math.hypot(x - p.x, z - p.z); o.visible = d < this.reach; o.castShadow = d < 110; }
  }
}

export async function buildStreet(data: WorldData, clear: (x: number, z: number, d: number) => boolean, edge: (x: number, z: number) => number) {
  const group = new THREE.Group(), obstacles: Obstacle[] = [], random = rng(7);
  const M = new THREE.Matrix4(), R = new THREE.Quaternion(), S = new THREE.Vector3(), P = new THREE.Vector3(), C = new THREE.Color();
  const kits = await loadCars(), share = kits.reduce((t, k) => t + k.type.share, 0), pick = () => { let t = random() * share, i = 0; while (i < kits.length - 1 && (t -= kits[i].type.share) > 0) i++; return i; }, parked: { x: number; y: number; z: number; yaw: number; k: number; c: number; tilt: number }[] = [], scatters: Scatter[] = [];
  const lampParts = [tube([0, 0, 0], [0, .9, 0], .075, 0x59625f, .06, 10), tube([0, .9, 0], [0, 5.3, 0], .048, 0x7b8482, .036, 9), box(.07, .3, .012, 0, .6, .073, 0x4c5452), tube([0, 5.28, -.02], [0, 5.42, .5], .026, 0x7b8482, .024, 10), tint(new THREE.SphereGeometry(1, 14, 7).scale(.13, .055, .34).translate(0, 5.42, .72), 0x6b7472), tint(new THREE.SphereGeometry(1, 12, 3, 0, 6.3, Math.PI / 2, Math.PI / 2).scale(.1, .04, .26).translate(0, 5.405, .74), 0xf5edd2)], lamps = new Scatter(merge(lampParts, true), 330); scatters.push(lamps);
  const signs: { x: number; z: number; yaw: number; n: string }[] = [];
  const strip = (out: number[], ax: number, az: number, bx: number, bz: number, w: number, y: number) => {
    const l = Math.hypot(bx - ax, bz - az) || 1, ox = -(bz - az) / l * w / 2, oz = (bx - ax) / l * w / 2, h1 = (deckAt(ax, az) ?? heightAt(ax, az)) + y, h2 = (deckAt(bx, bz) ?? heightAt(bx, bz)) + y;
    out.push(ax + ox, h1, az + oz, bx - ox, h2, bz - oz, ax - ox, h1, az - oz, ax + ox, h1, az + oz, bx + ox, h2, bz + oz, bx - ox, h2, bz - oz);
  };
  /** Moves a post sideways until it stands clear of the carriageway; undefined where it cannot. */
  const aside = (p: { x: number; z: number; dx: number; dz: number }, side: number) => { const s = Math.sign(side); for (let o = side, i = 0; i < 9; i++, o += s * .5) { const x = p.x - p.dz * o, z = p.z + p.dx * o; if (edge(x, z) > .25) return { x, z }; } };
  const lamp = (x: number, z: number, yaw: number) => { M.compose(P.set(x, heightAt(x, z), z), R.setFromAxisAngle(Y, yaw), S.set(1, 1, 1)); lamps.add(M, C.set(0xffffff)); obstacles.push({ x, y: heightAt(x, z) + 1.5, z, r: .1, h: 3 }); };
  for (const [x, z, yaw] of data.streets.lamps) if (clear(x, z, 3)) lamp(x, z, yaw); // where the map has them; the other streets get one every 34 m
  for (const r of data.roads) {
    if (r.u) continue;
    const pts: { x: number; z: number; dx: number; dz: number; s: number }[] = []; let s = 0;
    for (let i = 0; i + 3 < r.p.length; i += 2) {
      const [ax, az, bx, bz] = r.p.slice(i, i + 4), l = Math.hypot(bx - ax, bz - az); if (l < .05) continue;
      for (let d = 0; d < l; d += 1.5) pts.push({ x: ax + (bx - ax) * d / l, z: az + (bz - az) * d / l, dx: (bx - ax) / l, dz: (bz - az) / l, s: s + d });
      s += l;
    }
    if (!pts.length) continue;
    const at = (d: number) => pts[Math.min(pts.length - 1, Math.max(0, Math.round(d / 1.5)))];
    if (r.c === 'residential' || r.c === 'living_street') {
      for (const hand of r.k ? [1, -1] : [1]) for (let d = 13; d < s - 13; d += 5.9) {
        if (random() > (r.k ? .62 : r.w < 5 ? .26 : .42)) continue; // marked lanes on both sides, otherwise one side, half on the pavement where the street is narrow
        const p = at(d), side = hand * (r.w / 2 - (r.k ? 1.45 : r.w < 5.4 ? .45 : .75)), x = p.x - p.dz * side, z = p.z + p.dx * side; if (!clear(x, z, 5) || data.meta.beds.some((b) => Math.hypot(b[0] - x, b[1] - z) < 3.9)) continue;
        const yaw = Math.atan2(p.dx, p.dz) + (random() < .5 ? Math.PI : 0) + (random() - .5) * .05, y = heightAt(x, z), k = pick(), t = kits[k].type, f = t.wheel * 4, tilt = -Math.atan2(heightAt(x + Math.sin(yaw) * f, z + Math.cos(yaw) * f) - heightAt(x - Math.sin(yaw) * f, z - Math.cos(yaw) * f), 2 * f);
        parked.push({ x, y, z, yaw, k, c: Math.floor(random() ** 1.3 * kits[k].paint.length), tilt }); obstacles.push({ x, y: y + t.H / 2, z, h: t.H, hx: t.W / 2, hz: t.L / 2, yaw });
      }
    }
    if (r.c !== 'trunk' && r.c !== 'motorway') for (let d = 9; d < s - 5; d += 34) {
      const p = at(d), q = aside(p, -(r.w / 2 + Math.max(.25, Math.min(1.35, r.v - .3)))); if (!q || !clear(q.x, q.z, 3) || data.streets.lamps.some((l) => Math.hypot(l[0] - q.x, l[1] - q.z) < 24)) continue;
      lamp(q.x, q.z, Math.atan2(-p.dz, p.dx));
    }
    if (r.n && s > 25) { const p = at(6), q = aside(p, r.w / 2 + Math.max(.3, r.v - .2)); if (q && !signs.some((t) => t.n === r.n && Math.hypot(t.x - q.x, t.z - q.z) < 90)) signs.push({ ...q, yaw: Math.atan2(p.dx, p.dz) + Math.PI / 2, n: r.n }); }
  }
  for (const s of scatters) group.add(s.build().group);

  // tram rails
  const flat = (p: number[], color: number, metal = 0) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.computeVertexNormals(); const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, roughness: metal ? .3 : .8, metalness: metal, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 })); m.receiveShadow = true; return m; };
  const rail: number[] = [];
  for (const l of data.meta.rails) for (let i = 0; i + 3 < l.length; i += 2) {
    const [ax, az, bx, bz] = l.slice(i, i + 4), len = Math.hypot(bx - ax, bz - az), n = Math.max(1, Math.ceil(len / 3)), ox = -(bz - az) / len * .5, oz = (bx - ax) / len * .5;
    for (let k = 0; k < n; k++) for (const o of [-1, 1]) strip(rail, ax + (bx - ax) * k / n + ox * o, az + (bz - az) * k / n + oz * o, ax + (bx - ax) * (k + 1) / n + ox * o, az + (bz - az) * (k + 1) / n + oz * o, .07, .06);
  }
  group.add(flat(rail, 0x85898c, .7));
  group.add(streetSigns(signs));

  // parked and moving cars: the nearest ones in full detail
  const NEAR = 5, FAR = 18, paints = kits.map((k) => k.paint.map((c) => new THREE.Color(c))), last = new THREE.Vector3(1e9), U = new THREE.Quaternion(), X = new THREE.Vector3(1, 0, 0), ONE = new THREE.Vector3(1, 1, 1);
  const sets = kits.map((k, i) => [k.near, k.far, k.tiny].map((geo, l) => {
    const cap = l === 2 ? 60 + parked.filter((c) => c.k === i).length : l ? FAR : NEAR, paint = new THREE.InstancedBufferAttribute(new Float32Array(cap * 3), 3), live = new THREE.InstancedBufferAttribute(new Float32Array(cap * 4), 4);
    for (const g of l ? [geo] : [geo, k.pane]) { g.setAttribute('paint', paint); g.setAttribute('live', live); }
    const made = (l ? [k.all] : [k.solid, k.glass]).map((m) => { const o = new THREE.InstancedMesh(m === k.glass ? k.pane : geo, m, cap); o.count = 0; o.frustumCulled = false; o.receiveShadow = m !== k.glass; o.castShadow = false; if (m === k.glass) o.renderOrder = 2; group.add(o); return o; }); if (made[1]) made[1].instanceMatrix = made[0].instanceMatrix; return { made, paint, live, cap };
  }));
  const shade = kits.map((k) => { const o = new THREE.InstancedMesh(k.tiny, k.all, NEAR + FAR); o.count = 0; o.frustumCulled = false; o.castShadow = true; group.add(o); shadowOnly.push(o); return o; });
  const still = parked.map((c, i) => ({ c: { ...c, spin: i, steer: 0, lights: 0, plate: i * 7 % 16 } as ShownCar, d: 0 })); let close: typeof still = [], busy = false;
  function cars(p: THREE.Vector3, moving: readonly ShownCar[]) {
    const went = Math.hypot(p.x - last.x, p.z - last.z) >= 3; if (!went && !moving.length && !busy) return; busy = moving.length > 0;
    if (went) { last.copy(p); for (const q of still) q.d = Math.hypot(q.c.x - p.x, q.c.z - p.z); close = still.filter((q) => q.d < 300 * Q.far); }
    const used = sets.map(() => [0, 0, 0]), all = close.concat(moving.map((c) => ({ c, d: Math.hypot(c.x - p.x, c.z - p.z) })).filter((q) => q.d < 700 * Q.far)).sort((a, b) => a.d - b.d);
    for (const { c, d } of all) {
      const u = used[c.k], l = d < Q.cars * .34 && u[0] < NEAR ? 0 : d < Q.cars * 1.4 && u[1] < FAR ? 1 : 2, { made: [o], paint, live, cap } = sets[c.k][l]; if (u[l] >= cap) continue;
      const i = u[l]++; M.compose(P.set(c.x, c.y, c.z), R.setFromAxisAngle(Y, c.yaw).multiply(U.setFromAxisAngle(X, c.tilt)), ONE); o.setMatrixAt(i, M); if (l < 2) shade[c.k].setMatrixAt(u[0] + u[1] - 1, M);
      paints[c.k][c.c].toArray(paint.array, i * 3); live.setXYZW(i, c.spin, c.steer, c.lights, c.plate);
    }
    sets.forEach((s, k) => s.forEach(({ made, paint, live }, l) => { for (const o of made) { o.count = used[k][l]; o.visible = o.count > 0; } if (used[k][l]) made[0].instanceMatrix.needsUpdate = paint.needsUpdate = live.needsUpdate = true; }));
    shade.forEach((o, k) => { o.count = used[k][0] + used[k][1]; o.userData.on = o.count > 0; o.instanceMatrix.needsUpdate = true; });
  }
  const models = kits.map(({ type: { L, W, wheel, front, rear, share }, paint }) => ({ L, W, wheel, front, rear, share, colours: paint.length }));
  return { group, obstacles, models, update: (p: THREE.Vector3, moving: readonly ShownCar[]) => { scatters.forEach((s) => s.update(p)); cars(p, moving); } };
}

/** Blue street signs with the real names, all drawn from one texture. */
function streetSigns(signs: { x: number; z: number; yaw: number; n: string }[]) {
  const names = [...new Set(signs.map((s) => s.n))].slice(0, 128), cv = document.createElement('canvas'); cv.width = cv.height = 2048;
  const c = cv.getContext('2d')!; c.textAlign = 'center'; c.textBaseline = 'middle';
  names.forEach((n, i) => { const x = (i % 4) * 512, y = Math.floor(i / 4) * 64; c.fillStyle = '#f4f6f8'; c.fillRect(x, y, 512, 64); c.fillStyle = '#173f8a'; c.fillRect(x + 4, y + 4, 504, 56); c.fillStyle = '#fff'; c.font = '600 40px "Barlow Semi Condensed", "Arial Narrow", sans-serif'; c.fillText(n, x + 256, y + 34, 480); });
  const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  const pos: number[] = [], uv: number[] = [], nor: number[] = [], posts: THREE.BufferGeometry[] = [];
  for (const s of signs) {
    const i = names.indexOf(s.n); if (i < 0) continue;
    const y = heightAt(s.x, s.z), dx = Math.cos(s.yaw), dz = -Math.sin(s.yaw), nx = Math.sin(s.yaw), nz = Math.cos(s.yaw), u0 = (i % 4) / 4, v1 = 1 - Math.floor(i / 4) / 32, v0 = v1 - 1 / 32;
    posts.push(tube([s.x, y, s.z], [s.x, y + 2.78, s.z], .03, 0x8b9296, .03, 16));
    for (const f of [1, -1]) {
      const q = [[-.62, 2.42, 0, 0], [.62, 2.42, 1, 0], [.62, 2.7, 1, 1], [-.62, 2.42, 0, 0], [.62, 2.7, 1, 1], [-.62, 2.7, 0, 1]];
      for (const [a, b, u, v] of q) { pos.push(s.x + dx * a * f + nx * .045 * f, y + b, s.z + dz * a * f + nz * .045 * f); uv.push(u0 + u / 4, v ? v1 : v0); nor.push(nx * f, 0, nz * f); }
    }
  }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  const group = new THREE.Group(); group.add(new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map: t, roughness: .45 })));
  if (posts.length) group.add(new THREE.Mesh(merge(posts, true), painted));
  return group;
}

/** Street name and surface lookups for the HUD and the bike. */
export function streetLookup(data: WorldData) {
  const cv = document.createElement('canvas'); cv.width = cv.height = 2048; const c = cv.getContext('2d', { willReadFrequently: true })!;
  c.drawImage(data.lines.image as CanvasImageSource, 0, 0, 2048, 2048); const px = c.getImageData(0, 0, 2048, 2048).data, road = new Uint8Array(2048 * 2048), path = new Uint8Array(2048 * 2048), walk = new Uint8Array(2048 * 2048);
  for (let i = 0; i < road.length; i++) { road[i] = px[i * 4]; path[i] = px[i * 4 + 1]; } c.drawImage(data.street.image as CanvasImageSource, 0, 0, 2048, 2048); { const q = c.getImageData(0, 0, 2048, 2048).data; for (let i = 0; i < walk.length; i++) walk[i] = q[i * 4 + 1]; }
  const idx = (x: number, z: number) => Math.min(2047, Math.max(0, Math.floor((z + HALF) * 1.024))) * 2048 + Math.min(2047, Math.max(0, Math.floor((x + HALF) * 1.024)));
  const names = data.roads.filter((r) => r.n);
  return {
    /** Distance to the nearest street edge in metres, negative on the street. */
    edge: (x: number, z: number) => (road[idx(x, z)] - 128) / 32,
    paved: (x: number, z: number) => walk[idx(x, z)] < 128 || path[idx(x, z)] < 128,
    name(x: number, z: number) {
      let best = '', bd = 26 * 26;
      for (const r of names) for (let i = 0; i + 3 < r.p.length; i += 2) {
        const ax = r.p[i], az = r.p[i + 1], dx = r.p[i + 2] - ax, dz = r.p[i + 3] - az, t = Math.min(1, Math.max(0, ((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz || 1))), d = (ax + dx * t - x) ** 2 + (az + dz * t - z) ** 2;
        if (d < bd) { bd = d; best = r.n; }
      }
      return best;
    },
  };
}
