import * as THREE from 'three';
import { HALF, heightAt, type WorldData } from './data';
import { Q } from './quality';
import { box, merge, tint, tube } from './shapes';
import { loadTexture, UNPACK } from './textures';

/**
 * All houses of the district. Shapes, paint colours, windows, shutters, doors and balconies come from the city's model and its
 * aerial facade pictures (pipeline/houses.py). Walls have real openings; far away flat panes fill them, close up real window models.
 */
const CHUNK = 100, TILE = 400;
const enum T { Pitched, Flat, Wall, Metal, Pane, Shutter, Door, Gate }
const enum K { Plain, Open, Shut, French, Door, Garage, Balcony }
type V3 = THREE.Vector3; type V4 = [number, number, number, number];
/** One opening or attached part: centre on the wall, directions, half size and colours. */
interface Win { k: K; o: V3; x: V3; n: V3; hx: number; hy: number; seed: number; wall: THREE.Color; shut: THREE.Color; frame: THREE.Color; home: boolean }

const FRAG_HEAD = `#include <common>
  varying vec4 vWall; varying vec2 vInfo; varying vec3 vP, vNw; uniform sampler2D uPhoto, uTiles, uPlaster, uAsphalt; uniform vec3 uRect; ${UNPACK}
  float gRough; vec2 gN; float bx(vec2 p, vec2 h, float a) { vec2 d = abs(p) - h; return 1. - smoothstep(-a, a, max(d.x, d.y)); }`;
const FRAG = `#include <color_fragment>
  float ty = floor(vInfo.x + .5), aa = clamp((fwidth(vWall.x) + fwidth(vWall.y)) * .6, .004, .5); gN = vec2(0.); gRough = .7;
  if (ty < 1.5) {
    vec2 pu = (vP.xz - uRect.xy) / uRect.z; vec3 ph = texture2D(uPhoto, pu).rgb, pm = textureLod(uPhoto, pu, uRect.z > 1000. ? 3.5 : 5.).rgb, lw = vec3(.3, .55, .15); float g = dot(ph, lw), k = clamp(g / max(.012, dot(pm, lw)), .3, 1.9); ph = mix(diffuseColor.rgb * (.35 + .65 * k), ph * 1.5, ty < .5 ? 0. : .25); // real light and dark patches, but the colour of the material
    ph = mix(ph, vec3(.012, .018, .034), smoothstep(.0, .06, ph.b - ph.r + .012 - g * .3) * smoothstep(.045, .02, g));
    if (ty < .5) { vec3 t = pk(uTiles, vec2(vWall.x / 1.5, -vWall.y / 1.15)); diffuseColor.rgb = ph * (.38 + 1.35 * t.z); gN = t.xy * .85; gRough = .78; }
    else { vec3 t = pk(uAsphalt, vP.xz / 2.); diffuseColor.rgb = ph * (.55 + .9 * t.z); gN = t.xy * .5; gRough = .95; }
  } else if (ty < 2.5) {
    vec3 t = pk(uPlaster, vWall.xy / 1.7), t2 = pk(uPlaster, vWall.yx / 11.); vec3 wallC = diffuseColor.rgb * (.74 + .5 * t.z); gN = t.xy * .3; gRough = .9;
    float streak = smoothstep(.5, .62, pk(uPlaster, vec2(vWall.x / 3., vWall.y / 40.)).z); wallC *= 1. - .08 * streak * smoothstep(0., 1.5, vWall.y); wallC *= .92 + .16 * t2.z;
    wallC = mix(wallC, vec3(.23, .22, .205) * (.6 + .8 * t.z), 1. - smoothstep(.42 - aa, .42 + aa, vWall.y)); wallC *= .72 + .28 * smoothstep(0., 1.1, vWall.y);
    wallC *= .84 + .16 * smoothstep(.0, .7, max(vWall.w - vWall.y, 0.) + step(vWall.w, vWall.y)); diffuseColor.rgb = wallC;
  } else if (ty < 3.5) { diffuseColor.rgb *= .92; gRough = .55; }
  else if (ty < 4.5) { // window seen from far away: frame, sashes, glass and curtains
    vec2 c = vWall.xy, h = vWall.zw; float n = h.x > .98 ? 3. : h.x > .47 ? 2. : 1., w = 2. * h.x / n, x = mod(c.x + h.x, w) - w * .5; float in1 = bx(vec2(x, c.y), vec2(w * .5 - .075, h.y - .1), aa), r = fract(sin(dot(vec3(vInfo.y, floor((c.x + h.x) / w), h.y), vec3(12.99, 78.23, 37.7))) * 4375.5), drop = fract(r * 7.3) > .74 ? fract(r * 3.1) * .9 : 0.;
    vec3 gl = mix(vec3(.022, .028, .034), vec3(.30, .29, .27), step(.45, r) * smoothstep(.5, .7, abs(c.x) / h.x)); float bl = step((h.y - c.y) / (2. * h.y), drop); gl = mix(gl, vec3(.42, .41, .39), bl); diffuseColor.rgb = mix(diffuseColor.rgb * .85, gl, in1); gRough = mix(.6, .1, in1 * (1. - bl)); }
  else if (ty < 5.5) { float e = bx(abs(vec2(vWall.x, vWall.y)) - vec2(0.), vWall.zw - .06, aa), sl = mix(.5, smoothstep(.1, .5, abs(fract(vWall.y / .1) - .5) * 2.), clamp(1.5 - aa * 22., 0., 1.)); diffuseColor.rgb *= mix(1., .5 + .5 * sl, e); }
  else if (ty < 6.5) { float g = bx(vWall.xy - vec2(.12, .3), vec2(.17, .5), aa); diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.03, .04, .05), g); gRough = mix(.5, .1, g); }
  else { diffuseColor.rgb *= 1. - .3 * smoothstep(.3, .5, abs(fract(vWall.x / .1) - .5)) * clamp(1.5 - aa * 22., 0., 1.); }`;
const FRAG_NORMAL = `#include <normal_fragment_maps>
  vec3 tU = normalize(cross(vec3(0., 1., 0.), vNw) + vec3(1e-5, 0., 0.)), tV = cross(vNw, tU); normal = normalize(normal + (viewMatrix * vec4(tU * gN.x - tV * gN.y, 0.)).xyz);`;

export async function buildBuildings(data: WorldData) {
  const { buildings: nB, polygons: nP, vertices: nV, windows: nW, q } = data.meta, S = data.surfaces;
  const B = new Int16Array(data.buildings, 0, nB * 4), P = new Uint16Array(data.buildings, nB * 8, nP * 6), V = new Int16Array(data.buildings, nB * 8 + nP * 12, nV * 3), W = new Int16Array(data.buildings, nB * 8 + nP * 12 + nV * 6, nW * 5);
  const rgb = (r: number, g: number, b: number) => new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
  class Bag { p: number[] = []; n: number[] = []; c: number[] = []; w: number[] = []; f: number[] = []; i: number[] = []; }
  type Chunk = { x: number; z: number; tile: number; main: Bag; far: Bag; wins: Win[]; mesh?: THREE.Mesh; panes?: THREE.Mesh; near?: THREE.Group; on?: boolean };
  const chunks = new Map<number, Chunk>(), collide: number[] = [], up = new THREE.Vector3(0, 1, 0);
  const chunkAt = (x: number, z: number) => {
    const i = Math.min(19, Math.max(0, Math.floor((x + HALF) / CHUNK))), j = Math.min(19, Math.max(0, Math.floor((z + HALF) / CHUNK))), key = j * 20 + i; let c = chunks.get(key);
    if (!c) chunks.set(key, c = { x: (i + .5) * CHUNK - HALF, z: (j + .5) * CHUNK - HALF, tile: Math.floor(j / 4) * 5 + Math.floor(i / 4), main: new Bag(), far: new Bag(), wins: [] }); return c;
  };
  const fill = (b: Bag, pts: V3[], idx: number[], n: V3, col: THREE.Color, wall: (p: V3) => V4, info: [number, number]) => { const at = b.p.length / 3; for (const p of pts) { b.p.push(p.x, p.y, p.z); b.n.push(n.x * 127, n.y * 127, n.z * 127, 0); b.c.push(Math.min(255, col.r * 255), Math.min(255, col.g * 255), Math.min(255, col.b * 255), 0); b.w.push(...wall(p)); b.f.push(info[0], info[1], 0, 0); } for (const i of idx) b.i.push(at + i); };
  const put = (ch: Chunk, pts: V3[], idx: number[], n: V3, col: THREE.Color, wall: (p: V3) => V4, info: [number, number]) => fill(ch.main, pts, idx, n, col, wall, info), none = (): V4 => [0, 0, 0, 0];
  const quad = (ch: Chunk, a: V3, b: V3, c: V3, d: V3, col: THREE.Color) => put(ch, [a, b, c, d], [0, 1, 2, 0, 2, 3], b.clone().sub(a).cross(d.clone().sub(a)).normalize(), col, none, [T.Metal, 0]);

  type Edge = { a: V3; b: V3; n: V3; mid: V3; bi: number; hit: number; col: THREE.Color; flat: boolean; frame: (p: V3) => [number, number, number, number] };
  let edges = new Map<string, Edge>(), current = -1, chimney = false;
  const zinc = new THREE.Color(0x868d90), attic = new THREE.Color(0x9a9d9c), brick = [0x8d5140, 0xb9b1a3, 0x7b4a3c].map((c) => new THREE.Color(c)), wood = [0xe8e4da, 0x6a4a34, 0xd8d2c4].map((c) => new THREE.Color(c));
  /** Turns the edges of one roof into overhanging eaves with gutters, ridge tiles, flat-roof rims and a chimney. */
  function finishRoof() {
    for (const e of edges.values()) {
      const d = e.b.clone().sub(e.a), L = d.length(); if (L < .4) continue; const ch = chunkAt(e.a.x, e.a.z), dir = d.clone().divideScalar(L), level = Math.abs(d.y) < .15;
      if (e.hit === 2) {
        const top = (e.a.y + e.b.y) / 2; if (e.flat || top < e.mid.y + .15) continue; // ridge or hip
        const side = new THREE.Vector3(-dir.z, 0, dir.x).normalize(), ring = [-1, -.6, 0, .6, 1].map((t) => side.clone().multiplyScalar(t * .15).add(new THREE.Vector3(0, .1 * (1 - t * t) - .005, 0)));
        for (let i = 0; i < 4; i++) quad(ch, e.a.clone().add(ring[i]), e.b.clone().add(ring[i]), e.b.clone().add(ring[i + 1]), e.a.clone().add(ring[i + 1]), e.col.clone().multiplyScalar(.8));
        if (!chimney && level && L > 2.6 && (B[e.bi * 4 + 1] & 255) === 0) {
          chimney = true; const c = e.a.clone().addScaledVector(d, .3 + (e.bi % 5) * .1).add(new THREE.Vector3(side.x * .3, .25, side.z * .3)), g = box(.52, 1.7, .46, 0, 0, 0), ga = g.attributes, bc = brick[e.bi % 3], yaw = Math.atan2(-dir.z, dir.x), cap = box(.64, .07, .58, 0, .88, 0), pot = tube([0, .9, 0], [0, 1.12, 0], .09, 0xffffff, .08, 8);
          for (const [h, col] of [[g, bc], [cap, zinc], [pot, brick[0]]] as const) { h.rotateY(yaw).translate(c.x, c.y, c.z); const hp = h.attributes.position, hn = h.attributes.normal; for (let i = 0; i < hp.count; i++) put(ch, [new THREE.Vector3().fromBufferAttribute(hp, i)], [0], new THREE.Vector3().fromBufferAttribute(hn, i), col, () => [0, 0, 0, 0], [T.Metal, 0]); } void ga;
        }
        continue;
      }
      const o = new THREE.Vector3(-dir.z, 0, dir.x).normalize(); if (o.dot(e.mid.clone().sub(e.a)) > 0) o.negate();
      if (e.flat) { // raised metal rim
        const a = e.a.clone().addScaledVector(o, .06), b = e.b.clone().addScaledVector(o, .06), i1 = a.clone().addScaledVector(o, -.3), i2 = b.clone().addScaledVector(o, -.3), y = (p: V3, h: number) => p.clone().setY(p.y + h), F = (p: V3, r: V3, s: V3, t: V3) => { const n = r.clone().sub(p).cross(t.clone().sub(p)); n.dot(o) + n.y >= 0 ? quad(ch, p, r, s, t, attic) : quad(ch, t, s, r, p, attic); };
        F(y(a, -.12), y(b, -.12), y(b, .22), y(a, .22)); F(y(a, .22), y(b, .22), y(i2, .22), y(i1, .22)); continue;
      }
      const isEave = level && e.a.y < e.mid.y, w = isEave ? .45 : .2, fall = -(e.n.x * o.x + e.n.z * o.z) / Math.max(.2, e.n.y) * w, ext = isEave ? .18 : .05;
      const a = e.a.clone().addScaledVector(dir, -ext), b = e.b.clone().addScaledVector(dir, ext), out = o.clone().multiplyScalar(w).add(new THREE.Vector3(0, fall, 0)), lift = new THREE.Vector3(0, .025, 0), t = new THREE.Vector3(0, -.17, 0);
      let [p, r] = [a, b]; if (r.clone().sub(p).cross(out).y < 0) [p, r] = [r, p]; const p2 = p.clone().add(out), r2 = r.clone().add(out);
      const n = r.clone().sub(p).cross(out).normalize(); if (n.y < 0) n.negate(); put(ch, [p, r, r2, p2].map((k) => k.clone().add(lift)), [0, 1, 2, 0, 2, 3], n, e.col, e.frame, [T.Pitched, 0]);
      const wd = wood[e.bi % 3]; quad(ch, p2.clone().add(t), p2.clone().add(lift), r2.clone().add(lift), r2.clone().add(t), wd); quad(ch, p.clone().add(t), p2.clone().add(t), r2.clone().add(t), r.clone().add(t), wd);
      if (isEave && L > 2) { const g = [0, 1, 2, 3, 4].map((i) => { const u = Math.PI * i / 4; return o.clone().multiplyScalar(.075 - .075 * Math.cos(u)).add(new THREE.Vector3(0, -.075 * Math.sin(u) + .01, 0)); }); for (let i = 0; i < 4; i++) quad(ch, p2.clone().add(g[i]), p2.clone().add(g[i + 1]), r2.clone().add(g[i + 1]), r2.clone().add(g[i]), zinc); }
    }
    edges = new Map(); chimney = false;
  }

  // roof windows and satellite dishes, by chance
  const glassC = new THREE.Color(0x11171b), frameC = new THREE.Color(0x4b4f52), dishC = [0xd9dbda, 0x8f9496, 0x6d4438].map((c) => new THREE.Color(c)), SAT = new THREE.Vector3(.22, .55, .8).normalize();
  const loose = (ch: Chunk, g: THREE.BufferGeometry, m: THREE.Matrix4, col: THREE.Color) => { const k = g.index ? g.toNonIndexed() : g; k.applyMatrix4(m); const p = k.attributes.position, n = k.attributes.normal; put(ch, Array.from({ length: p.count }, (_, i) => new THREE.Vector3().fromBufferAttribute(p, i)), Array.from({ length: p.count }, (_, i) => i), up, col, none, [T.Metal, 0]); const at = ch.main.n.length - p.count * 4; for (let i = 0; i < p.count; i++) { ch.main.n[at + i * 4] = n.getX(i) * 127; ch.main.n[at + i * 4 + 1] = n.getY(i) * 127; ch.main.n[at + i * 4 + 2] = n.getZ(i) * 127; } };
  function roofBits(ch: Chunk, R: V3[], n: V3, tU: V3, tV: V3, contour: THREE.Vector2[], seed: number, home: boolean) {
    const inside = (p: V3, m: number) => { const u = p.dot(tU), v = p.dot(tV); return [[-m, -m], [m, -m], [m, m], [-m, m]].every(([a, b]) => { let c = false; for (let i = 0, j = contour.length - 1; i < contour.length; j = i++) { const A = contour[i], B2 = contour[j]; if (A.y > v + b !== B2.y > v + b && u + a < (B2.x - A.x) * (v + b - A.y) / (B2.y - A.y) + A.x) c = !c; } return c; }); };
    const window = (p: V3, w: number, h: number) => { const basis = new THREE.Matrix4().makeBasis(tU, tV, n).setPosition(p); loose(ch, new THREE.BoxGeometry(w + .12, h + .12, .1), basis.clone().multiply(new THREE.Matrix4().makeTranslation(0, 0, .04)), frameC); loose(ch, new THREE.PlaneGeometry(w, h), basis.clone().multiply(new THREE.Matrix4().makeTranslation(0, 0, .096)), glassC); };
    const dish = (p: V3, c: number) => { const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), SAT), at = p.clone().add(new THREE.Vector3(0, .75, 0)); loose(ch, new THREE.CylinderGeometry(.022, .022, 1, 5), new THREE.Matrix4().makeTranslation(p.x, p.y + .35, p.z), zinc); const bowl = new THREE.SphereGeometry(.9, 14, 3, 0, Math.PI * 2, 0, .47).rotateX(-Math.PI / 2).translate(0, 0, .9); loose(ch, bowl, new THREE.Matrix4().compose(at, q, new THREE.Vector3(1, 1.08, 1)), dishC[c]); loose(ch, new THREE.CylinderGeometry(.012, .012, .5, 4).rotateX(1.0).translate(0, -.2, .24), new THREE.Matrix4().compose(at, q, new THREE.Vector3(1, 1, 1)), zinc); loose(ch, new THREE.BoxGeometry(.07, .07, .12).translate(0, -.02, .46), new THREE.Matrix4().compose(at, q, new THREE.Vector3(1, 1, 1)), attic); };
    const mid = R.reduce((s, p) => s.add(p), new THREE.Vector3()).divideScalar(R.length);
    if (!home || n.y < .5 || n.y > .96) return; const lo = Math.min(...contour.map((p) => p.x)), hi = Math.max(...contour.map((p) => p.x)), v0 = Math.min(...contour.map((p) => p.y)), v1 = Math.max(...contour.map((p) => p.y)), r = (k: number) => { const f = Math.sin(seed * 12.9898 + k * 78.233 + mid.x * 3.7) * 43758.5453; return f - Math.floor(f); }; if (hi - lo < 4 || v1 - v0 < 3) return;
    const place = (u: number, v: number) => { const d = R[0].clone(); return d.addScaledVector(tU, u - R[0].dot(tU)).addScaledVector(tV, v - R[0].dot(tV)); }, c = Math.floor(r(1) * 3.2); // none to three roof windows in a row
    for (let i = 0; i < c; i++) { const p = place(lo + (hi - lo) * (i + .5 + (r(4) - .5) * .4) / c, v0 + (v1 - v0) * (.5 + r(5) * .14)); if (inside(p, .75)) window(p, .72, 1.12); }
    if (r(2) < .3) { const p = place(lo + (hi - lo) * (.12 + r(3) * .76), v1 - .7 - r(6)); if (inside(p, .25)) dish(p, r(7) < .55 ? 1 : r(7) < .85 ? 0 : 2); }
  }

  // flat stand-ins for windows, shutters and doors, drawn while a block is far away
  const flat = (b: Bag, w: Win, dx: number, dy: number, hx: number, hy: number, z: number, type: T, col: THREE.Color) => { const c = w.o.clone().addScaledVector(w.x, dx).addScaledVector(up, dy).addScaledVector(w.n, z), at = (s: number, t: number) => c.clone().addScaledVector(w.x, s * hx).addScaledVector(up, t * hy), k: V4[] = [[-hx, -hy, hx, hy], [hx, -hy, hx, hy], [hx, hy, hx, hy], [-hx, hy, hx, hy]]; let i = 0; fill(b, [at(-1, -1), at(1, -1), at(1, 1), at(-1, 1)], [0, 1, 2, 0, 2, 3], w.n, col, () => k[i++], [type, w.seed]); };
  const slabC = new THREE.Color(0xa9a7a0), shade = new THREE.Color(0x3a3c3e);
  function far(ch: Chunk, w: Win) {
    const b = ch.far; if (w.k === K.Plain || w.k === K.French || w.k === K.Open) flat(b, w, 0, 0, w.hx, w.hy, -.05, T.Pane, w.frame); if (w.k === K.Shut) flat(b, w, 0, 0, w.hx, w.hy, -.02, T.Shutter, w.shut);
    if (w.k === K.Open) for (const s of [-1, 1]) flat(b, w, s * (w.hx * 1.5 + .02), 0, w.hx * .5, w.hy, .04, T.Shutter, w.shut);
    if (w.k === K.Door) flat(b, w, 0, .04, w.hx, w.hy, .03, T.Door, DOORS[w.seed % DOORS.length]); if (w.k === K.Garage) flat(b, w, 0, 0, w.hx, w.hy, .03, T.Gate, GATES[w.seed % GATES.length]);
    if (w.k === K.Balcony) { const D = 1.35, c = parapet(w), P2 = (x: number, y: number, z: number) => w.o.clone().addScaledVector(w.x, x).addScaledVector(up, y).addScaledVector(w.n, z), side = (a: V3, b2: V3, c2: V3, d: V3, col: THREE.Color) => fill(b, [a, b2, c2, d], [0, 1, 2, 0, 2, 3], b2.clone().sub(a).cross(d.clone().sub(a)).normalize(), col, none, [T.Metal, 0]), X = w.hx;
      side(P2(-X, -.66, D), P2(X, -.66, D), P2(X, .5, D), P2(-X, .5, D), c); side(P2(X, -.66, D), P2(X, -.66, 0), P2(X, .5, 0), P2(X, .5, D), c); side(P2(-X, -.66, 0), P2(-X, -.66, D), P2(-X, .5, D), P2(-X, .5, 0), c); side(P2(-X, -.66, 0), P2(X, -.66, 0), P2(X, -.66, D), P2(-X, -.66, D), shade); side(P2(-X, -.5, D), P2(X, -.5, D), P2(X, -.5, 0), P2(-X, -.5, 0), slabC); }
  }

  let v = 0, wi = 0, budget = performance.now();
  for (let i = 0; i < nP; i++) {
    if (performance.now() - budget > 40) { await new Promise((r) => setTimeout(r)); budget = performance.now(); } // keep the loading screen alive
    const starts: number[] = [], counts: number[] = [], first = i * 6; do { starts.push(v); counts.push(P[i * 6]); v += P[i * 6] * 3; i++; } while (i < nP && P[i * 6 + 1] & 2); i--;
    const isRoof = !!(P[first + 1] & 1), bi = P[first + 2], nw = P[first + 3], base = B[bi * 4] / q, cls = B[bi * 4 + 1] & 255, seed = B[bi * 4 + 1] >> 8, w0 = wi; wi += nw;
    if (bi !== current) { finishRoof(); current = bi; }
    const rings = starts.map((s, r) => { const a: V3[] = []; for (let k = 0; k < counts[r]; k++) a.push(new THREE.Vector3(V[s + k * 3] / q, V[s + k * 3 + 1] / q, V[s + k * 3 + 2] / q)); return a; }), R = rings[0], n = new THREE.Vector3();
    for (let k = 0; k < R.length; k++) { const a = R[k], b = R[(k + 1) % R.length]; n.x += (a.y - b.y) * (a.z + b.z); n.y += (a.z - b.z) * (a.x + b.x); n.z += (a.x - b.x) * (a.y + b.y); }
    if (n.length() < .02) continue; n.normalize(); if (isRoof && n.y < 0) n.negate();
    const color = rgb(P[first + 4] & 255, P[first + 4] >> 8, P[first + 5]), ch = chunkAt(R[0].x, R[0].z), isFlat = isRoof && n.y > .985, tU = isFlat ? new THREE.Vector3(1, 0, 0) : up.clone().cross(n).normalize(), tV = n.clone().cross(tU);
    let lo = 1e9, hi = -1e9, eave = 1e9; for (const p of R) { const d = p.dot(tU); lo = Math.min(lo, d); hi = Math.max(hi, d); if (p.y > base + 1.5) eave = Math.min(eave, p.y - base); } if (eave > 1e8) eave = 0;
    const L = hi - lo, frame = (p: V3): V4 => isRoof ? [p.dot(tU), p.dot(tV), 0, 0] : [p.dot(tU) - lo, p.y - base, L, eave], d2 = isRoof ? (p: V3) => new THREE.Vector2(p.dot(tU), p.dot(tV)) : (p: V3) => new THREE.Vector2(p.dot(tU) - lo, p.y - base), contour = R.map(d2), inner = rings.slice(1).map((r) => r.map(d2)), all = rings.flat(), type = isRoof ? (isFlat ? T.Flat : T.Pitched) : T.Wall;
    const face = (pts: V3[], tris: number[][]) => tris.flatMap(([a, b, c]) => pts[b].clone().sub(pts[a]).cross(pts[c].clone().sub(pts[a])).dot(n) >= 0 ? [a, b, c] : [a, c, b]), solid = face(all, THREE.ShapeUtils.triangulateShape(contour, inner)); for (const k of solid) collide.push(all[k].x, all[k].y, all[k].z);
    if (!nw) put(ch, all, solid, n, color, frame, [type, seed]);
    else {
      const o0 = R[0].clone(), at = (u: number, y: number) => o0.clone().addScaledVector(tU, u - contour[0].x).addScaledVector(tV, (y - contour[0].y) / Math.max(.5, tV.y)), holes: THREE.Vector2[][] = [], pts = [...all], shut = rgb(B[bi * 4 + 2] & 255, B[bi * 4 + 2] >> 8 & 255, B[bi * 4 + 3]), fr = FRAMES[seed % FRAMES.length];
      for (let k = w0; k < wi; k++) {
        const [u, y, w, h] = [0, 1, 2, 3].map((j) => W[k * 5 + j] / 100), kind = (W[k * 5 + 4] & 255) as K, hx = w / 2, hy = h / 2, o = at(u, y); if (kind <= K.French) { const c = [[-1, -1], [1, -1], [1, 1], [-1, 1]]; holes.push(c.map(([s, t]) => new THREE.Vector2(u + s * hx, y + t * hy))); for (const [s, t] of c) pts.push(at(u + s * hx, y + t * hy)); }
        if (kind === K.Garage) o.y = Math.max(o.y, heightAt(o.x + n.x, o.z + n.z) + hy); const x: Win = { k: kind, o, x: tU, n: new THREE.Vector3(n.x, 0, n.z).normalize(), hx, hy, seed: W[k * 5 + 4] >> 8, wall: color, shut, frame: fr, home: cls === 0 }; ch.wins.push(x); far(ch, x);
      }
      put(ch, pts, face(pts, THREE.ShapeUtils.triangulateShape(contour, [...inner, ...holes])), n, color, frame, [type, seed]);
    }
    if (isRoof && !isFlat) roofBits(ch, R, n, tU, tV, contour, seed, cls === 0);
    if (isRoof) {
      if (cls === 3) for (const p of R) { const m = R.reduce((s, t) => s.add(t), new THREE.Vector3()).divideScalar(R.length), c = p.clone().lerp(m, .06), g = heightAt(c.x, c.z); for (const [dx, dz, ex, ez] of [[-.06, -.06, .06, -.06], [.06, -.06, .06, .06], [.06, .06, -.06, .06], [-.06, .06, -.06, -.06]]) quad(ch, new THREE.Vector3(c.x + dx, g, c.z + dz), new THREE.Vector3(c.x + ex, g, c.z + ez), new THREE.Vector3(c.x + ex, p.y, c.z + ez), new THREE.Vector3(c.x + dx, p.y, c.z + dz), zinc); }
      const mid = R.reduce((s, p) => s.add(p), new THREE.Vector3()).divideScalar(R.length), key = (p: V3) => `${Math.round(p.x * 12)},${Math.round(p.y * 12)},${Math.round(p.z * 12)}`;
      for (let k = 0; k < R.length; k++) { const a = R[k], b = R[(k + 1) % R.length], [ka, kb] = [key(a), key(b)], id = ka < kb ? ka + kb : kb + ka, e = edges.get(id); if (e) { e.hit = 2; e.mid.lerp(mid, .5); e.flat ||= isFlat; } else edges.set(id, { a, b, n: n.clone(), mid: mid.clone(), bi, hit: 1, col: color, flat: isFlat, frame }); } }
  }
  finishRoof();

  // one material per roof-photo tile
  const tiles = Array.from({ length: 25 }, (_, i) => ({ photo: { value: data.roofs }, rect: { value: new THREE.Vector3(-HALF, -HALF, 2000) }, state: 0, x: (i % 5) * TILE - HALF, z: Math.floor(i / 5) * TILE - HALF }));
  const mats = tiles.map((t) => {
    const m = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, shadowSide: THREE.DoubleSide });
    m.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, { uPhoto: t.photo, uRect: t.rect, uTiles: { value: S.tiles }, uPlaster: { value: S.plaster }, uAsphalt: { value: S.asphalt } });
      s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 wall, info; varying vec4 vWall; varying vec2 vInfo; varying vec3 vP, vNw;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvWall = wall; vInfo = info.xy; vP = position; vNw = normal;');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', FRAG_HEAD).replace('#include <color_fragment>', FRAG).replace('#include <roughnessmap_fragment>', 'float roughnessFactor = gRough;').replace('#include <normal_fragment_maps>', FRAG_NORMAL);
    }; return m;
  });
  const group = new THREE.Group(), list = [...chunks.values()];
  const solidMesh = (b: Bag, m: THREE.Material) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(b.p, 3)); g.setAttribute('normal', new THREE.BufferAttribute(new Int8Array(b.n), 4, true)); g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(b.c), 4, true)); g.setAttribute('wall', new THREE.Float32BufferAttribute(b.w, 4)); g.setAttribute('info', new THREE.BufferAttribute(new Uint8Array(b.f), 4)); g.setIndex(b.i); const o = new THREE.Mesh(g, m); o.receiveShadow = true; o.matrixAutoUpdate = false; group.add(o); return o; };
  let triangles = 0; for (const ch of list) { triangles += (ch.main.i.length + ch.far.i.length) / 3; ch.mesh = solidMesh(ch.main, mats[ch.tile]); ch.mesh.castShadow = true; if (ch.far.i.length) ch.panes = solidMesh(ch.far, mats[ch.tile]); ch.main = ch.far = new Bag(); }

  // --- parts that only exist close to the player ---
  const near = nearParts();
  function update(p: THREE.Vector3) {
    for (const ch of list) {
      const d = Math.hypot(Math.max(0, Math.abs(p.x - ch.x) - CHUNK / 2), Math.max(0, Math.abs(p.z - ch.z) - CHUNK / 2)), on = d < Q.near + (ch.on ? 12 : 0); if (on === !!ch.on) continue;
      ch.on = on; if (ch.panes) ch.panes.visible = !on; if (on) { ch.near ??= near.build(ch.wins); group.add(ch.near); } else if (ch.near) { group.remove(ch.near); near.drop(ch.near); ch.near = undefined; }
      if (on) break; // at most one new block per frame, so that riding stays smooth
    }
    if (Q.photo) tiles.forEach((t, i) => {
      const d = Math.hypot(Math.max(0, t.x - p.x, p.x - t.x - TILE), Math.max(0, t.z - p.z, p.z - t.z - TILE));
      if (d < 130 && t.state === 0) { t.state = 1; loadTexture(`world/photo/${i % 5}${Math.floor(i / 5)}.jpg`, { srgb: true }).then((x) => { t.photo.value = x; t.rect.value.set(t.x, t.z, TILE); t.state = 2; }).catch(() => { t.state = 3; }); }
      else if (d > 330 && t.state === 2) { t.photo.value.dispose(); t.photo.value = data.roofs; t.rect.value.set(-HALF, -HALF, 2000); t.state = 0; }
    });
  }
  return { group, collide: new Float32Array(collide), update, triangles };
}

const FRAMES = [0xeceae4, 0xeceae4, 0xf2f1ec, 0xeceae4, 0xe6e3da, 0x5d4030, 0xf0eee9, 0x474c50].map((c) => new THREE.Color(c)), DOORS = [0x4a2f1f, 0x2f4a3c, 0x6b2420, 0xd9d6cd, 0x32404d].map((c) => new THREE.Color(c)), GATES = [0xdedbd2, 0x8a6a4c, 0x9ba1a3].map((c) => new THREE.Color(c));
const parapet = (w: Win) => w.seed % 4 === 0 ? new THREE.Color(0x8fa3ad) : w.seed % 4 === 1 ? new THREE.Color(0x7a5a42) : w.wall.clone().lerp(new THREE.Color(0xe4e2dc), .5);

/**
 * Models that stretch without distorting: every corner is tied to a point of the opening (anchor, -1 to 1) plus a fixed distance
 * in metres, so frames, slats and sills keep their thickness whatever the size of the window.
 */
type A = [number, number]; const enum C { Own, Frame, Wall, Shut }
function slice(x0: A, x1: A, y0: A, y1: A, z0: number, z1: number, color: number, part: C = C.Own, tilt = 0) {
  const g = new THREE.BoxGeometry(1, 1, 1).toNonIndexed(), p = g.attributes.position, n = p.count, an = new Float32Array(n * 2), pt = new Float32Array(n).fill(part);
  for (let i = 0; i < n; i++) { const X = p.getX(i) < 0 ? x0 : x1, Y = p.getY(i) < 0 ? y0 : y1, z = p.getZ(i) < 0 ? z0 : z1; an[i * 2] = X[0]; an[i * 2 + 1] = Y[0]; p.setXYZ(i, X[1], Y[1] + (tilt ? (z - z0) * tilt : 0), z); }
  g.setAttribute('anchor', new THREE.BufferAttribute(an, 2)); g.setAttribute('part', new THREE.BufferAttribute(pt, 1)); return tint(g, color);
}
const ring = (x0: A, x1: A, y0: A, y1: A, t: number, z0: number, z1: number, color: number, part: C) => { const i = (a: A, d: number): A => [a[0], a[1] + d]; return [slice(x0, x1, i(y1, -t), y1, z0, z1, color, part), slice(x0, x1, y0, i(y0, t), z0, z1, color, part), slice(x0, i(x0, t), i(y0, t), i(y1, -t), z0, z1, color, part), slice(i(x1, -t), x1, i(y0, t), i(y1, -t), z0, z1, color, part)]; };
const join = (p: THREE.BufferGeometry[]) => { const g = merge(p, true); g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 5); return g; };
/** Recessed window: plastered reveal, frame, `n` sashes, handle and a metal sill. Without a sill it is a French window with a threshold. */
function windowModel(n: number, french: boolean) {
  const D = -.17, p = [slice([-1, -.006], [-1, 0], [-1, 0], [1, 0], D, 0, 0, C.Wall), slice([1, 0], [1, .006], [-1, 0], [1, 0], D, 0, 0, C.Wall), slice([-1, 0], [1, 0], [1, 0], [1, .006], D, 0, 0, C.Wall), slice([-1, 0], [1, 0], [-1, -.006], [-1, 0], D, 0, 0x9b9990), ...ring([-1, 0], [1, 0], [-1, 0], [1, 0], .055, D, D + .07, 0, C.Frame)];
  for (let i = 0; i < n; i++) { const a: A = [-1 + 2 * i / n, i ? .004 : .038], b: A = [-1 + 2 * (i + 1) / n, i < n - 1 ? -.004 : -.038]; p.push(...ring(a, b, [-1, .038], [1, -.038], .062, D + .02, D + .092, 0, C.Frame)); const hs: A = i % 2 ? [a[0], a[1] + .02] : [b[0], b[1] - .042]; p.push(slice(hs, [hs[0], hs[1] + .022], [0, french ? -.1 : -.06], [0, french ? .04 : .07], D + .092, D + .125, 0xb8bbbc)); if (french) p.push(slice(a, b, [-1, .1], [-1, .24], D + .03, D + .085, 0, C.Frame)); }
  if (!french) { p.push(slice([-1, -.05], [1, .05], [-1, -.022], [-1, .006], -.08, .055, 0xa9adae, C.Own, -.12)); for (const s of [-1, 1]) p.push(slice([s, s * .05 - .008], [s, s * .05 + .008], [-1, -.03], [-1, .035], -.03, .055, 0xa9adae)); } return join(p);
}
/** A pair of louvred shutters: open beside the window, or closed in front of it. */
function shutterModel(open: boolean) {
  const p: THREE.BufferGeometry[] = []; for (const s of [-1, 1]) {
    const [a, b]: [A, A] = open ? s < 0 ? [[-2, -.01], [-1, -.03]] : [[1, .03], [2, .01]] : s < 0 ? [[-1, .008], [0, -.004]] : [[0, .004], [1, -.008]], z = open ? .022 : -.05, y0: A = [-1, .01], y1: A = [1, -.01]; p.push(...ring(a, b, y0, y1, .058, z, z + .038, 0, C.Shut), slice([a[0], a[1] + .058], [b[0], b[1] - .058], [0, -.03], [0, .03], z, z + .038, 0, C.Shut), slice([a[0], a[1] + .05], [b[0], b[1] - .05], [-1, .05], [1, -.05], z + .006, z + .012, 0, C.Shut));
    for (let i = 1; i < 22; i++) { const t = -1 + 2 * i / 22; if (Math.abs(t) < .04) continue; p.push(slice([a[0], a[1] + .052], [b[0], b[1] - .052], [t * .94, -.022], [t * .94, -.012], z + .008, z + .036, 0, C.Shut, -.9)); }
    const h = open ? (s < 0 ? b : a) : s < 0 ? a : b; for (const t of [-.72, .72]) p.push(slice([h[0], h[1] - .03], [h[0], h[1] + .03], [t, -.014], [t, .014], z + .03, z + .048, 0x1c1c1c)); }
  if (!open) p.push(slice([-1, -.006], [-1, 0], [-1, 0], [1, 0], -.17, 0, 0, C.Wall), slice([1, 0], [1, .006], [-1, 0], [1, 0], -.17, 0, 0, C.Wall), slice([-1, 0], [1, 0], [1, 0], [1, .006], -.17, 0, 0, C.Wall), slice([-1, 0], [1, 0], [-1, 0], [1, 0], -.17, -.15, 0x0c0d0e), slice([-1, -.05], [1, .05], [-1, -.022], [-1, .006], -.08, .055, 0xa9adae, C.Own, -.12)); return join(p);
}
const trimModel = () => join(ring([-1, -.13], [1, .13], [-1, -.03], [1, .13], .13, -.004, .014, 0, C.Shut));
/** Balcony 1.35 m deep. style 0 metal panels, 1 wooden boards, 2 solid parapet, 3 steel bars. */
function balconyModel(style: number, n: number) {
  const D = 1.35, steel = 0x70777a, p = [slice([-1, 0], [1, 0], [0, -.66], [0, -.5], 0, D, 0xb5b3ac)]; if (style === 2) { p.push(slice([-1, 0], [1, 0], [0, -.5], [0, .5], D - .12, D, 0, C.Shut), slice([-1, 0], [-1, .12], [0, -.5], [0, .5], 0, D - .12, 0, C.Shut), slice([1, -.12], [1, 0], [0, -.5], [0, .5], 0, D - .12, 0, C.Shut), slice([-1, -.02], [1, .02], [0, .5], [0, .53], D - .14, D + .02, 0x8d9294)); return join(p); }
  p.push(slice([-1, 0], [1, 0], [0, .46], [0, .51], D - .06, D - .01, steel)); for (const s of [-1, 1]) { const o = s < 0 ? 0 : -.05; p.push(slice([s, o], [s, o + .05], [0, .46], [0, .51], 0, D - .06, steel)); for (const z of [.02, D - .06]) p.push(slice([s, o], [s, o + .05], [0, -.5], [0, .46], z, z + .05, steel)); }
  const m = style === 3 ? n * 9 : style === 1 ? n * 7 : n, w = 2 / m; for (let i = 0; i < m; i++) { const a = -1 + i * w, g = style === 3 ? 0 : .012; style === 3 ? p.push(slice([a + w / 2, -.007], [a + w / 2, .007], [0, -.42], [0, .46], D - .045, D - .03, steel)) : p.push(slice([a, g], [a + w, -g], [0, -.44], [0, .4], D - .03, D - .008, 0, C.Shut)); }
  for (const s of [-1, 1]) { const o = s < 0 ? .012 : -.034; if (style === 3) for (let i = 1; i < 11; i++) p.push(slice([s, o], [s, o + .014], [0, -.42], [0, .46], i * .118, i * .118 + .014, steel)); else p.push(slice([s, o], [s, o + .022], [0, -.44], [0, .4], .08, D - .07, 0, C.Shut)); } return join(p);
}
/** Low railing in front of a French window without a balcony. */
const railModel = () => { const s = 0x3b4043, p = [slice([-1, -.05], [1, .05], [-1, .98], [-1, 1.02], .02, .06, s), slice([-1, -.05], [1, .05], [-1, .1], [-1, .13], .025, .055, s)]; for (let i = 0; i <= 14; i++) p.push(slice([-1 + i / 7, -.007], [-1 + i / 7, .007], [-1, .1], [-1, 1], .034, .048, s)); return join(p); };

function nearParts() {
  const code = (s: THREE.WebGLProgramParametersWithUniforms, col: boolean) => { s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>\nattribute vec2 anchor, aHalf; attribute float part; ${col ? 'attribute vec3 cFrame, cWall, cShut;' : ''}`).replace('#include <begin_vertex>', 'vec3 transformed = vec3(anchor * aHalf + position.xy, position.z);'); if (col) s.vertexShader = s.vertexShader.replace('#include <color_vertex>', '#include <color_vertex>\nvColor.rgb = part < .5 ? color.rgb : part < 1.5 ? cFrame : part < 2.5 ? cWall : cShut;'); };
  const sliced = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .55 }); sliced.onBeforeCompile = (s) => code(s, true); const depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking }); depth.onBeforeCompile = (s) => code(s, false);
  const plain = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .55 }), glass = glassMaterial(), pane = new THREE.PlaneGeometry(2, 2).translate(0, 0, -.1); pane.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 3);
  const cache = new Map<string, THREE.BufferGeometry>(), get = (k: string, f: () => THREE.BufferGeometry) => { if (!cache.has(k)) cache.set(k, f()); return cache.get(k)!; }, doors = DOORS.map((c) => doorGeometry(c.getHex())), gates = GATES.map((c) => garageGeometry(c.getHex()));
  function build(wins: Win[]) {
    const g = new THREE.Group(), sets = new Map<string, Win[]>(), add = (k: string, w: Win) => { const s = sets.get(k); s ? s.push(w) : sets.set(k, [w]); };
    for (const w of wins) {
      if (w.k === K.Door) { add(`door${w.seed % doors.length}`, w); continue; } if (w.k === K.Garage) { add(`gate${w.seed % gates.length}`, w); continue; } if (w.k === K.Balcony) { add(`balcony${w.seed % 4},${Math.max(2, Math.min(9, Math.round(w.hx * 2 / .95)))}`, w); continue; }
      if (w.k === K.Shut) { add('shut', w); continue; } add(`window${w.hx > .98 ? 3 : w.hx > .47 ? 2 : 1},${w.k === K.French ? 1 : 0}`, w); add('glass', w); if (w.k === K.Open) add('open', w); else if (w.home && w.k === K.Plain && w.shut.r + w.frame.g * 3.1 + w.wall.b * 7 - Math.floor(w.shut.r + w.frame.g * 3.1 + w.wall.b * 7) < .4) add('trim', w);
      if (w.k === K.French && !wins.some((b) => b.k === K.Balcony && b.n.dot(w.n) > .9 && Math.abs(b.o.y - w.o.y + .6) < 1 && Math.hypot(b.o.x - w.o.x, b.o.z - w.o.z) < b.hx) && w.o.y - w.hy - heightAt(w.o.x + w.n.x, w.o.z + w.n.z) > 1.2) add('rail', w);
    }
    const m = new THREE.Matrix4(), s1 = new THREE.Vector3();
    for (const [k, s] of sets) {
      const name = /^[a-z]+/.exec(k)![0], [a, b] = k.slice(name.length).split(',').map(Number), size = name === 'door' || name === 'gate';
      const base = name === 'door' ? doors[a] : name === 'gate' ? gates[a] : name === 'glass' ? pane : get(k, () => name === 'window' ? windowModel(a, !!b) : name === 'open' ? shutterModel(true) : name === 'shut' ? shutterModel(false) : name === 'trim' ? trimModel() : name === 'rail' ? railModel() : balconyModel(a, b));
      const o = new THREE.InstancedMesh(size ? base : base.clone(), size ? plain : name === 'glass' ? glass : sliced, s.length), half = new Float32Array(s.length * 2), seeds = new Float32Array(s.length), cols = [0, 1, 2].map(() => new Float32Array(s.length * 3));
      s.forEach((w, i) => { const pos = w.o.clone(); if (size) pos.addScaledVector(new THREE.Vector3(0, 1, 0), -w.hy); m.makeBasis(w.x, new THREE.Vector3(0, 1, 0), w.n).setPosition(pos); if (size) m.scale(s1.set(w.hx * 2 / (name === 'gate' ? 2.5 : 1.08), w.hy * 2 / (name === 'gate' ? 2.14 : 2.2), 1)); o.setMatrixAt(i, m); half[i * 2] = w.hx; half[i * 2 + 1] = w.hy; seeds[i] = w.seed; w.frame.toArray(cols[0], i * 3); w.wall.toArray(cols[1], i * 3); (name === 'balcony' ? parapet(w) : name === 'trim' ? w.wall.clone().lerp(new THREE.Color(0xefece4), .7) : w.shut).toArray(cols[2], i * 3); });
      if (!size) { const q = o.geometry, at = (n: string, d: Float32Array, c: number) => q.setAttribute(n, new THREE.InstancedBufferAttribute(d, c)); at('aHalf', half, 2); if (name === 'glass') at('seed', seeds, 1); else { at('cFrame', cols[0], 3); at('cWall', cols[1], 3); at('cShut', cols[2], 3); o.customDepthMaterial = depth; } }
      o.receiveShadow = true; o.castShadow = name === 'door' || name === 'balcony' || name === 'open'; g.add(o);
    } return g;
  }
  return { build, drop: (g: THREE.Group) => g.traverse((o) => { if (o instanceof THREE.InstancedMesh) { o.dispose(); if (o.material !== plain) o.geometry.dispose(); } }) };
}

/** Glass with a room behind it: walls, ceiling, curtains and sometimes a lowered roller blind. */
function glassMaterial(single = false) {
  const m = new THREE.MeshStandardMaterial({ color: 0x050607, roughness: .04, metalness: 0, envMapIntensity: 1.5 });
  m.onBeforeCompile = (s) => {
    if (single) s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nflat varying float vSeed; varying vec3 vDir; varying vec2 vQ, vHalf;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvSeed = uv.x; vQ = vec2(position.x, position.y); vHalf = vec2(-1.); mat3 wIm = mat3(modelMatrix); vec3 wq = (modelMatrix * vec4(position, 1.)).xyz - cameraPosition; vDir = vec3(dot(wq, wIm[0]), dot(wq, wIm[1]), dot(wq, wIm[2]));');
    else s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute float seed; attribute vec2 aHalf; flat varying float vSeed; varying vec3 vDir; varying vec2 vQ, vHalf;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>\nvSeed = seed; vHalf = aHalf - .05; vQ = position.xy * vHalf; transformed = vec3(vQ, position.z); vec3 wq = (instanceMatrix * vec4(transformed, 1.)).xyz - cameraPosition; mat3 wIm = mat3(instanceMatrix); vDir = vec3(dot(wq, wIm[0]), dot(wq, wIm[1]), dot(wq, wIm[2]));`);
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nflat varying float vSeed; varying vec3 vDir; varying vec2 vQ, vHalf; float h1(float n) { return fract(sin(n * 91.17) * 4731.3); }')
      .replace('#include <roughnessmap_fragment>', `float roughnessFactor = roughness; vec3 room = vec3(0.);
        { vec2 vHf = vHalf.x < 0. ? vec2(.5, .65) : vHalf, vq = vHalf.x < 0. ? vec2(0., 0.) : vQ; vec3 d = normalize(vDir); float r1 = h1(vSeed + 1.), r2 = h1(vSeed + 2.), r3 = h1(vSeed + 3.); vec3 hf = vec3(vHf.x + .8, 1.25, 3.2), o = vHalf.x < 0. ? vec3((h1(vSeed) - .5) * .5, 0., 0.) : vec3(vq, 0.); vec3 inv = 1. / vec3(abs(d.x) < 1e-4 ? 1e-4 : d.x, abs(d.y) < 1e-4 ? 1e-4 : d.y, min(d.z, -1e-3));
          float tx = ((d.x > 0. ? hf.x : -hf.x) - o.x) * inv.x, ty2 = ((d.y > 0. ? hf.y : -hf.y) - o.y) * inv.y, tz = -hf.z * inv.z, t = min(tx, min(ty2, tz)); vec3 h = o + d * t; float depth = -h.z / hf.z;
          vec3 wc = mix(vec3(.62, .57, .48), mix(vec3(.45, .52, .5), vec3(.6, .45, .38), r1), r2); vec3 c = t == ty2 ? (d.y > 0. ? vec3(.68) : vec3(.24, .16, .10)) : wc * (t == tz ? .85 : .7);
          if (t == tz) { vec2 q = h.xy - vec2(r3 - .5, .25); c = mix(c, mix(vec3(.18, .25, .3), vec3(.5, .3, .15), r1), step(abs(q.x), .35) * step(abs(q.y), .25)); c = mix(c, vec3(.16, .11, .08), step(h.y, -.45) * step(abs(h.x + r3 - .5), .7)); }
          room = c * mix(.26, .035, sqrt(depth)); if (r3 > .86) room += c * vec3(1., .72, .38) * .55 * (1. - depth * .5);
          float cur = smoothstep(.62, .66, abs(vq.x) / vHf.x + .12 * sin(vq.y * 2. + vSeed)); vec3 cc = mix(vec3(.62, .6, .54), vec3(.4, .43, .42), r2) * (.62 + .38 * sin(vq.x * 62.)); if (r1 > .3 && vHalf.x > 0.) room = mix(room, cc * .5, cur);
          float net = h1(vSeed + 7.); if (net > .42 && vHalf.x > 0.) room = mix(room, vec3(.56, .56, .53) * (.84 + .16 * sin(vq.x * 47. + sin(vq.x * 9.) * 2.)), .72 * (net > .85 ? step(vq.y, 0.) : 1.)); // net curtains, some only across the lower half
          float drop = r2 > .72 && vHalf.x > 0. ? r3 * .9 : 0.; if ((vHf.y - vq.y) / (2. * vHf.y) < drop) { float sl = fract(vq.y / .052); room = vec3(.46, .45, .42) * (.45 + .55 * smoothstep(0., .35, sl)); roughnessFactor = .6; } }`)
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += room;')
      .replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\nmaterial.specularColor = material.specularColorBlended = vec3(.115);')
      .replace('#include <opaque_fragment>', 'outgoingLight = min(outgoingLight, vec3(2.6));\n#include <opaque_fragment>'); // the mirrored sun may shine, but not flare; two panes mirror more than one surface
  };
  return m;
}
function doorGeometry(color: number) {
  const F = 0xe6e3db, p = [box(1.0, 2.1, .05, 0, 1.2, .01, color), box(.08, 2.24, .1, -.54, 1.22, .03, F), box(.08, 2.24, .1, .54, 1.22, .03, F), box(1.16, .08, .1, 0, 2.3, .03, F), box(.34, 1.1, .02, .12, 1.5, .042, 0x1b2329), box(.38, .03, .03, .12, 2.06, .045, color), box(.38, .03, .03, .12, .94, .045, color), box(1.0, .1, .015, 0, .24, .04, 0x9aa0a2), tube([-.38, .8, .09], [-.38, 1.6, .09], .014, 0xc4c8ca, .014, 8), box(1.5, .15, .95, 0, .075, .5, 0x8f8b82), box(.62, .012, .4, 0, .157, .35, 0x3a3a38), box(1.75, .05, .95, 0, 2.62, .48, 0x565c60, .07), box(1.75, .09, .03, 0, 2.6, .95, 0x777d80), box(.28, .34, .11, .86, 1.45, .055, 0xc9ccca), box(.22, .02, .02, .86, 1.55, .115, 0x2a2d2f), box(.09, .16, .025, .76, 1.78, .013, 0xd5d8d9), tint(new THREE.SphereGeometry(.085, 12, 8).translate(-.8, 2.15, .12), 0xf7f1df)];
  for (const s of [-1, 1]) p.push(tube([s * .75, 2.25, .01], [s * .75, 2.62, .8], .014, 0x565c60, .014, 6)); for (let i = 0; i < 4; i++) p.push(box(.05, .012, .012, .82 + (i % 2) * .05, 1.5 - Math.floor(i / 2) * .05, .112, 0x8a8d8e)); return merge(p);
}
function garageGeometry(color: number) { const p = [box(2.45, 2.1, .02, 0, 1.06, .0, color), box(2.5, .06, .1, 0, 2.13, .0, 0xb9bbb8), box(.07, 2.15, .1, -1.25, 1.07, 0, 0xb9bbb8), box(.07, 2.15, .1, 1.25, 1.07, 0, 0xb9bbb8), box(.16, .04, .05, 0, .95, .07, 0x2b2b2b)]; for (let i = 0; i < 24; i++) p.push(box(.092, 2.08, .03, -1.18 + i * .1026, 1.05, .015 + (i % 2) * .012, color)); return merge(p); }
