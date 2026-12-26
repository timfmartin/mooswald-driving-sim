import * as THREE from 'three';
import { deckAt, deckHeight, heightAt, type Deck, type Flat, type WorldData } from './data';
import { box, merge, painted, tint, tube } from './shapes';
import type { Obstacle } from './street';
import { UNPACK } from './textures';

/** Markings, bridges, retaining walls, guard rails and traffic lights, all as measured in the aerial photo. */
type XZ = [number, number];
const pairs = (p: number[]): XZ[] => { const o: XZ[] = []; for (let i = 0; i + 1 < p.length; i += 2) o.push([p[i], p[i + 1]]); return o; };
/** Points along a line, at most `step` apart. */
function along(p: XZ[], step: number, closed = false): XZ[] {
  const o: XZ[] = [], n = p.length - (closed ? 0 : 1);
  for (let i = 0; i < n; i++) { const a = p[i], b = p[(i + 1) % p.length], k = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / step)); for (let t = 0; t < k; t++) o.push([a[0] + (b[0] - a[0]) * t / k, a[1] + (b[1] - a[1]) * t / k]); }
  if (!closed) o.push(p[p.length - 1]); return o;
}
/** To the right of the direction of travel, at each point. */
const rights = (p: XZ[], closed = false): XZ[] => p.map((_, i) => { const n = p.length, a = p[closed ? (i + n - 1) % n : Math.max(0, i - 1)], b = p[closed ? (i + 1) % n : Math.min(n - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [-(b[1] - a[1]) / l, (b[0] - a[0]) / l]; });
const surface = (x: number, z: number, up: number) => (up ? deckAt(x, z) : undefined) ?? heightAt(x, z);

/** A profile of [sideways, height] points drawn along a line; `base` gives the height there. Hard edges, both faces. */
function extrude(line: XZ[], base: number[], profile: XZ[], color: number, closed = false, tops?: number[]) {
  const R = rights(line, closed), pos: number[] = [], n = line.length, at = (i: number, [s, h]: XZ) => [line[i][0] + R[i][0] * s, tops && h > 0 ? tops[i] : base[i] + h, line[i][1] + R[i][1] * s];
  for (let i = 0; i < (closed ? n : n - 1); i++) { const j = (i + 1) % n; for (let k = 0; k + 1 < profile.length; k++) { const a = at(i, profile[k]), b = at(j, profile[k]), c = at(i, profile[k + 1]), d = at(j, profile[k + 1]); pos.push(...a, ...b, ...c, ...b, ...d, ...c); } }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.computeVertexNormals(); return tint(g, color);
}

/** Cast concrete with fine pores, joints between the panels and dark runs of water below the top edge. */
function concrete(pores: THREE.Texture) {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .92, side: THREE.DoubleSide });
  m.onBeforeCompile = (s) => {
    s.uniforms.uPores = { value: pores }; s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vP, vF;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvP = position; vF = normal;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec3 vP, vF; uniform sampler2D uPores; ${UNPACK}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 f = normalize(vF); vec2 q = abs(f.y) > .6 ? vP.xz : vec2(dot(vP.xz, normalize(vec2(-f.z, f.x) + 1e-5)), vP.y); vec3 a = pk(uPores, q / 2.3), b = pk(uPores, vec2(q.x / 9., q.y / 40.) + .2), c = pk(uPores, q.yx / 21.);
        float side = 1. - smoothstep(.5, .7, abs(f.y)), aa = fwidth(q.x) + .004, joint = side * (1. - smoothstep(.012, .012 + aa, abs(fract(q.x / 5.) - .5) * 5.)) * (1. - smoothstep(.02, .2, aa));
        diffuseColor.rgb *= (.8 + .32 * a.z) * (.84 + .32 * c.z) * mix(1., .72 + .5 * b.z, side) * (1. - .5 * joint);`);
  };
  return m;
}

export function buildRoads(data: WorldData, edge: (x: number, z: number) => number) {
  const S = data.surfaces, R = data.streets, group = new THREE.Group(), obstacles: Obstacle[] = [];
  /** Colour from the ground position, like the ground itself, so that a bridge and the road before it look the same. */
  const ground = (color: string, rough: number, extra: Partial<THREE.MeshStandardMaterialParameters> = {}) => {
    const m = new THREE.MeshStandardMaterial({ roughness: rough, ...extra });
    m.onBeforeCompile = (s) => {
      s.uniforms.uAsphalt = { value: S.asphalt }; s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vW;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvW = position.xz;');
      s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec2 vW; uniform sampler2D uAsphalt; ${UNPACK}\nvec2 gN;`)
        .replace('#include <map_fragment>', `vec3 as = pk(uAsphalt, vW / 3.1), as2 = pk(uAsphalt, vW.yx / 17.); gN = as.xy * .7; ${color}`)
        .replace('#include <normal_fragment_maps>', 'normal = normalize(normal + (viewMatrix * vec4(gN.x, 0., gN.y, 0.)).xyz);');
    };
    m.customProgramCacheKey = () => color; return m;
  };
  const offset = { polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 };
  const tar = ground('diffuseColor.rgb = vec3(.088, .089, .092) * (.35 + 1.35 * as.z) * (1.08 + smoothstep(.56, .6, as2.z) * .2);', .82, offset), slab = ground('diffuseColor.rgb = vec3(.36, .35, .33) * (.6 + .8 * as.z) * (.85 + .3 * as2.z);', .88, offset);
  // paint wears off where the stones of the asphalt stand out
  const white = ground('float worn = smoothstep(.62, .9, as.z + (as2.z - .5) * .5); diffuseColor.rgb = mix(vec3(.74, .735, .7), vec3(.2, .2, .2), worn * .75) * (.86 + .28 * as.z);', .62, { ...offset, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }), red = ground('diffuseColor.rgb = vec3(.36, .07, .05) * (.45 + 1.1 * as.z) * (.9 + .3 * as2.z);', .85, { ...offset, polygonOffsetFactor: -3, polygonOffsetUnits: -3 });
  const add = (g: THREE.BufferGeometry, m: THREE.Material, cast = false) => { const o = new THREE.Mesh(g, m); o.receiveShadow = true; o.castShadow = cast; o.matrixAutoUpdate = false; group.add(o); return o; };
  const flat = (f: Flat, y: (x: number, z: number) => number, flip = false) => {
    const n = f.xz.length / 2, pos = new Float32Array(n * 3), idx = flip ? f.idx.slice().reverse() : f.idx.slice(); for (let i = 0; i < n; i++) pos.set([f.xz[i * 2], y(f.xz[i * 2], f.xz[i * 2 + 1]), f.xz[i * 2 + 1]], i * 3);
    // triangles must look up (down when flipped), whichever way round they came
    for (let t = 0; t < idx.length; t += 3) { const [a, b, c] = [idx[t] * 2, idx[t + 1] * 2, idx[t + 2] * 2], q = (f.xz[b] - f.xz[a]) * (f.xz[c + 1] - f.xz[a + 1]) - (f.xz[b + 1] - f.xz[a + 1]) * (f.xz[c] - f.xz[a]); if (q > 0 !== flip) { const k = idx[t + 1]; idx[t + 1] = idx[t + 2]; idx[t + 2] = k; } }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeVertexNormals(); return g;
  };

  // ---------- markings, in squares of 200 m so that far ones are skipped ----------
  const cells = new Map<string, number[]>();
  for (const { w, up, p } of R.lines) {
    const pts = along(pairs(p), 1.5), n = rights(pts), [x, z] = pts[pts.length >> 1], key = `${Math.floor(x / 200)},${Math.floor(z / 200)}`, out = cells.get(key) ?? cells.set(key, []).get(key)!;
    const v = pts.map(([a, b], i) => [-1, 1].map((s) => { const X = a + n[i][0] * w / 2 * s, Z = b + n[i][1] * w / 2 * s; return [X, surface(X, Z, up) + .012, Z]; }));
    for (let i = 0; i + 1 < v.length; i++) out.push(...v[i][0], ...v[i][1], ...v[i + 1][0], ...v[i][1], ...v[i + 1][1], ...v[i + 1][0]);
  }
  for (const pos of cells.values()) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.computeVertexNormals(); add(g, white); }
  for (const up of [0, 1]) { if (R.white[up].idx.length) add(flat(R.white[up], (x, z) => surface(x, z, up) + .012), white); if (R.red[up].idx.length) add(flat(R.red[up], (x, z) => surface(x, z, up) + .008), red); }

  // ---------- bridges ----------
  const solid: THREE.BufferGeometry[] = [], steel: THREE.BufferGeometry[] = [], CONCRETE = 0xaaa59b;
  const fence = (p: XZ[], y: number[], o: { posts: number; bars: number[]; top: number }) => {  // railing
    for (const h of [...o.bars, o.top]) steel.push(extrude(p, y, h === o.top ? [[-.03, h - .04], [.03, h - .04], [.03, h], [-.03, h], [-.03, h - .04]] : [[-.012, h - .025], [.012, h - .025], [.012, h], [-.012, h], [-.012, h - .025]], 0x8d959a));
    let s = 0; for (let i = 0; i < p.length; i++) { if (i) s += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); if (i && s < o.posts && i < p.length - 1) continue; s = 0; steel.push(box(.05, o.top, .05, p[i][0], y[i] + o.top / 2, p[i][1], 0x8d959a)); }
  };
  const block = (p: XZ[], y: number[], h: number) => { for (let i = 0; i + 1 < p.length; i += 4) { const a = p[i], b = p[Math.min(i + 4, p.length - 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]); if (l > .1) obstacles.push({ x: (a[0] + b[0]) / 2, y: y[i] + h / 2 - .1, z: (a[1] + b[1]) / 2, h, hx: .12, hz: l / 2, yaw: Math.atan2(b[0] - a[0], b[1] - a[1]) }); } };
  const bridge = (d: Deck, k: number) => {
    const y = (x: number, z: number) => deckHeight(d, x, z), THICK = 1.15; add(flat(d.road, y), tar); if (d.rest.idx.length) add(flat(d.rest, y), slab);
    for (const f of [d.road, d.rest]) if (f.idx.length) solid.push(tint(flat(f, (x, z) => y(x, z) - THICK, true), 0x7d7972));
    // sides and railings where there is air beside the deck
    let line = pairs(d.line); if (line.reduce((s, [x, z], i) => { const q = line[(i + 1) % line.length]; return s + x * q[1] - q[0] * z; }, 0) < 0) line = line.reverse();
    const rim = along(line, 1, true), N = rights(rim, true), side = d.line.length && inside(rim[0][0] + N[0][0] * .3, rim[0][1] + N[0][1] * .3) ? -1 : 1, open = rim.map(([x, z], i) => y(x, z) - heightAt(x + N[i][0] * side * .9, z + N[i][1] * side * .9) > 1);
    for (let i = 0; i < rim.length; i++) if (open[i] && !open[(i + rim.length - 1) % rim.length]) {
      const run: XZ[] = []; for (let j = i; run.length <= rim.length && open[j % rim.length]; j++) run.push(rim[j % rim.length]); if (run.length < 3) continue; if (side < 0) run.reverse();
      const h = run.map(([x, z]) => y(x, z)); solid.push(extrude(run, h, [[-.45, 0], [-.45, .16], [.12, .16], [.12, -.35], [0, -.35], [0, -THICK], [-.6, -THICK]], CONCRETE)); const r = rights(run), inner = run.map(([x, z], q) => [x - r[q][0] * .15, z - r[q][1] * .15] as XZ); fence(inner, h.map((v) => v + .16), { posts: 2, bars: [.3, .55, .8], top: 1.05 }); block(inner, h, 1.4);
    }
    // columns stand between the roads below
    if (k > 1) return; const c = line.reduce((s, p) => [s[0] + p[0] / line.length, s[1] + p[1] / line.length], [0, 0]); let ang = 0; { let xx = 0, xy = 0, zz = 0; for (const [x, z] of rim) { xx += (x - c[0]) ** 2; xy += (x - c[0]) * (z - c[1]); zz += (z - c[1]) ** 2; } ang = Math.atan2(2 * xy, xx - zz) / 2; }
    const u = [Math.cos(ang), Math.sin(ang)], v = [-u[1], u[0]], cross = rim.map(([x, z]) => (x - c[0]) * v[0] + (z - c[1]) * v[1]), half = (Math.max(...cross) - Math.min(...cross)) / 2;
    for (const o of half > 11 ? [-.72, -.24, .24, .72] : [0]) { let run: XZ[] = []; for (let t = -75; t <= 75; t += .5) {
      const x = c[0] + u[0] * t + v[0] * o * half, z = c[1] + u[1] * t + v[1] * o * half, top = deckAt(x, z), ok = top !== undefined && top - heightAt(x, z) > 4 && edge(x, z) > .9;
      if (ok) run.push([x, z]); if ((!ok || t === 75) && run.length) { const m = Math.max(1, Math.round(run.length / 2 / 15)); if (run.length > 2) for (let q = 0; q < m; q++) { const [px, pz] = run[Math.floor((q + .5) / m * run.length)], g = heightAt(px, pz), h = y(px, pz) - THICK; solid.push(tube([px, g - .3, pz], [px, h + .1, pz], .42, 0x9a968d, .42, 18)); obstacles.push({ x: px, y: (g + h) / 2, z: pz, r: .42, h: h - g }); } run = []; }
    } }
  };
  const inside = (x: number, z: number) => deckAt(x, z) !== undefined;
  R.decks.forEach(bridge);

  // ---------- retaining walls beside the underpass ----------
  for (const w of R.walls) {
    const p = along(pairs(w), 1), n = rights(p), foot = p.map(([x, z], i) => heightAt(x - n[i][0] * .9, z - n[i][1] * .9) - .3), top = p.map(([x, z], i) => { const h = heightAt(x + n[i][0] * 1.6, z + n[i][1] * 1.6), d = deckAt(x, z); return Math.max(foot[i] + .3, d !== undefined ? Math.min(h + .1, d - .3) : h + .14); });
    solid.push(extrude(p, foot, [[-.18, 0], [-.18, 1], [1.22, 1], [1.22, 0]], 0x9d988e, false, top));
    let run: XZ[] = [], h: number[] = []; const end = () => { if (run.length > 4) { fence(run, h, { posts: 2.5, bars: [.35, .7], top: 1.05 }); block(run, h, 1.3); } run = []; h = []; };
    p.forEach(([x, z], i) => { if (top[i] - foot[i] > 1.4 && deckAt(x, z) === undefined) { run.push([x + n[i][0] * .2, z + n[i][1] * .2]); h.push(top[i]); } else end(); }); end();
  }

  // ---------- guard rails ----------
  for (const { kind, p: flatP, up } of R.rails) {
    const p = pairs(flatP), y = p.map(([x, z], i) => surface(x, z, up[i]));
    if (kind === 'wall') { solid.push(extrude(p, y, [[-.3, 0], [-.3, .08], [-.13, .3], [-.09, .9], [.09, .9], [.13, .3], [.3, .08], [.3, 0]], 0xb3aea4)); block(p, y, 1); continue; }
    steel.push(extrude(p, y, [[-.02, .44], [-.09, .5], [-.09, .54], [-.02, .59], [-.09, .64], [-.09, .69], [-.02, .75]], 0xa6adb1)); for (let i = 0; i < p.length; i += 2) steel.push(box(.06, .72, .1, p[i][0] + .02, y[i] + .34, p[i][1], 0x8d9599)); block(p, y, .8);
  }
  if (solid.length) { const g = merge(solid.map((q) => { for (const k of Object.keys(q.attributes)) if (!['position', 'normal', 'color'].includes(k)) q.deleteAttribute(k); return q; }), true); add(g, concrete(S.asphalt), true); }
  if (steel.length) add(merge(steel, true), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .45, metalness: .55, side: THREE.DoubleSide }), true);

  // ---------- traffic lights: red, yellow, green; crossing directions take turns ----------
  const head = merge([tube([0, 0, 0], [0, 3.45, 0], .055, 0x7e868a, .05, 12), box(.3, .98, .2, 0, 3.05, .13, 0x1b1e20), box(.42, 1.12, .02, 0, 3.05, .03, 0x15181a), ...[0, 1, 2].map((i) => tint(new THREE.CylinderGeometry(.115, .125, .16, 16, 1, true, Math.PI / 2, Math.PI).rotateX(Math.PI / 2).translate(0, 3.35 - i * .3, .3), 0x1b1e20))], true);
  const n = R.lights.length, poles = new THREE.InstancedMesh(head, painted, n), lens = new THREE.InstancedMesh(new THREE.CircleGeometry(.1, 20), new THREE.MeshBasicMaterial({ toneMapped: false }), n * 3), M = new THREE.Matrix4(), Y = new THREE.Vector3(0, 1, 0), V = new THREE.Vector3(), I = new THREE.Vector3(1, 1, 1), T = new THREE.Quaternion();
  R.lights.forEach(([x, z, yaw, up], i) => {
    const y = surface(x, z, up); T.setFromAxisAngle(Y, yaw); poles.setMatrixAt(i, M.compose(V.set(x, y, z), T, I)); obstacles.push({ x, y: y + 1.6, z, r: .1, h: 3.2 });
    for (let k = 0; k < 3; k++) lens.setMatrixAt(i * 3 + k, M.compose(V.set(x + Math.sin(yaw) * .24, y + 3.35 - k * .3, z + Math.cos(yaw) * .24), T, I));
  });
  poles.castShadow = poles.receiveShadow = true; poles.computeBoundingSphere(); lens.computeBoundingSphere(); group.add(poles, lens);
  const on = [0xff2418, 0xffb000, 0x1fe07a].map((c) => new THREE.Color(c)), off = [0x2c0705, 0x2c2005, 0x052c16].map((c) => new THREE.Color(c)); let shown = -1;
  /** State of a light after `t` seconds, as bits: 1 red, 2 yellow, 4 green. */
  const state = (yaw: number, t: number) => { const c = (t + (Math.sin(2 * yaw) > 0 ? 0 : 22)) % 44; return c < 16 ? 4 : c < 19 ? 2 : c < 43 ? 1 : 3; };
  function update(t: number) {
    const step = Math.floor(t); if (step === shown || !n) return; shown = step;
    R.lights.forEach(([, , yaw], i) => { const b = state(yaw, step); for (let k = 0; k < 3; k++) lens.setColorAt(i * 3 + k, (b >> k & 1 ? on : off)[k]); }); lens.instanceColor!.needsUpdate = true;
  }
  update(0); return { group, obstacles, update, /** the same for light number `i` */ light: (i: number, t: number) => state(R.lights[i][2], Math.floor(t)) };
}
