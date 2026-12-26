import * as THREE from 'three';
import { seat, wheelGeometry, type Rim } from './wheels';
import { box, merge, tint, tube } from './shapes';

/**
 * The parked cars. pipeline/carbody.py builds each body as a mesh plus a small picture that holds distances to the edges of windows,
 * lamps, openings, gaps and dark trim, so edges stay crisp at any size. Here the halves are mirrored, wheels, cabin and plates
 * are added, and the materials read the picture. Faces +z, origin on the ground in the middle of the car.
 */
interface Pack { p: string; n: string; u: string; k: string; i: string; c: string; v: number; wide?: number }
interface CarFile { name: string; dim: [number, number, number]; r: number; axles: [number, number]; share: number; rim: Rim; plate: number[][]; paint?: number[]; seats: number; tall: number; chrome: number; box: number[]; screen: number[]; room: [number, number]; track: number; trackr: number; belt: number; roofw: number; trimcol?: number; near: Pack; far: Pack; tiny: Pack; parts: Pack }
export interface CarType { name: string; share: number; L: number; W: number; H: number; wheel: number; front: number; rear: number; /** middle of the front wheels, from the middle of the car */ track: number; rim: Rim }
export interface CarKit { type: CarType; near: THREE.BufferGeometry; pane: THREE.BufferGeometry; far: THREE.BufferGeometry; tiny: THREE.BufferGeometry; solid: THREE.Material; glass: THREE.Material; all: THREE.Material; paint: number[] }

export const COMMON = [0xe9e9e6, 0x14161a, 0x6f757b, 0x33383d, 0x1d3661, 0x8f1d1c, 0xb9bcbd, 0x1d3a30, 0x4c6d8c, 0x5a2a1c];
/** Numbers that are never issued: there is no district XX and no plate starts with a zero. */
const LETTERS = ['SI 079', 'MU 011', 'LA 004', 'TO 085', 'RX 031', 'AK 012', 'JR 066', 'PS 041', 'EV 009', 'UB 027', 'KL 030', 'WG 014', 'BS 077', 'DZ 062', 'RT 058', 'GN 022'];
/** Kinds of parts. The body itself is 0, its underside .4. */
const UNDER = 9, K = { Matt: 1, Metal: 2, Paint: 3, Chrome: 4, Lens: 5, Plate: 7, Tyre: 10, Rim: 11 };
// Attribute `live` of each car: turn of the wheels, angle of the front wheels, lamps that are lit (LIT in src/traffic.ts), number of the plate.

const bytes = (s: string) => { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return new Response(new Blob([a]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer(); };
function geometry(pos: Float32Array, nor: Float32Array, col: Float32Array, part: Float32Array, uv: Float32Array, idx: number[] | Uint32Array) {
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.BufferAttribute(nor, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setAttribute('part', new THREE.BufferAttribute(part, 1)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); g.setIndex(new THREE.BufferAttribute(idx instanceof Uint32Array ? idx : new Uint32Array(idx), 1)); return g;
}
/** Unpacks a stored half and adds its mirror image. `s` along the car becomes z. */
async function unpack(k: Pack, f: CarFile, parts: boolean) {
  const [pb, nb, tb, xb, ib] = await Promise.all([k.p, k.n, k.k, parts ? k.c : k.u, k.i].map(bytes)), P = new Uint16Array(pb), N = new Int8Array(nb), T = new Uint8Array(tb), U = parts ? null : new Uint16Array(xb), C = parts ? new Uint8Array(xb) : null, I = k.wide ? new Uint32Array(ib) : new Uint16Array(ib), n = k.v, L = f.dim[0], [bx, by, bz] = f.box;
  const pos = new Float32Array(n * 6), nor = new Float32Array(n * 6), col = new Float32Array(n * 6).fill(1), part = new Float32Array(n * 2), uv = new Float32Array(n * 4), idx: number[] = [], c = new THREE.Color();
  for (let i = 0; i < n; i++) for (const m of [0, 1]) { const o = (i + m * n) * 3, sx = m ? -1 : 1; pos[o] = sx * (parts ? P[i * 3] / 65535 * 2 * bx - bx : P[i * 3] / 65535 * bx); pos[o + 1] = P[i * 3 + 2] / 65535 * bz; pos[o + 2] = L / 2 - P[i * 3 + 1] / 65535 * by; nor[o] = sx * N[i * 3] / 127; nor[o + 1] = N[i * 3 + 2] / 127; nor[o + 2] = -N[i * 3 + 1] / 127; part[i + m * n] = parts ? T[i] % 16 : T[i] === 4 ? .5 : 0; if (U) { uv[(i + m * n) * 2] = U[i * 2] / 65535; uv[(i + m * n) * 2 + 1] = U[i * 2 + 1] / 65535; } if (C) { c.setRGB(C[i * 3] / 255, C[i * 3 + 1] / 255, C[i * 3 + 2] / 255, THREE.SRGBColorSpace); c.toArray(col, o); } }
  const face = (a: number, b: number, d: number) => { const ux = pos[b * 3] - pos[a * 3], uy = pos[b * 3 + 1] - pos[a * 3 + 1], uz = pos[b * 3 + 2] - pos[a * 3 + 2], vx = pos[d * 3] - pos[a * 3], vy = pos[d * 3 + 1] - pos[a * 3 + 1], vz = pos[d * 3 + 2] - pos[a * 3 + 2], X = uy * vz - uz * vy, Y = uz * vx - ux * vz, Z = ux * vy - uy * vx, s = [a, b, d].reduce((t, q) => t + X * nor[q * 3] + Y * nor[q * 3 + 1] + Z * nor[q * 3 + 2], 0); s < 0 ? idx.push(a, d, b) : idx.push(a, b, d); };
  for (let i = 0; i < I.length; i += 3) { face(I[i], I[i + 1], I[i + 2]); if (!parts || T[I[i]] < 16) face(I[i] + n, I[i + 1] + n, I[i + 2] + n); }
  return geometry(pos, nor, col, part, uv, idx);
}
/** Brings loose parts into the same layout. */
function plain(g: THREE.BufferGeometry, kind: number, uv?: number[]) { if (!g.attributes.color) tint(g, 0xffffff); const n = g.attributes.position.count; return geometry(g.attributes.position.array as Float32Array, g.attributes.normal.array as Float32Array, g.attributes.color.array as Float32Array, new Float32Array(n).fill(kind), uv ? new Float32Array(uv) : new Float32Array(n * 2), g.index ? new Uint32Array(g.index.array) : Uint32Array.from({ length: n }, (_, i) => i)); }
function join(list: THREE.BufferGeometry[]) {
  const n = list.reduce((t, g) => t + g.attributes.position.count, 0), idx = new Uint32Array(list.reduce((t, g) => t + g.index!.count, 0)), pos = new Float32Array(n * 3), nor = new Int8Array(n * 4), mix = new Uint8Array(n * 4), uv = new Uint16Array(n * 2); let a = 0, b = 0;
  for (const g of list) {
    const { position, normal, color, part, uv: t } = g.attributes, m = position.count, I = g.index!.array, N = normal.array, C = color.array; pos.set(position.array as Float32Array, a * 3);
    for (let i = 0; i < m; i++) { const o = (a + i) * 4, k = part.array[i]; for (let j = 0; j < 3; j++) { nor[o + j] = Math.round(N[i * 3 + j] * 127); mix[o + j] = Math.round(C[i * 3 + j] * 255); } mix[o + 3] = k > 0 && k < 1 ? UNDER : k; uv[(a + i) * 2] = Math.round(t.array[i * 2] * 65535); uv[(a + i) * 2 + 1] = Math.round(t.array[i * 2 + 1] * 65535); }
    for (let i = 0; i < I.length; i++) idx[b + i] = I[i] + a; a += m; b += I.length;
  }
  const g = new THREE.BufferGeometry(), four = new THREE.InterleavedBuffer(mix, 4); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.BufferAttribute(nor, 4, true)); g.setAttribute('color', new THREE.InterleavedBufferAttribute(four, 3, 0, true)); g.setAttribute('part', new THREE.InterleavedBufferAttribute(four, 1, 3, false)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2, true)); g.setIndex(new THREE.BufferAttribute(idx, 1)); return g;
}

/** Number plates, shared by all cars. */
function decals() {
  const c = document.createElement('canvas'); c.width = 2048; c.height = 1024; const a = c.getContext('2d')!;
  LETTERS.forEach((t, i) => { const x = (i % 4) * 512, y = Math.floor(i / 4) * 112; a.fillStyle = '#0d0e0f'; a.fillRect(x, y, 512, 112); a.fillStyle = '#fafafa'; a.beginPath(); a.roundRect(x + 5, y + 4, 502, 104, 9); a.fill(); a.fillStyle = '#1f3f9a'; a.beginPath(); a.roundRect(x + 5, y + 4, 44, 104, [9, 0, 0, 9]); a.fill(); a.fillStyle = '#ffd400'; for (let k = 0; k < 12; k++) { a.beginPath(); a.arc(x + 27 + Math.cos(k / 6 * Math.PI) * 13, y + 34 + Math.sin(k / 6 * Math.PI) * 13, 2.2, 0, 7); a.fill(); } a.fillStyle = '#fff'; a.font = '700 30px "Barlow Semi Condensed", sans-serif'; a.textAlign = 'center'; a.textBaseline = 'middle'; a.fillText('D', x + 27, y + 84); a.fillStyle = '#111'; a.font = '700 98px "Barlow Semi Condensed", "Arial Narrow", sans-serif'; a.fillText('XX', x + 104, y + 60); a.fillText(t, x + 332, y + 60, 316); for (const [q, col] of [[40, '#b9c2c9'], [74, '#c9b45a']] as const) { a.fillStyle = col; a.beginPath(); a.arc(x + 164, y + q, 13, 0, 7); a.fill(); } });
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; t.flipY = false; return t;
}

const COMMON_GLSL = `varying vec2 vU; varying vec3 vL, vPaint; varying float vPart, vFlank, vLit; uniform sampler2D uSheet, uDecal; uniform vec4 uWheel; uniform vec3 uHalf, uTrim; float gHard; vec3 gSurf, gGlow;
  bool lit(float bit) { return mod(floor(vLit / bit + .01), 2.) > .5; }
  vec3 dent(vec3 p, vec3 n, vec2 dh, float f) { vec3 sx = dFdx(p), sy = dFdy(p), r1 = cross(sy, n), r2 = cross(n, sx); float det = dot(sx, r1) * f; vec3 g = sign(det) * (dh.x * r1 + dh.y * r2); return normalize(abs(det) * n - g); }
  vec2 gDent;`;
function material(sheet: THREE.Texture, decal: THREE.Texture, f: CarFile, pass: 'solid' | 'glass' | 'all') {
  const m = new THREE.MeshPhysicalMaterial({ vertexColors: true, clearcoat: pass === 'glass' ? 0 : 1, clearcoatRoughness: .04, envMapIntensity: 1.15, transparent: pass === 'glass', depthWrite: pass !== 'glass', side: pass === 'all' ? THREE.FrontSide : THREE.DoubleSide }), z = (s: number) => f.dim[0] / 2 - s;
  m.defines = { ...m.defines, [`PASS_${pass.toUpperCase()}`]: 1 };
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, { uSheet: { value: sheet }, uDecal: { value: decal }, uWheel: { value: new THREE.Vector4(z(f.axles[0]), z(f.axles[1]), f.r, f.r + .045) }, uHalf: { value: new THREE.Vector3(f.track, f.belt, f.dim[0] / 2) }, uTrim: { value: new THREE.Color(f.trimcol ?? 0x222426) } });
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec3 paint; attribute vec4 live; attribute float part; varying vec2 vU; varying vec3 vL, vPaint; varying float vPart, vFlank, vLit; uniform vec4 uWheel; uniform vec3 uHalf;\nvec3 roll(vec3 p, vec3 o, bool ahead) { float s = sin(live.x), c = cos(live.x); p -= o; p = vec3(p.x, p.y * c - p.z * s, p.y * s + p.z * c); if (ahead) { s = sin(live.y); c = cos(live.y); p = vec3(p.x * c + p.z * s, p.y, p.z * c - p.x * s); } return p + o; }')
      .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\nbool wheel = part > 9.5, ahead = position.z > 0.; vec3 hub = vec3(sign(position.x) * (uHalf.x - .118), uWheel.z, ahead ? uWheel.x : uWheel.y); if (wheel) objectNormal = roll(objectNormal, vec3(0.), ahead);')
      .replace('#include <begin_vertex>', `#include <begin_vertex>\nif (wheel) transformed = roll(transformed, hub, ahead);\nvL = position; vPaint = paint; vPart = wheel ? part - 9. : part > 8.5 ? .4 : part; vU = uv; vFlank = abs(normal.x); vLit = live.z;
      if (part > 6.5 && part < 7.5) vU += vec2(mod(live.w, 4.) * .25, floor(live.w / 4.) * .109375);`);
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\n${COMMON_GLSL}`).replace('#include <color_fragment>', `#include <color_fragment>
      gHard = 1.; gDent = vec2(0.); gGlow = vec3(0.); gSurf = vec3(.75, 0., 0.); // roughness, metalness, clear coat
      if (vPart < .5) {
        #ifdef PASS_GLASS
          if (vPart > .2) discard;
        #endif
        float dw = min(distance(vL.zy, uWheel.xz), distance(vL.zy, uWheel.yz)); if (dw < uWheel.w && abs(vL.x) > uHalf.x - .32 && (vFlank > .55 || vL.y < uWheel.z + .03)) discard; // also the underside beside the wheel
        vec4 q = texture2D(uSheet, vU); vec3 e = (q.rba - .5) * .08; float gap = max(0., q.g * .03 - .0012), px = max(fwidth(vU.x), fwidth(vU.y)) * float(textureSize(uSheet, 0).x) / 225.; px = clamp(px, .0002, .02);
        bool lamp = e.y > 0. && e.z <= 0., hole = e.y > 0. && e.z > 0.; float front = step(0., vL.z);
        #ifndef PASS_SOLID
          if (lamp && vLit > .5) { float in_ = smoothstep(0., .02, e.y); if (abs(vL.x) > uHalf.x - .12 && lit(vL.x > 0. ? 2. : 4.)) gGlow = vec3(2.6, .75, .01) * in_; else if (front < .5 && lit(1.)) gGlow = vec3(2.3, .02, .02) * in_; else if (front > .5 && lit(8.)) gGlow = vec3(.75, .78, .8) * smoothstep(.02, .04, e.y); }
        #endif
        #ifdef PASS_SOLID
          if (e.x > 0. || e.y > 0.) discard; if (!gl_FrontFacing) { diffuseColor.rgb = vec3(.02); } else {
        #endif
        #ifdef PASS_GLASS
          if (e.x <= 0. && !lamp) discard; gSurf = vec3(.03, 0., 0.); diffuseColor.rgb = lamp ? mix(vec3(.16, .002, .004), vec3(.02), front) : vec3(.02, .03, .032); diffuseColor.a = lamp ? max(mix(.32, .06, front), .9 * min(1., gGlow.r)) : .46;
        #else
          float trim = smoothstep(-px, px, e.z), seal = smoothstep(-.014 - px, -.014 + px, e.x), under = step(.2, vPart);
          diffuseColor.rgb = vPaint; gSurf = vec3(.34, .22, 1.);
          gHard = 1. - .65 * max(trim, seal); diffuseColor.rgb = mix(diffuseColor.rgb, mix(uTrim, vec3(.014, .015, .017), smoothstep(uHalf.y - .3, uHalf.y - .1, vL.y)), trim); gSurf = mix(gSurf, mix(vec3(.55, 0., 0.), vec3(.1, 0., 0.), smoothstep(uHalf.y - .03, uHalf.y + .02, vL.y)), trim);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(.008), max(seal, under)); gSurf = mix(gSurf, vec3(.55, 0., 0.), max(seal, under));
          float g = (1. - smoothstep(.0028 - px, .0028 + px, gap)) * min(1., .0062 / px); diffuseColor.rgb *= 1. - .93 * g; gSurf.z *= 1. - g;
          float rim = smoothstep(-.006, 0., e.y); diffuseColor.rgb *= 1. - .55 * rim;
          if (px < .006) { vec2 o = 1. / vec2(textureSize(uSheet, 0)); vec4 X = texture2D(uSheet, vU + vec2(o.x, 0.)) - texture2D(uSheet, vU - vec2(o.x, 0.)), Y = texture2D(uSheet, vU + vec2(0., o.y)) - texture2D(uSheet, vU - vec2(0., o.y)); // slopes of the edges
            vec4 w = smoothstep(.006, .0025, px) * vec4(0., .55 * smoothstep(.0072, .003, gap), -.6 * smoothstep(-.007, -.002, e.y), 0.) * (1. - trim) * vec4(.08, .03, .08, .08); vec2 G = vec2(dot(X, w), dot(Y, w)) / (2. * o); gDent = vec2(dot(G, dFdx(vU)), dot(G, dFdy(vU))); }
          if (dw < uWheel.w + .006 && abs(vL.x) > uHalf.x - .3 && vFlank > .55) diffuseColor.rgb *= .6;
          #ifdef PASS_ALL
            if (e.x > 0.) { diffuseColor.rgb = vec3(.012, .016, .02); gSurf = vec3(.05, 0., 1.); } if (hole) { diffuseColor.rgb = vec3(.006); gSurf = vec3(.8, 0., 0.); }
            if (lamp) { float in_ = smoothstep(0., .03, e.y); diffuseColor.rgb = mix(vec3(.24, .008, .012), mix(vec3(.12, .13, .14), vec3(.5, .54, .57), in_), front); gSurf = vec3(.1, mix(0., .6, front), 1.); }
          #endif
        #endif
        #ifdef PASS_SOLID
          }
        #endif
      } else {
        #ifdef PASS_GLASS
          discard;
        #endif
        if (vPart > 5.5) { vec4 t = texture2D(uDecal, vU); if (t.a < .5) discard; diffuseColor.rgb = t.rgb; gSurf = vPart > 6.5 ? vec3(.4, 0., .3) : vec3(.3, .35, 0.); }
        else if (vPart > 4.5) { gSurf = vec3(.08, 0., 1.); if (!gl_FrontFacing) diffuseColor.rgb = vec3(.02); } else if (vPart > 3.5) gSurf = vec3(.1, 1., 0.); else if (vPart > 2.5) { diffuseColor.rgb *= vPaint; gSurf = vec3(.34, .22, 1.); } else if (vPart > 1.5) gSurf = vec3(.36, .85, 0.); else gSurf = vec3(.72, 0., 0.);
      }`)
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\nif (vPart < .5) normal = dent(-vViewPosition, normal, gDent, faceDirection);')
      .replace('#include <clearcoat_normal_fragment_begin>', 'vec3 clearcoatNormal = vPart < .5 ? normal : nonPerturbedNormal;')
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += gGlow;').replace('#include <roughnessmap_fragment>', 'float roughnessFactor = gSurf.x;').replace('#include <metalnessmap_fragment>', 'float metalnessFactor = gSurf.y;')
      .replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\nmaterial.specularColor *= gHard; material.specularColorBlended *= gHard;\n#ifdef USE_CLEARCOAT\nmaterial.clearcoat *= gSurf.z;\n#endif');
  }; m.customProgramCacheKey = () => `car4-${pass}`; return m;
}

/** Seats, dashboard and steering wheel. */
function cabin(f: CarFile) {
  const p: THREE.BufferGeometry[] = [], [L, W] = f.dim, z = (s: number) => L / 2 - s, dash = z(f.screen[0] + .42), top = f.belt - .06, y = f.tall ? .66 : .5, fz = z(f.axles[0]) * .16 + (f.seats === 2 ? -.1 : 0), rz = fz - .88, w = W / 2 - .17;
  p.push(box(W - .36, .04, L * .62, 0, .34, -.2, 0x1d1e20), box(W - .32, .3, .5, 0, top - .13, dash, 0x1c1e20, .14)); for (const s of [-1, 1]) { seat(p, s * .37, y, fz, .48, 0x25272a, .6); p.push(box(.05, .34, L * .5, s * w, .72, -.25, 0x2a2c2f)); } if (f.seats > 2) seat(p, 0, y, rz, W - .55, 0x25272a, .6, 3);
  p.push(tint(new THREE.TorusGeometry(.18, .014, 8, 30).rotateX(-.45).translate(.37, top + .04, dash - .3), 0x141618), tube([.37, top + .04, dash - .3], [.37, top - .04, dash - .1], .04, 0x141618)); return plain(merge(p, true), K.Matt);
}
/** Plates and aerial. */
function extras(f: CarFile, fine: boolean) {
  const out: THREE.BufferGeometry[] = [], L = f.dim[0], place = (g: THREE.BufferGeometry, a: number[], lift: number, tip = 1) => { const n = new THREE.Vector3(a[3], a[5] * tip, -a[4]).normalize(), x = new THREE.Vector3(0, 1, 0).cross(n).normalize(), m = new THREE.Matrix4().makeBasis(x, n.clone().cross(x), n); m.setPosition(new THREE.Vector3(a[0], a[2], L / 2 - a[1]).addScaledVector(n, lift)); return g.applyMatrix4(m); };
  for (const a of f.plate) { const g = place(new THREE.PlaneGeometry(.52, .113), a, .0225, .4), u = .25, v = .109375; out.push(plain(place(box(.535, .127, .034), a, .005, .4), K.Matt), plain(g, K.Plate, [0, 0, u, 0, 0, v, u, v])); out[out.length - 2].attributes.color.array.fill(.012); }
  if (fine) out.push(plain(merge([tube([0, f.dim[2] - .02, -L * .26], [0, f.dim[2] + .15, -L * .26 - .16], .006, 0x101112, .003, 6)], true), K.Matt)); return out;
}
/** Dark liners of the wheel arches: from the bumper side over the top, not below the sills. */
function liners(f: CarFile, detail: number) {
  const out: THREE.BufferGeometry[] = [], L = f.dim[0], R = f.r + .05, fit = (gap: number) => Math.min(1.68, gap > R + .1 ? 1.68 : Math.asin(Math.min(1, Math.max(.3, (gap - .03) / R))));
  f.axles.forEach((s, i) => { const w = (i ? f.trackr : f.track) - .02, ahead = fit(i ? 9 : f.room[0]), behind = fit(i ? f.room[1] : 9); for (const k of [-1, 1]) out.push(tint(new THREE.CylinderGeometry(R, R, .34, Math.max(12, Math.round(28 * detail)), 1, true, Math.PI / 2 - ahead, ahead + behind).rotateZ(Math.PI / 2).translate(k * (w - .17), f.r, L / 2 - s), 0x0b0b0c), tint(new THREE.CircleGeometry(R, 24, -.1, Math.PI + .2).rotateY(k * Math.PI / 2).translate(k * (w - .34), f.r, L / 2 - s), 0x0b0b0c)); }); return plain(merge(out, true), K.Matt);
}
function wheels(f: CarFile, detail: number) {
  const out: THREE.BufferGeometry[] = detail > .2 ? [liners(f, detail)] : [], [ty, me] = wheelGeometry(f.r, .21, detail, f.rim), L = f.dim[0];
  f.axles.forEach((s, i) => { for (const k of [-1, 1]) { const m = new THREE.Matrix4().makeRotationY(k > 0 ? 0 : Math.PI).setPosition(k * ((i ? f.trackr : f.track) - .118), f.r, L / 2 - s); out.push(plain(ty.clone().applyMatrix4(m), K.Tyre), plain(me.clone().applyMatrix4(m), K.Rim)); } }); return out;
}

/** Loads the distance picture: colour channels on top, the fourth channel as grey below. */
async function sheet(url: string) {
  const img = await new Promise<HTMLImageElement>((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error(`Could not load ${url}`)); i.src = url; }), c = document.createElement('canvas'), w = c.width = img.width, h = img.height / 2; c.height = img.height; const a = c.getContext('2d', { willReadFrequently: true })!; a.drawImage(img, 0, 0); const d = a.getImageData(0, 0, w, h * 2).data, o = new Uint8Array(w * h * 4); for (let i = 0, n = w * h * 4; i < n; i += 4) { o[i] = d[i]; o[i + 1] = d[i + 1]; o[i + 2] = d[i + 2]; o[i + 3] = d[i + n]; }
  const t = new THREE.DataTexture(o, w, h, THREE.RGBAFormat); t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = 8; t.needsUpdate = true; return t;
}
let shared: THREE.Texture | undefined;
/** Number of models in public/world/cars. */
const MODELS = 25;
export async function loadCars() { const out: CarKit[] = []; for (let i = 0; i < MODELS; i += 5) out.push(...await Promise.all([0, 1, 2, 3, 4].map((k) => carKit(i + k)))); return out; }
async function load(i: number) { const file = `world/cars/${String(i).padStart(2, '0')}`, out = await Promise.all([fetch(`${file}.json`).then((r) => r.json() as Promise<CarFile>), sheet(`${file}.png`)]); shared ??= decals(); return out; }
/** One kind of car. Without wheels it is meant for a car that drives; `src/ego.ts` puts turning ones on. */
export async function carKit(i: number, own = false): Promise<CarKit> {
  const [f, tex] = await load(i);
  const [skin, deep, far, tiny] = await Promise.all([unpack(f.near, f, false), unpack(f.parts, f, true), unpack(f.far, f, false), unpack(f.tiny, f, false)]), near = join([skin, deep, cabin(f), ...extras(f, true), ...(own ? [liners(f, 1)] : wheels(f, 1))]), pane = join([skin]), z = (s: number) => f.dim[0] / 2 - s;
  return { type: { name: f.name, share: f.share, L: f.dim[0], W: f.dim[1], H: f.dim[2], wheel: f.r, front: z(f.axles[0]), rear: z(f.axles[1]), track: f.track - .118, rim: f.rim }, near, pane, far: join([far, ...extras(f, false), ...wheels(f, .3)]), tiny: join([tiny, ...wheels(f, .12)]), solid: material(tex, shared!, f, 'solid'), glass: material(tex, shared!, f, 'glass'), all: material(tex, shared!, f, 'all'), paint: f.paint ?? COMMON };
}
