import * as THREE from 'three';
import { HAZE } from './sky';
import { CELL, FINE, GRID, HALF, heightAt, isFine, TILE, type WorldData } from './data';
import { UNPACK } from './textures';

/** Reads the ground maps: where grass, asphalt, slabs, kerbs, paths and water are. Shared by the ground and the grass blades. */
export const GROUND = `uniform sampler2D uCover, uLines, uStreet; ${UNPACK}
  /** Distance to the edge of the carriageway, to the outer edge of the pavement, and whether the pavement has slabs. */
  vec3 streetDist(vec2 uv) { vec3 l = texture2D(uStreet, uv).rgb; return vec3((l.rg * 255. - 128.) / 32., l.b); }
  vec4 lineDist(vec2 uv) { vec3 l = (texture2D(uLines, uv).rgb * 255. - 128.) / 32.; return vec4(l, (texture2D(uCover, uv).b * 255. - 128.) / 32.); }`;

export function buildTerrain(data: WorldData) {
  const group = new THREE.Group(), S = data.surfaces;
  const mat = new THREE.MeshStandardMaterial({ map: data.ground, roughness: .95 });
  mat.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, { uCover: { value: data.cover }, uLines: { value: data.lines }, uStreet: { value: data.street }, uDir: { value: data.dir }, uAsphalt: { value: S.asphalt }, uSlabs: { value: S.slabs }, uPavers: { value: S.pavers }, uGrass: { value: S.grass } });
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vW;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvW = position.xz;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
        varying vec2 vW; uniform sampler2D uDir, uAsphalt, uSlabs, uPavers, uGrass; ${GROUND}
        float gRough; vec2 gN;
        void lay(inout vec3 c, vec3 to, vec3 t, float bump, float rough, float k) { c = mix(c, to, k); gN = mix(gN, t.xy * bump, k); gRough = mix(gRough, rough, k); }`)
      .replace('#include <map_fragment>', `
        vec2 uv0 = (vW + 1000.) / 2000.; vec3 base = texture2D(map, uv0).rgb, cov = texture2D(uCover, uv0).rgb; vec4 sd = lineDist(uv0); vec3 st = streetDist(uv0);
        float ang = texture2D(uDir, uv0).r * 255. / 250. * 3.14159265; vec2 dv = vec2(cos(ang), sin(ang)), al = vec2(dot(vW, dv), dot(vW, vec2(-dv.y, dv.x)));
        vec3 as = pk(uAsphalt, vW / 3.1), as2 = pk(uAsphalt, vW.yx / 17.), g1 = texture2D(uGrass, vW / 2.1).rgb, g2 = texture2D(uGrass, vW.yx / 9.7 + .3).rgb;
        vec3 gd = clamp(mix(g1, g2, .45) / vec3(.056, .063, .026), .25, 2.6); float aa = clamp(fwidth(vW.x) + fwidth(vW.y), .012, .8) * .6;
        // yards and gravel, coloured by the aerial photo
        vec3 col = base * 1.12 * (.52 + .95 * as.z); gN = as.xy * .55; gRough = .93;
        // lawn
        float veg = smoothstep(.38, .62, cov.r + (gd.g - 1.) * .16); vec3 lawn = base * vec3(1.26, 1.3, .62) * mix(vec3(1.), gd, .62) * (.86 + .28 * as2.z);
        lay(col, lawn, vec3((g1.rg - g2.gr) * 5., 0.), 1., 1., veg);
        // foot and cycle paths, then paved front paths and driveways
        lay(col, vec3(.255, .238, .212) * (.45 + 1.1 * as.z), as, .6, .92, 1. - smoothstep(-aa, aa, sd.g + (gd.r - 1.) * .05 * veg));
        vec3 pv = pk(uPavers, al / 1.6), pt = fract(ang * 7.3) > .5 ? vec3(.31, .245, .215) : vec3(.285, .28, .27);
        lay(col, pt * (.4 + 1.25 * pv.z), pv, .8, .85, 1. - smoothstep(-aa, aa, sd.a));
        // beside open roads: a strip of gravel instead of a kerb
        float town = smoothstep(.12, .28, st.b); vec3 gv = pk(uAsphalt, vW / 1.3 + .37); lay(col, vec3(.22, .205, .175) * (.3 + 1.4 * gv.z), gv, 1.1, .95, (1. - town) * (1. - smoothstep(.1, .8, sd.r + (gv.z - .5) * .7 + (as2.z - .5) * .5)));
        // pavement slabs, kerb stone, gutter, asphalt
        float walk = 1. - smoothstep(-aa, aa, st.g), patch1 = smoothstep(.5, .54, pk(uAsphalt, vW / 23.).z), crack = smoothstep(.93, .99, 1. - abs(as2.x)) * .25;
        vec3 sl = pk(uSlabs, al / 2.4); lay(col, vec3(.27, .245, .218) * (.42 + 1.05 * as.z) * (.93 + .14 * patch1) * (1. - crack), as, .6, .9, walk); lay(col, vec3(.335, .325, .305) * (.35 + 1.25 * sl.z) * (.9 + .2 * as2.z), sl, .75, .86, walk * smoothstep(.4, .6, st.b));
        float kerb = town * (1. - smoothstep(.14 - aa, .14 + aa, sd.r)); float joint = smoothstep(.0, .012 + aa, abs(fract(al.x) - .5) - .0); lay(col, vec3(.40, .395, .38) * (.6 + .8 * as.z) * mix(.6, 1., joint), as, .4, .8, kerb);
        float road = 1. - smoothstep(-aa, aa, sd.r); vec3 pg = pk(uPavers, al.yx / 1.6);
        lay(col, vec3(.16) * (.4 + 1.2 * pg.z), pg, .7, .85, road * town);
        float wear = .5 + .5 * cos((sd.r + 1.1) * 3.6), patchy = smoothstep(.56, .6, as2.z) * .22; vec3 tar = vec3(.088, .089, .092) * (.35 + 1.35 * as.z) * (1. + .16 * wear + patchy);
        lay(col, tar, as, .75, .84 - .1 * wear, 1. - smoothstep(-.32 * town - aa, -.32 * town + aa, sd.r));
        // parking lane: older, lighter asphalt, set off from the carriageway by a flush stone and two rows of cobbles
        float lane = smoothstep(-aa, aa, st.r) * (1. - smoothstep(-.2 - aa, -.2 + aa, sd.r)); lay(col, vec3(.25, .222, .192) * (.4 + 1.1 * as.z) * (.88 + .2 * patch1) * (1. - crack), as, .7, .92, lane);
        vec3 cb = pk(uPavers, al * 1.35); lay(col, vec3(.215, .165, .135) * (.3 + 1.4 * cb.z), cb, 1.1, .85, lane * (1. - smoothstep(.44 - aa, .44 + aa, st.r))); lay(col, vec3(.37, .36, .34) * (.6 + .8 * as.z) * mix(.65, 1., joint), as, .4, .85, lane * smoothstep(.44 - aa, .44 + aa, st.r) * (1. - smoothstep(.6 - aa, .6 + aa, st.r)));
        col *= 1. - .35 * town * exp(-pow(sd.r / .06, 2.)) * (1. - smoothstep(.05, .4, aa));
        float wet = 1. - smoothstep(-.15, .15, sd.b); lay(col, vec3(.012, .026, .024), as2, .12, .07, wet);
        col *= 1. - .5 * smoothstep(.05, .95, cov.g) * (1. - .6 * road);
        diffuseColor.rgb = col;`)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = gRough;')
      .replace('#include <normal_fragment_maps>', 'normal = normalize(normal + (viewMatrix * vec4(gN.x, 0., gN.y, 0.)).xyz);');
  };
  // Chunks of 80 m, so that most of the ground is skipped when it is out of view; 40 m where a tile has the finer posts.
  // Far away every fourth post is enough; a skirt hides the seams between the two.
  const grids = new Map<string, THREE.BufferAttribute>(), grid = (n: number, step: number) => {
    const key = `${n},${step}`; if (grids.has(key)) return grids.get(key)!; const a: number[] = [], w = n + 1, rim = w * w;
    for (let j = 0; j < n; j += step) for (let i = 0; i < n; i += step) { const p = j * w + i, b = p + step, c = p + w * step; a.push(p, c, b, c, c + step, b); }
    if (step > 1) for (let i = 0; i < n; i += step) { const e = (k: number, t: number) => [t, n * w + t, t * w, t * w + n][k]; for (let k = 0; k < 4; k++) { const p = e(k, i), q = e(k, i + step), P = rim + k * w + i, Q = P + step; a.push(p, q, P, q, Q, P, p, P, q, q, P, Q); } }
    const g = new THREE.BufferAttribute(new Uint16Array(a), 1); grids.set(key, g); return g;
  };
  const chunks: { near: THREE.Mesh; far: THREE.Mesh; x: number; z: number }[] = [];
  const chunk = (x0: number, z0: number, size: number, cell: number) => {
    const N = size / cell, w = N + 1, all = w * w + 4 * w, pos = new Float32Array(all * 3), uv = new Float32Array(all * 2), nor = new Float32Array(all * 3), n = new THREE.Vector3();
    const put = (q: number, i: number, j: number, down: number) => {
      const x = x0 + i * cell, z = z0 + j * cell; pos.set([x, heightAt(x, z) - down, z], q * 3); uv.set([(x + HALF) / 2000, (z + HALF) / 2000], q * 2);
      n.set(heightAt(x - cell, z) - heightAt(x + cell, z), 2 * cell, heightAt(x, z - cell) - heightAt(x, z + cell)).normalize().toArray(nor, q * 3);
    };
    for (let j = 0, q = 0; j <= N; j++) for (let i = 0; i <= N; i++, q++) put(q, i, j, 0);
    for (let k = 0, q = w * w; k < 4; k++) for (let i = 0; i <= N; i++, q++) put(q, ...([[i, 0], [i, N], [0, i], [N, i]][k] as [number, number]), 1.5);
    const make = (step: number) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', A[0]); g.setAttribute('normal', A[1]); g.setAttribute('uv', A[2]); g.setIndex(grid(N, step)); g.computeBoundingSphere(); const m = new THREE.Mesh(g, mat); m.receiveShadow = true; m.matrixAutoUpdate = false; group.add(m); return m; };
    const A = [new THREE.BufferAttribute(pos, 3), new THREE.BufferAttribute(nor, 3), new THREE.BufferAttribute(uv, 2)], far = make(cell < CELL ? 8 : 4); far.visible = false; chunks.push({ near: make(1), far, x: x0 + size / 2, z: z0 + size / 2 });
  };
  for (let cz = 0; cz < 50; cz += 2) for (let cx = 0; cx < 50; cx += 2) {
    const four = [[cx, cz], [cx + 1, cz], [cx, cz + 1], [cx + 1, cz + 1]];
    if (four.some(([x, z]) => isFine(x, z))) for (const [x, z] of four) chunk(x * TILE - HALF, z * TILE - HALF, TILE, isFine(x, z) ? FINE : CELL); else chunk(cx * TILE - HALF, cz * TILE - HALF, 2 * TILE, CELL);
  }
  group.add(surroundings(data));
  return { group, update(p: THREE.Vector3) { for (const c of chunks) { const near = Math.hypot(c.x - p.x, c.z - p.z) < 330; c.near.visible = near; c.far.visible = !near; } } };
}

/** Terrain heights as a texture, for plants placed on the graphics card. */
export function heightTexture(data: WorldData) {
  const a = new Uint16Array(GRID * GRID); for (let i = 0; i < a.length; i++) a[i] = THREE.DataUtils.toHalfFloat(data.heights[i] / 100);
  const t = new THREE.DataTexture(a, GRID, GRID, THREE.RedFormat, THREE.HalfFloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return t;
}

/** Fields beyond the edge of the real data, and the Black Forest on the eastern horizon. */
function surroundings(data: WorldData): THREE.Group {
  const g = new THREE.Group(), tex = data.surfaces.grass.clone(); tex.repeat.set(900, 900); tex.needsUpdate = true;
  // the fields start at the height of the terrain's edge and level out to its average over 300 m
  const M = 100, STEP = 2 * HALF / M, OUT = [.999, 1.02, 1.08, 1.25, 2, 8], K = 4 * M, at: number[] = [], up: number[] = [], tri: number[] = [];
  const rim = Array.from({ length: K }, (_, i) => { const s = (i % M) * STEP - HALF, q = [[s, -HALF], [HALF, s], [-s, HALF], [-HALF, -s]][Math.floor(i / M)], c = (v: number) => Math.max(1 - HALF, Math.min(HALF - 1, v)); return [q[0], q[1], heightAt(c(q[0]), c(q[1]))]; });
  const level = rim.map((_, i) => { let s = 0; for (let k = -7; k <= 7; k++) s += rim[(i + k + K) % K][2]; return s / 15; });
  OUT.forEach((o, r) => rim.forEach(([x, z, y], i) => {
    at.push(x * o, (r < 2 ? y : level[i]) - (r ? 0 : .3), z * o); up.push(x * o / 9, z * o / 9);
    if (r) { const c = r * K + i, d = r * K + (i + 1) % K; tri.push(c - K, d - K, c, d - K, d, c); }
  }));
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(at, 3)); geo.setAttribute('uv', new THREE.Float32BufferAttribute(up, 2)); geo.setIndex(tri); geo.computeVertexNormals(); tex.repeat.set(1, 1);
  const fields = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x9fb07c, map: tex, roughness: 1, side: THREE.DoubleSide })); fields.frustumCulled = false; g.add(fields);
  const layers: [number, number, number, number][] = [[2600, 170, 0x4c6a5c, 1], [3500, 330, 0x6b8c98, 2], [4500, 520, 0x8fabc0, 3]];
  for (const [r, h, color, s] of layers) {
    const pos: number[] = [], idx: number[] = [], col: number[] = [], n = 420, c = new THREE.Color(color), k = new THREE.Color(HAZE), top = new THREE.Color();
    for (let i = 0; i <= n; i++) {
      const t = i / n, a = -1.25 + t * 2.75, e = Math.sin(Math.PI * t) ** .5; // from north-east round to south
      const y = h * e * (.55 + .22 * Math.sin(a * 5.1 * s) + .14 * Math.sin(a * 11.7 + s) + .07 * Math.sin(a * 27 + s * 2) + .025 * Math.sin(a * 71 + s) + .012 * Math.sin(a * 190)) + (s === 1 ? 5 * Math.abs(Math.sin(i * 12.9898) * 43.7 % 1) : 0);
      pos.push(Math.cos(a) * r, -20, Math.sin(a) * r, Math.cos(a) * r, y, Math.sin(a) * r); top.copy(k).lerp(c, Math.min(1, e * 1.6)); col.push(k.r, k.g, k.b, top.r, top.g, top.b); // fades out where the hills end
      if (i < n) { const q = i * 2; idx.push(q, q + 1, q + 2, q + 1, q + 3, q + 2); }
    }
    const b = new THREE.BufferGeometry(); b.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); b.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); b.setIndex(idx);
    g.add(new THREE.Mesh(b, new THREE.MeshBasicMaterial({ vertexColors: true, fog: false, side: THREE.DoubleSide })));
  }
  return g;
}
