import * as THREE from 'three';
import type { Net } from '../traffic';
import { loadSurfaces, loadTexture, type Surfaces } from './textures';

/** Everything the pipeline exports, loaded once at start. World space: x east, z south, y up, metres. */
/** w: kerb to kerb, v: width of the pavement, k: width of the parking lane on each side (0 without). */
/** one: one-way, u: on a bridge. */
export interface Road { n: string; c: string; w: number; v: number; k: number; one?: number; u?: number; p: number[] }
/** A bridge: heights on the same 2 m posts as the ground, asphalt and concrete as x, z pairs with triangles, and its outline in metres. */
export interface Deck { i: number; j: number; w: number; h: number; y: Int16Array; road: Flat; rest: Flat; line: number[]; box: number[] }
export interface Flat { xz: Float32Array; idx: Uint32Array }
/** The streets as read from the aerial photo (pipeline/roads.py). `up` is 1 on a bridge. All lengths in metres. */
export interface RoadData { lines: { w: number; up: number; p: number[] }[]; white: Flat[]; red: Flat[]; decks: Deck[]; walls: number[][]; rails: { kind: string; p: number[]; up: number[] }[]; lamps: number[][]; lights: number[][] }
export interface Meta { buildings: number; polygons: number; vertices: number; trees: number; q: number; y0: number; windows: number; rails: number[][]; /** planted beds between parked cars: x, z, direction, half length, half width */ beds: number[][] }
interface Part { q: number; uq: number; p: string; n: string; u: string; i: string; wide: number }
export interface TreeModel { name: string; leaf: string; bark: string; crown: number; lod: { b: Part; l: Part }[] }
export interface WorldData {
  meta: Meta; roads: Road[]; streets: RoadData; /** where the other cars drive */ lanes: Net; heights: Int16Array; buildings: ArrayBuffer; trees: Int16Array; fences: Int16Array; /** x, z, height in cm, colour in the aerial photo as r|g<<8 and b */ shrubs: Int16Array; models: TreeModel[]; surfaces: Surfaces;
  ground: THREE.Texture; cover: THREE.Texture; lines: THREE.Texture; street: THREE.Texture; dir: THREE.Texture; roofs: THREE.Texture; map: HTMLImageElement; leaves: Record<string, THREE.Texture>; bark: Record<string, [THREE.Texture, THREE.Texture]>;
}

export const HALF = 1000;
export const GRID = 1001;
export const CELL = 2;
/** Tiles of 40 m with posts every 0.5 m, beside walls and bridges. */
export const TILE = 40, FINE = .5, POSTS = 81;
const TILES = 2 * HALF / TILE;

let H: Int16Array, F: Int16Array, D: Deck[] = [];
const fine = new Int16Array(TILES * TILES).fill(-1);

/** Height on the two triangles of a cell; fx and fz count posts. */
function tri(a: Int16Array, o: number, w: number, h: number, fx: number, fz: number) {
  fx = Math.min(Math.max(fx, 0), w - 1.001); fz = Math.min(Math.max(fz, 0), h - 1.001); const i = Math.floor(fx), j = Math.floor(fz), u = fx - i, v = fz - j, k = o + j * w + i, p = a[k], b = a[k + 1], c = a[k + w], d = a[k + w + 1];
  return (u + v <= 1 ? p + (b - p) * u + (c - p) * v : d + (c - d) * (1 - u) + (b - d) * (1 - v)) / 100;
}
export const isFine = (tx: number, tz: number) => fine[tz * TILES + tx] >= 0;

/** Terrain height, using the same two triangles per cell that are drawn. */
export function heightAt(x: number, z: number): number {
  const tx = Math.floor((x + HALF) / TILE), tz = Math.floor((z + HALF) / TILE), t = tx >= 0 && tz >= 0 && tx < TILES && tz < TILES ? fine[tz * TILES + tx] : -1;
  return t < 0 ? tri(H, 0, GRID, GRID, (x + HALF) / CELL, (z + HALF) / CELL) : tri(F, t * POSTS * POSTS, POSTS, POSTS, (x + HALF - tx * TILE) / FINE, (z + HALF - tz * TILE) / FINE);
}

/** Height of a bridge at a point, or undefined where there is none. */
export function deckAt(x: number, z: number): number | undefined {
  for (const d of D) {
    if (x < d.box[0] || z < d.box[1] || x > d.box[2] || z > d.box[3]) continue;
    let inside = false; const p = d.line, n = p.length; for (let a = 0, b = n - 2; a < n; b = a, a += 2) if (p[a + 1] > z !== p[b + 1] > z && x < (p[b] - p[a]) * (z - p[a + 1]) / (p[b + 1] - p[a + 1]) + p[a]) inside = !inside;
    if (inside) return deckHeight(d, x, z);
  }
}
export const deckHeight = (d: Deck, x: number, z: number) => tri(d.y, 0, d.w, d.h, (x + HALF) / CELL - d.i, (z + HALF) / CELL - d.j);
/** What carries someone whose feet are at height y: the bridge when on it, the ground when below. */
export function surfaceAt(x: number, z: number, y: number): number { const d = deckAt(x, z); return d !== undefined && y > d - 1.2 ? d : heightAt(x, z); }

export function bytes(s: string) { const t = atob(s), a = new Uint8Array(t.length); for (let i = 0; i < a.length; i++) a[i] = t.charCodeAt(i); return a.buffer; }
/** Unpacks one part of a tree model. */
export function treePart(t: Part) {
  const g = new THREE.BufferGeometry(), p = new Int16Array(bytes(t.p)), u = new Uint16Array(bytes(t.u));
  g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(p, (v) => v * t.q), 3)); g.setAttribute('normal', new THREE.BufferAttribute(new Int8Array(bytes(t.n)), 3, true));
  g.setAttribute('uv', new THREE.BufferAttribute(Float32Array.from(u, (v) => v * t.uq), 2)); g.setIndex(new THREE.BufferAttribute(t.wide ? new Uint32Array(bytes(t.i)) : new Uint16Array(bytes(t.i)), 1)); return g;
}

/** road3d.json: numbers in centimetres, meshes as packed bytes. */
type Packed = [string, string];
interface RoadFile { lines: number[][]; shapes: Record<'white' | 'red', Record<'0' | '1', Packed>>; decks: { i: number; j: number; w: number; h: number; y: string; road: Packed; rest: Packed; line: number[] }[]; walls: number[][]; rails: (number | string)[][]; lamps: number[][]; lights: number[][]; fine: { tiles: number[][]; y: string } }
function unpackRoads(r: RoadFile): RoadData {
  const m = (a: number[]) => a.map((v) => v / 100), flat = ([a, b]: Packed): Flat => ({ xz: new Float32Array(bytes(a)), idx: new Uint32Array(bytes(b)) });
  F = new Int16Array(bytes(r.fine.y)); r.fine.tiles.forEach(([x, z], i) => { fine[z * TILES + x] = i; });
  D = r.decks.map((d) => { const line = m(d.line), xs = line.filter((_, i) => i % 2 === 0), zs = line.filter((_, i) => i % 2); return { ...d, y: new Int16Array(bytes(d.y)), road: flat(d.road), rest: flat(d.rest), line, box: [Math.min(...xs), Math.min(...zs), Math.max(...xs), Math.max(...zs)] }; });
  const rails = r.rails.map((l) => { const v = l.slice(1) as number[], p: number[] = [], up: number[] = []; for (let i = 0; i < v.length; i += 3) { p.push(v[i] / 100, v[i + 1] / 100); up.push(v[i + 2]); } return { kind: l[0] as string, p, up }; });
  return { lines: r.lines.map(([w, up, ...p]) => ({ w, up, p: m(p) })), white: [flat(r.shapes.white['0']), flat(r.shapes.white['1'])], red: [flat(r.shapes.red['0']), flat(r.shapes.red['1'])], decks: D, walls: r.walls.map(m), rails, lamps: r.lamps, lights: r.lights };
}

export async function loadWorld(onProgress: (f: number) => void): Promise<WorldData> {
  const W = 'world/'; let done = 0, all = 0;
  const step = <T,>(p: Promise<T>) => { all++; return p.then((v) => { onProgress(++done / all); return v; }); };
  const json = async (n: string) => { const r = await fetch(`${W}${n}.json`); if (!r.ok) throw new Error(`Could not load ${n} (${r.status})`); return r.json(); };
  const bin = (n: string) => step(json(n).then(([s]: [string]) => bytes(s))), tex = (n: string, o: Parameters<typeof loadTexture>[1]) => step(loadTexture(n, o));
  const kinds = ['ash', 'aspen', 'oak', 'pine'], barks = ['oak', 'birch', 'pine'];
  const [meta, roads, road3d, lanes, h, buildings, t, f, sh, models, ground, cover, lines, street, dir, roofs, map, surfaces, leaves, bark] = await Promise.all([
    step(json('meta')), step(json('roads')), step(json('road3d')), step(json('lanes')), bin('terrain'), bin('buildings'), bin('trees'), bin('fences'), bin('shrubs'), step(json('trees3d')),
    tex(W + 'ground.jpg', { srgb: true }), tex(W + 'cover.jpg', {}), tex(W + 'lines.png', { mips: false }), tex(W + 'street.png', { mips: false }), tex(W + 'dir.png', { nearest: true }), tex(W + 'roofs.jpg', { srgb: true }),
    step(new Promise<HTMLImageElement>((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error('Could not load the map')); i.src = W + 'map.jpg'; })),
    step(loadSurfaces()), step(Promise.all(kinds.map((k) => loadTexture(`tex/leaf_${k}.webp`, { srgb: true, flip: true })))),
    step(Promise.all(barks.map((k) => Promise.all([loadTexture(`tex/bark_${k}_color.jpg`, { srgb: true, repeat: true, flip: true }), loadTexture(`tex/bark_${k}_normal.jpg`, { repeat: true, flip: true })])))),
  ]);
  H = new Int16Array(h); const streets = unpackRoads(road3d);
  return { meta, roads, streets, lanes, heights: H, buildings, trees: new Int16Array(t), fences: new Int16Array(f), shrubs: new Int16Array(sh), models, surfaces, ground, cover, lines, street, dir, roofs, map, leaves: Object.fromEntries(kinds.map((k, i) => [k, leaves[i]])), bark: Object.fromEntries(barks.map((k, i) => [k, bark[i]])) };
}

/** Small seeded random generator, so the same car is parked in the same place every time. */
export function rng(seed: number) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
