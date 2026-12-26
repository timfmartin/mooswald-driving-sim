import * as THREE from 'three';
import { merge, tint, tube } from './shapes';

export type Rim = 'five' | 'ten' | 'multi' | 'turbine' | 'cover' | 'slots' | 'twin' | 'aero' | 'seven' | 'three';

/** Tyre and rim. The outside faces +x. */
export function wheelGeometry(r: number, width: number, fine = 1, rim: Rim = 'five') {
  const seg = Math.round(60 * fine), w = width / 2, R = r * .67, tyre: THREE.BufferGeometry[] = [], metal: THREE.BufferGeometry[] = [], n8 = (k: number) => Math.max(4, Math.round(k * fine)), lathe = (a: number[][], c: number, s = seg) => tint(new THREE.LatheGeometry(a.map(([x, y]) => new THREE.Vector2(x, y)), s).rotateZ(-Math.PI / 2), c);
  tyre.push(lathe([[R, -w * .86], [r * .8, -w], [r * .93, -w * .97], [r * .985, -w * .8], [r, -w * .5], [r, w * .5], [r * .985, w * .8], [r * .93, w * .97], [r * .8, w], [R, w * .86]], 0x17181a));
  const silver = 0xc3c8cb, dark = 0x33373a; metal.push(lathe([[R * 1.015, w * .86], [R * 1.02, w * .93], [R * .96, w * .9], [R * .93, w * .5], [R * .9, -w * .6]], silver));
  const spoke = (a0: number, a1: number, r0: number, r1: number, t0: number, t1: number, x0 = w * .62, x1 = w * .8, col = silver) => metal.push(tube([x0, Math.cos(a0) * r0, Math.sin(a0) * r0], [x1, Math.cos(a1) * r1, Math.sin(a1) * r1], t0, col, t1, n8(8))), T = Math.PI * 2;
  if (rim === 'slots' || rim === 'cover' || rim === 'aero') { // plastic covers over steel wheels
    metal.push(lathe([[R * .97, w * .86], [R * .9, w * .93], [R * .74, w * (rim === 'slots' ? .86 : .9)], [R * .55, w * .92], [R * .3, w * .97], [0, w]], silver, Math.round(48 * fine))); const n = rim === 'slots' ? 22 : rim === 'aero' ? 5 : 9;
    for (let i = 0; i < n; i++) { const a = (i + .5) / n * T, l = rim === 'slots' ? .2 : rim === 'aero' ? .46 : .3, g = new THREE.BoxGeometry(.012, R * l, R * (rim === 'slots' ? .085 : rim === 'aero' ? .2 : .17), 1, 1, 1).translate(w * .905, R * (rim === 'slots' ? .8 : .66), 0).rotateX(a); metal.push(tint(g, dark)); }
    metal.push(lathe([[R * .2, w * .98], [R * .2, w * 1.02], [0, w * 1.03]], 0xaab0b3, Math.round(24 * fine)));
  } else {
    metal.push(lathe([[R * .9, w * .1], [0, w * .1]], dark, Math.round(28 * fine)), lathe([[0, w * .8], [r * .075, w * .79], [r * .1, w * .72], [r * .17, w * .66], [r * .18, w * .3]], silver, Math.round(24 * fine)));
    if (rim === 'five') for (let i = 0; i < 5; i++) for (const o of [-.13, .13]) spoke(i / 5 * T + o, i / 5 * T + o * 1.55, r * .1, R * .95, r * .05, r * .042);
    if (rim === 'twin') for (let i = 0; i < 5; i++) for (const o of [-.1, .1]) spoke(i / 5 * T + o * 1.8, i / 5 * T + o * 1.5, r * .1, R * .95, r * .032, r * .032);
    if (rim === 'ten') for (let i = 0; i < 10; i++) spoke(i / 10 * T, i / 10 * T, r * .1, R * .95, r * .04, r * .034);
    if (rim === 'seven') for (let i = 0; i < 7; i++) spoke(i / 7 * T, i / 7 * T, r * .1, R * .95, r * .062, r * .044);
    if (rim === 'three') for (let i = 0; i < 3; i++) for (const o of [-.2, 0, .2]) spoke(i / 3 * T + o, i / 3 * T + o * 1.7, r * .1, R * .95, r * .06, r * .05);
    if (rim === 'multi') for (let i = 0; i < 15; i++) spoke(i / 15 * T, i / 15 * T, r * .1, R * .95, r * .024, r * .024);
    if (rim === 'turbine') for (let i = 0; i < 9; i++) spoke(i / 9 * T, i / 9 * T + .42, r * .1, R * .95, r * .04, r * .04);
    for (let i = 0; i < 5; i++) { const a = (i + .5) / 5 * T; metal.push(tint(new THREE.CylinderGeometry(r * .022, r * .022, .012, 6).rotateZ(Math.PI / 2).translate(w * .7, Math.cos(a) * r * .115, Math.sin(a) * r * .115), 0x4c5053)); }
    if (fine > .6) metal.push(lathe([[R * .62, w * .3], [R * .62, w * .24], [R * .2, w * .24]], 0x8b8f91, 40), tint(new THREE.BoxGeometry(.06, R * .36, R * .3).translate(w * .3, R * .52, 0), 0x3f4346)); // brake
  }
  return [merge(tyre, true), merge(metal, true)];
}

/** A padded seat with head rest. */
export function seat(p: THREE.BufferGeometry[], x: number, y: number, z: number, w: number, color: number, fine = 1, heads = 1) {
  const soft = (a: number, b: number, c: number, X: number, Y: number, Z: number, r: number) => { const g = new THREE.SphereGeometry(1, Math.max(8, Math.round(20 * fine)), Math.max(6, Math.round(14 * fine))), q = g.attributes.position, f = (t: number) => Math.sign(t) * Math.abs(t) ** .55; for (let i = 0; i < q.count; i++) q.setXYZ(i, f(q.getX(i)), f(q.getY(i)), f(q.getZ(i))); g.scale(a, b, c).rotateX(r).translate(X, Y, Z); g.computeVertexNormals(); p.push(tint(g, color)); };
  soft(w / 2, .1, .26, x, y, z, 0); soft(w / 2, .34, .085, x, y + .33, z - .25, -.16); for (let i = 0; i < heads; i++) soft(Math.min(.14, w / 3), .095, .05, x + (i - (heads - 1) / 2) * w / heads, y + .74, z - .33, -.1);
}
