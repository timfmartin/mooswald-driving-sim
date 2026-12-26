/**
 * Test situations around the car under test, started with a key: the car ahead brakes hard, a car cuts in, a car stands in the lane.
 * Each waits for a suitable moment, plays once, and says how it went.
 */
import type { Car, Ego, Route, Traffic } from './traffic';

export const SITUATIONS = { brake: 'Car ahead brakes hard', cutin: 'Car cuts in', standing: 'Car stands in the lane' };
export type Kind = keyof typeof SITUATIONS;

/** How hard the car ahead brakes, in m/s^2. openpilot follows 1.45 s behind and brakes with 3.5 at most: this is hard, but can be done without a crash. */
const hard = (v: number) => v < 18 ? 5 : 4;
const PATIENCE = 40;    // seconds to wait for a suitable moment
const SLOWEST = 20;     // km/h, nothing starts below

type Phase = 'wait' | 'settle' | 'pass' | 'on' | 'over';
interface Run { kind: Kind; phase: Phase; /** seconds in this phase */ t: number; /** what it is waiting for */ why: string; car?: Car; /** speed of the car under test at the beginning */ v: number; /** smallest distance in metres */ gap: number; /** hardest braking in m/s^2 */ braked: number; /** where the lane change begins, how far over, how long */ from: number; off: number; long: number; still: number }

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

export class Situations {
  /** One line for the window. */
  text = '';
  private run?: Run; private lines: string[] = []; private shown = 0;
  constructor(private traffic: Traffic) {}

  /** Starts a situation as soon as possible. The same again while it is still waiting calls it off. */
  ask(kind: Kind) {
    const r = this.run; if (r && r.phase !== 'wait' && r.phase !== 'over') return;
    if (r?.car) this.release(r.car);
    if (r?.phase === 'wait' && r.kind === kind) { this.run = undefined; this.say(`${SITUATIONS[kind]}: called off`); return; }
    this.run = { kind, phase: 'wait', t: 0, why: '', v: 0, gap: Infinity, braked: 0, from: 0, off: 0, long: 0, still: 0 };
  }
  /** Call when the traffic starts again: its cars are gone. */
  clear() { this.run = undefined; this.text = ''; }
  /** Lines that have not been fetched yet, for the terminal. */
  news() { return this.lines.splice(0).join('\n'); }

  /** Call before each step of the traffic. */
  step(dt: number, ego: Ego) {
    if (this.shown > 0 && (this.shown -= dt) <= 0) this.text = '';
    const r = this.run; if (!r) return; r.t += dt; const name = SITUATIONS[r.kind];
    if (r.phase === 'wait') {
      const why = this.begin(r, ego);
      if (!why) { r.t = 0; this.say((r.phase as Phase) === 'settle' ? `${name}: in a few seconds` : `${name}: now`); } else if (r.t > PATIENCE) { this.run = undefined; this.say(`${name}: given up, ${why}`); } else if (why !== r.why) { r.why = why; this.say(`${name}: ${why}`, false); }
      return;
    }
    const c = r.car!; if (!this.traffic.cars.includes(c)) { this.run = undefined; if (r.phase !== 'over') this.say(`${name}: the other car has left the district`); return; }
    const S = Math.sin(ego.yaw), C = Math.cos(ego.yaw), dx = c.x - ego.x, dz = c.z - ego.z, ahead = dx * S + dz * C - (c.L + ego.length) / 2, side = Math.abs(dx * C - dz * S), passed = ahead < -c.L - ego.length;
    const next = (p: Phase) => { r.phase = p; r.t = 0; };
    if (r.phase === 'over') { // it drives on once the car under test has had time to stop behind it
      if (passed || r.t > 3) { this.release(c); this.run = undefined; } else if (r.kind !== 'cutin') this.hold(r, c); return;
    }
    if (r.phase === 'settle') { // a new car in front keeps about two seconds ahead before it brakes
      c.top = Math.max(4, ego.speed + clamp((2 * ego.speed - ahead) * .2, -1.5, 1.5)); if (r.t > 4) { next('on'); r.v = ego.speed; this.say(`${name}: now`); }
      return;
    }
    if (r.phase === 'pass') { if (this.pass(r, c, ego, ahead)) next('on'); else if (r.t > 12) { this.traffic.cars.splice(this.traffic.cars.indexOf(c), 1); this.run = undefined; this.say(`${name}: given up, it could not get past`); } return; }
    // it happens: measure
    if (side < (c.model.W + ego.width) / 2 + .2 && ahead > -1) r.gap = Math.min(r.gap, Math.max(0, ahead)); r.braked = Math.max(r.braked, -(ego.accel ?? 0));
    if (r.kind === 'cutin') this.pullIn(r, c); else this.hold(r, c);
    r.still = Math.abs(ego.speed) < .3 ? r.still + dt : 0;
    const how = ` (braked with up to ${r.braked.toFixed(1)} m/s²)`;
    let end = '';
    if ((ego.hit ?? 0) > .5 && ahead < 1.5 && !passed) end = `COLLISION at ${Math.round(ego.hit! * 3.6)} km/h${how}`;
    else if (passed) end = `the car under test drove past it${how}`;
    else if (r.kind === 'cutin' ? r.t > 8 : r.still > .5 && ahead < 60) end = `no contact, closest ${Number.isFinite(r.gap) ? r.gap.toFixed(1) : Math.max(0, ahead).toFixed(1)} m${how}`;
    else if (r.t > 45) end = `no result after 45 seconds${how}`;
    if (end) { next('over'); this.say(`${name}: ${end}`); }
  }

  private say(text: string, news = true) { this.text = text; this.shown = news ? 9 : Infinity; if (news) this.lines.push(text); }
  private release(c: Car) { c.force = undefined; c.top = Infinity; c.signal = 0; }
  private hold(r: Run, c: Car) { if (r.kind === 'brake') { c.force = -hard(r.v); c.top = Infinity; } else c.force = 0; }

  /** Starts if this is a good moment. Otherwise it returns the reason why not. */
  private begin(r: Run, ego: Ego): string {
    const T = this.traffic, v = ego.speed; if (v < SLOWEST / 3.6) return `waiting until you drive ${SLOWEST} km/h`;
    const here = T.lane(ego, 30, 60 + v * 12); if (!here) return 'waiting for a main road'; const { route, s } = here, last = route[route.length - 1]; r.v = v; if (last.at + last.p.len < s + 40 + v * 11) return 'waiting for more road ahead';
    /** No traffic light in between, and no lanes that cross, join or part. */
    const plain = (from: number, to: number) => !route.some(({ p, at }) => p.stops.some(([m]) => at + m > from && at + m < to) || p.sides.some((q) => at + q.to > from && at + q.from < to) || p.next.length > 1 && at + p.len > from && at + p.len < to);
    if (r.kind === 'brake') {
      const reach = Math.max(30, 3 * v), lead = T.ahead(route, s, reach + 40);
      if (lead && lead.gap < reach) { if (lead.gap < 5 || lead.car.v < 5 || lead.car.v < v * .6) return 'waiting until the car ahead drives on'; r.car = lead.car; r.phase = 'on'; return ''; }
      const gap = Math.max(15, 2 * v); if (!plain(s, s + gap + v * 7)) return 'waiting for a stretch without a junction'; if (lead && lead.gap < gap + 25) return 'waiting for room';
      r.car = T.add(route, s + gap + 5, v); r.phase = 'settle'; return '';
    }
    if (r.kind === 'standing') {
      const far = Math.max(45, 5.5 * v); if (!plain(s, s + far + 12)) return 'waiting for a stretch without a junction'; if (T.ahead(route, s, far + 16)) return 'waiting for a free road ahead';
      const c = r.car = T.add(route, s + far + 5, 0); c.v = c.a = 0; c.signal = 2; c.force = 0; r.phase = 'on'; return '';
    }
    if (!plain(s - 8, s + (v + 7) * 5.5)) return 'waiting for a stretch without a junction';
    const front = T.ahead(route, s, 80); if (front && front.gap < Math.max(5, .6 * v) + 22) return 'waiting for room ahead';
    for (const [side, back] of [[1, false], [-1, false], [1, true]] as const) { // from the left lane, from the right one, or after overtaking on the other side of the road
      const off = this.beside(route, s - 14, s + (v + 7) * (back ? 4 : 3), side, back, ego.y); if (off === undefined || !this.free(route, s - (back ? 14 : 28), s + (back ? 4.5 * (v + 21) + 20 : Math.max(25, 2 * v)), off)) continue;
      const c = r.car = T.add(route, s - ego.length - .8, v + 4, off); c.v = v + 4; r.off = off; r.phase = 'pass'; return '';
    }
    return 'waiting for a free lane next to you';
  }
  /** How far to the left the next lane is, if there is one all the way. */
  private beside(route: Route, from: number, to: number, side: number, back: boolean, y: number): number | undefined {
    let first: number | undefined;
    for (let s = from; s <= to; s += 6) {
      const [x, h, z, yaw] = this.traffic.at(route, s), w = 3.2 * side, q = this.traffic.nearest(x + Math.cos(yaw) * w, z - Math.sin(yaw) * w, s === from ? y : h, yaw, .9, back); if (!q) return;
      const off = w - q.left; first ??= off; if (Math.abs(off - first) > .7) return;
    }
    return first;
  }
  /** No car on the strip `off` metres to the left of the route. */
  private free(route: Route, from: number, to: number, off: number) {
    const near = this.traffic.cars.filter((c) => Math.abs(c.x - this.traffic.at(route, from)[0]) + Math.abs(c.z - this.traffic.at(route, from)[2]) < (to - from) * 1.5 + 10);
    for (let s = from; s <= to; s += 3) { const [x, y, z, yaw] = this.traffic.at(route, s), a = x + Math.cos(yaw) * off, b = z - Math.sin(yaw) * off; if (near.some((c) => Math.hypot(c.x - a, c.z - b) < 3.2 && Math.abs(c.y - y) < 3)) return false; }
    return true;
  }
  /** Overtakes until there is just enough room to pull in. True when it starts to do that. */
  private pass(r: Run, c: Car, ego: Ego, ahead: number) {
    const want = Math.max(5, .6 * ego.speed), v = ego.speed + clamp((want - ahead) * .8, -1, 7); c.force = Math.min(clamp((v - c.v) * 1.5, -4, 3.5), this.room(c)); c.top = Infinity;
    if (ahead < want - .7) return false; r.from = c.s; r.off = c.off; r.long = Math.max(18, 1.9 * c.v); r.v = ego.speed; c.signal = r.off > 0 ? -1 : 1; return true;
  }
  private pullIn(r: Run, c: Car) {
    const u = clamp((c.s - r.from) / r.long, 0, 1), slower = Math.max(4, r.v - 2); c.off = r.off * (1 - u * u * (3 - 2 * u)); c.slant = u < 1 ? -r.off * 6 * u * (1 - u) / r.long : 0;
    if (u < 1) c.force = Math.min(clamp((slower - c.v) * 1.2, -3, 1), this.room(c)); else { c.off = 0; c.force = undefined; c.signal = 0; c.top = r.t < 5 ? slower : Infinity; }
  }
  /** Acceleration that keeps a distance to the next car in its own lane and in the one it is going to. */
  private room(c: Car) {
    const S = Math.sin(c.yaw), C = Math.cos(c.yaw); let a = Infinity; const right = Math.min(0, -c.off) - 2, left = Math.max(0, -c.off) + 2;
    for (const o of this.traffic.cars) { const dx = o.x - c.x, dz = o.z - c.z, d = dx * S + dz * C - (o.L + c.L) / 2, l = dx * C - dz * S, same = Math.cos(o.yaw - c.yaw); if (o === c || same < 0 || d < 0 || d > 90 || l < right || l > left || Math.abs(o.y - c.y) > 3) continue;
      const faster = c.v - o.v * same, need = faster > 0 ? faster * faster / (2 * Math.max(.5, d - 5)) : 0; a = Math.min(a, need > 1.5 ? -need * 1.1 : (d - 5 - c.v * .5) * .35 - faster * .5); }
    return Math.max(-7, a);
  }
}
