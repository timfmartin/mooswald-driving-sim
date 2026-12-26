/**
 * The other cars. They drive in the lanes of pipeline/lanes.py, keep their distance (intelligent driver model), stop at red lights, give
 * way where lanes cross or merge, and treat the car under test like any other car. Seeded, so the same start gives the same traffic.
 */

/** public/world/lanes.json. Lengths in metres, points in centimetres. */
export interface Net {
  /** p: x, z pairs along the lane. up: 1 on a bridge, per point. rank: 0 turning curve, 1 slip road, 2 main road. stops: [metres along, number of the traffic light]. limit: [from metre, km/h]. */
  pieces: { p: number[]; up: 0 | number[]; next: number[]; rank: number; stops: [number, number][]; limit: [number, number][] }[];
  /** Two pieces in each other's way: [piece, from, to, other piece, from, to]. */
  crossings: [number, number, number, number, number, number][];
}
/** What the simulation has to know about a model of car. Lengths in metres; the axles count from the middle, `share` is how common it is. */
export interface Model { L: number; W: number; wheel: number; front: number; rear: number; share: number; colours: number }
/** The car under test. */
export interface Ego { x: number; y: number; z: number; yaw: number; speed: number; width: number; length: number; /** speed lost in a collision just now, and acceleration, in m/s and m/s^2 */ hit?: number; accel?: number }
export interface Options { net: Net; models: Model[]; height: (x: number, z: number, bridge: boolean) => number; /** bits as in roads.ts: 1 red, 2 yellow, 4 green */ light: (i: number, t: number) => number; random: (seed: number) => () => number }

/** Metres of lane for each car. */
export const TRAFFIC = { none: Infinity, light: 180, normal: 90, dense: 50 };
export type Amount = keyof typeof TRAFFIC;

/** Lamps that are lit, added up. */
export const LIT = { brake: 1, left: 2, right: 4, day: 8 };

const SPACE = 2.2;      // metres between standing cars
const BRAKE = 2;        // comfortable braking in m/s^2
const SIDEWAYS = 2;     // in curves, m/s^2
const LINE = .7;        // metres kept before stop lines and crossings
const WARM = 30;        // seconds the traffic runs before anyone sees it
const STEP = .1;        // longest step in seconds

export class Piece {
  readonly x: Float64Array; readonly z: Float64Array; readonly y: Float64Array; readonly s: Float64Array; /** speed that is right at each point, in m/s */ readonly cap: Float64Array;
  readonly n: number; readonly len: number; readonly rank: number; readonly stops: [number, number][]; /** change of heading in radians, left is positive */ readonly turn: number;
  next: Piece[] = []; before: Piece[] = []; first = true; sides: Side[] = []; /** pieces that begin at the same point, and how far they stay together */ beside: [Piece, number][] = []; on: Spot[] = [];
  constructor(readonly id: number, raw: Net['pieces'][number], height: Options['height']) {
    const n = this.n = raw.p.length / 2; this.rank = raw.rank; this.stops = raw.stops;
    [this.x, this.z, this.y, this.s, this.cap] = [0, 0, 0, 0, 0].map(() => new Float64Array(n)); const { x, z, y, s, cap } = this;
    for (let i = 0; i < n; i++) { x[i] = raw.p[i * 2] / 100; z[i] = raw.p[i * 2 + 1] / 100; y[i] = height(x[i], z[i], !!raw.up && !!raw.up[i]); if (i) s[i] = s[i - 1] + Math.hypot(x[i] - x[i - 1], z[i] - z[i - 1]); }
    this.len = s[n - 1]; const dir = (i: number, j: number) => Math.atan2(x[j] - x[i], z[j] - z[i]); this.turn = 0; for (let i = 2; i < n; i++) this.turn += wrap(dir(i - 1, i) - dir(i - 2, i - 1));
    for (let i = 0, k = 0; i < n; i++) {
      while (k + 1 < raw.limit.length && raw.limit[k + 1][0] <= s[i]) k++;
      const a = Math.max(0, i - 2), b = Math.min(n - 1, i + 2), m = i === a ? i + 1 : i === b ? i - 1 : i, bend = b - a > 1 ? Math.abs(wrap(dir(m, b) - dir(a, m))) / ((s[b] - s[a]) / 2) : 0;
      cap[i] = Math.min(raw.limit[k][1] / 3.6, Math.sqrt(SIDEWAYS / Math.max(bend, 1e-4)));
    }
    for (let i = n - 2; i >= 0; i--) cap[i] = Math.min(cap[i], Math.sqrt(cap[i + 1] ** 2 + 2 * .7 * BRAKE * (s[i + 1] - s[i])));
  }
  /** Number of the point before `at` metres. */
  seek(at: number) { let i = Math.min(this.n - 2, Math.max(0, Math.floor(at / this.len * (this.n - 1)))); while (i > 0 && this.s[i] > at) i--; while (i < this.n - 2 && this.s[i + 1] < at) i++; return i; }
  speed(at: number) { const i = this.seek(at), f = clamp((at - this.s[i]) / (this.s[i + 1] - this.s[i]), 0, 1); return this.cap[i] + (this.cap[i + 1] - this.cap[i]) * f; }
}
/** One of the two pieces at a crossing. `along`: both go the same way and merge, so cars can follow each other through. */
interface Side { piece: Piece; from: number; to: number; along: boolean; other: Side; visits: Visit[] }
interface Spot { car: Driver; tail: number; front: number }
interface Driver { id: number; v: number; L: number }
/** A car that is in a crossing or will be soon. `in` and `out`: metres until its front arrives and its tail has left; `a` and `b`: the same in seconds. */
interface Visit { car: Driver; side: Side; in: number; out: number; a: number; b: number; rank: number; /** cannot stop any more */ firm: boolean; /** stands, and something else keeps it there */ stuck: boolean }

/** Lanes one after the other, and where they begin in metres driven. */
export type Route = { p: Piece; at: number }[];

export class Car implements Driver {
  x = 0; y = 0; z = 0; yaw = 0; /** nose down is positive */ tilt = 0; /** turn of the wheels in radians */ spin = 0; /** angle of the front wheels, left is positive */ steer = 0;
  brake = false; /** what is lit, see LIT */ lights = 0; v = 0; a = 0;
  /** Metres driven, counted at the front bumper. */
  s = 0;
  /** Lanes under and ahead of the car, and where they begin in metres driven. */
  route: Route = [];
  // for the test situations, see situations.ts
  /** Acceleration that replaces the driver's own decision. */
  force?: number;
  /** Speed the driver does not go beyond. */
  top = Infinity;
  /** Metres to the left of its lane, and how much that changes per metre driven. */
  off = 0; slant = 0;
  /** Indicator that is on for another reason than a turn: 1 left, -1 right, 2 both. */
  signal = 0;
  visits: Visit[] = []; wait = 0; stuck = false; /** traffic light passed last, and where */ light = -1; lit = 0;
  constructor(readonly id: number, /** number of the model */ readonly k: number, readonly c: number, readonly plate: number, readonly model: Model, readonly pace: number, readonly gap: number, readonly pull: number) {}
  get L() { return this.model.L; }
}

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v)), wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

/** Seconds until `d` metres have been driven, for someone who drives `v` and speeds up to `top`. */
function after(d: number, v: number, top: number) { if (d <= 0) return 0; const end = Math.max(v, Math.min(top, Math.sqrt(v * v + 2.8 * d))); return 2 * d / (v + end + .01); }

/** All the crossings two cars share, as one: who goes first is settled once for all of them. */
function whole(a: Visit | undefined, b: Visit): Visit { return a ? { ...a, side: a.side.along ? b.side : a.side, in: Math.min(a.in, b.in), out: Math.max(a.out, b.out), a: Math.min(a.a, b.a), b: Math.max(a.b, b.b), rank: Math.min(a.rank, b.rank), firm: a.firm || b.firm } : b; }
/** True when the car of `m` goes before the one of `o`. Gives opposite answers to the two of them. */
function first(m: Visit, o: Visit): boolean {
  const mi = m.in <= 0, oi = o.in <= 0; if (mi !== oi) return mi;
  if (mi) { const p = m.out - m.car.L, q = o.out - o.car.L; return p === q ? m.car.id < o.car.id : p < q; }
  if (m.firm !== o.firm) return m.firm;
  if (m.stuck !== o.stuck) return o.stuck;
  if (!m.firm && Math.abs(m.rank - o.rank) > .3) { const [h, l] = m.rank > o.rank ? [m, o] : [o, m], fits = l.b + (m.side.along ? 1 : 1.5) < h.a; return (m === h) !== fits; }
  return m.a === o.a ? m.car.id < o.car.id : m.a < o.a;
}

export class Traffic {
  cars: Car[] = [];
  /** Cars taken out because they could not get on for a long time. Stays 0 when all is well. */
  lost = 0;
  private pieces: Piece[]; private sides: Side[] = []; private sources: Piece[]; private grid = new Map<number, [Piece, number][]>(); private random = Math.random; private count = 0; private due = 0; private time = 0; private share: number;

  private amount: Amount = 'none';
  constructor(private o: Options) {
    const P = this.pieces = o.net.pieces.map((raw, i) => new Piece(i, raw, o.height));
    o.net.pieces.forEach((raw, i) => { P[i].next = raw.next.map((n) => { P[n].first = false; P[n].before.push(P[i]); return P[n]; }); });
    this.sources = P.filter((p) => p.first && p.len > 20); this.share = o.models.reduce((t, m) => t + m.share, 0);
    for (const p of P) for (const a of p.next) for (const b of p.next) if (a !== b && !a.beside.some(([q]) => q === b)) a.beside.push([b, together(a, b)]);
    for (const [a, b, c, d, e, f] of o.net.crossings) {
      if (Math.abs(P[a].y[P[a].seek((b + c) / 2)] - P[d].y[P[d].seek((e + f) / 2)]) > 2.5) continue; // one passes above the other
      const way = (p: Piece, at: number) => { const i = p.seek(at); return Math.atan2(p.x[i + 1] - p.x[i], p.z[i + 1] - p.z[i]); }, along = Math.cos(way(P[a], (b + c) / 2) - way(P[d], (e + f) / 2)) > .8;
      const s = { piece: P[a], from: b, to: c, along, visits: [] } as unknown as Side, t: Side = { piece: P[d], from: e, to: f, along, visits: [], other: s }; s.other = t; P[a].sides.push(s); P[d].sides.push(t); this.sides.push(s, t);
    }
    for (const p of P) for (let i = 0; i < p.n - 1; i++) { const k = key(p.x[i], p.z[i]); (this.grid.get(k) ?? this.grid.set(k, []).get(k)!).push([p, i]); }
  }

  /** New traffic with room around the car under test. Returns the time the traffic lights have to show now. */
  reset(ego: Ego, amount: Amount): number {
    this.amount = amount; this.cars = []; this.random = this.o.random(11); this.count = this.lost = this.due = this.time = 0; if (amount === 'none') return WARM;
    const long = this.pieces.filter((p) => p.len > 25), total = long.reduce((t, p) => t + p.len, 0), want = this.target;
    for (let tries = 0; this.cars.length < want && tries < want * 8; tries++) {
      let t = this.random() * total, i = 0; while (i < long.length - 1 && (t -= long[i].len) > 0) i++;
      const p = long[i], c = this.make(), s = c.L + 2 + this.random() * Math.max(0, p.len - c.L - 6), v = p.speed(s) * .8;
      if (this.cars.some((q) => q.route[0].p === p && Math.abs(q.s - s) < 14 + v) || p.sides.some((q) => s > q.from - 6 && s - c.L < q.to + 2)) continue;
      this.enter(c, p, s, v);
    }
    for (let t = 0; t < WARM; t += STEP) this.advance(STEP, t);
    const S = Math.sin(ego.yaw), C = Math.cos(ego.yaw);
    this.cars = this.cars.filter((c) => { const dx = c.x - ego.x, dz = c.z - ego.z, ahead = dx * S + dz * C; return Math.abs(c.y - ego.y) > 3 || Math.abs(dx * C - dz * S) > 2.6 || ahead < -30 || ahead > 45; });
    return WARM;
  }
  /** Lets `dt` seconds pass. `clock` is the time of the traffic lights at the beginning. */
  step(dt: number, clock: number, ego?: Ego) { if (this.amount === 'none' && !this.cars.length) return; const n = Math.max(1, Math.ceil(dt / STEP - 1e-6)); for (let i = 0; i < n; i++) this.advance(dt / n, clock + dt * i / n, ego); }

  private get target() { return Math.round(this.pieces.reduce((t, p) => t + (p.rank ? p.len : 0), 0) / TRAFFIC[this.amount]); }
  private make() {
    const r = this.random; let t = r() * this.share, k = 0; const M = this.o.models; while (k < M.length - 1 && (t -= M[k].share) > 0) k++;
    return new Car(this.count++, k, Math.floor(r() ** 1.3 * M[k].colours), Math.floor(r() * 16), M[k], .9 + r() * .15, 1.1 + r() * .6, 1.3 + r() * .6);
  }
  private enter(c: Car, p: Piece, s: number, v: number) { this.place(c, [{ p, at: 0 }], s, v); }
  private place(c: Car, route: Route, s: number, v: number) { c.route = route; c.s = s; c.v = v; this.extend(c); c.v = Math.min(v, this.wish(c, 130)); this.pose(c, 0); this.cars.push(c); }
  /** The speed that is right now, with the curves and limits ahead in mind. */
  private wish(c: Car, reach: number) { let top = Infinity; for (const { p, at } of c.route) { const d = at - c.s; if (d > reach) break; if (d + p.len >= 0) top = Math.min(top, d > 0 ? Math.sqrt(p.cap[0] ** 2 + 2 * .7 * BRAKE * d) : p.speed(-d)); } return Math.max(1.5, Math.min(top * c.pace, c.top)); }
  /** Chooses the way ahead: mostly straight on. */
  private extend(c: Car) {
    for (let e = c.route[c.route.length - 1]; e.p.next.length && e.at + e.p.len < c.s + 130; c.route.push(e)) {
      const n = e.p.next, w = n.map((p): number => p.rank && Math.abs(p.turn) < .5 ? 3 : 1); let t = this.random() * w.reduce((a, b) => a + b), i = 0; while (i < n.length - 1 && (t -= w[i]) > 0) i++;
      e = { p: n[i], at: e.at + e.p.len };
    }
    while (c.route.length > 1 && c.route[1].at < c.s - c.L - 3) c.route.shift();
  }

  private advance(dt: number, clock: number, ego?: Ego) {
    this.time += dt; const loose = this.cars.filter((c) => Math.abs(c.off) > .3).map((c) => ({ car: c, box: { x: c.x, y: c.y, z: c.z, yaw: c.yaw, speed: c.v, width: c.model.W, length: c.L } }));
    for (const p of this.pieces) p.on.length = 0;
    for (const s of this.sides) s.visits.length = 0;
    for (const c of this.cars) for (const { p, at } of c.route) { if (at > c.s) break; if (at + p.len >= c.s - c.L) p.on.push({ car: c, tail: c.s - c.L - at, front: c.s - at }); }
    const holds = this.cars.map((c) => this.announce(c, clock)); if (ego) this.announceEgo(ego, clock);
    this.cars.forEach((c, i) => { let want = this.decide(c, holds[i], ego, dt); if (c.force !== undefined) { want = Math.abs(c.off) > .3 ? c.force : Math.min(want, c.force); c.brake = c.force < -.5; }
      for (const o of loose) if (o.car !== c && c.force === undefined) { const e = this.behind(c, o.box, 30 + c.v * 5); if (e) { want = Math.min(want, Math.max(-8, follow(c, 60, e[0], e[1]))); if (want < -.7) c.brake = true; } } // one that is between two lanes
      c.a = clamp(want, c.a - 9 * dt, c.a + 3 * dt); if (c.a < 0 && c.v < .3 && want < 0) c.a = want; });
    for (const c of this.cars) {
      const v = Math.max(0, c.v + c.a * dt), s = c.s; c.s += (c.v + v) / 2 * dt; c.v = v; for (const { p, at } of c.route) for (const [m, li] of p.stops) if (at + m >= s && at + m < c.s) { c.light = li; c.lit = at + m; } if (!v && c.a < 0) c.a = 0;
      this.extend(c); this.pose(c, dt);
    }
    const n = this.cars.length; this.cars = this.cars.filter((c) => {
      const e = c.route[c.route.length - 1]; if (!e.p.next.length && c.s > e.at + e.p.len) return false; // out of the district
      if (c.wait > 90 && !(ego && Math.hypot(c.x - ego.x, c.z - ego.z) < 150)) { this.lost++; return false; } return true;
    });
    if (n > this.cars.length) this.due = 0; this.refill(dt, ego);
  }

  /** New cars come in at the edge of the district. */
  private refill(dt: number, ego?: Ego) {
    if ((this.due -= dt) > 0 || this.cars.length >= this.target) return; this.due = .3 + this.random() * 1.2;
    const w = this.sources.map((p): number => p.rank === 2 ? 3 : 1); let t = this.random() * w.reduce((a, b) => a + b), i = 0; while (i < w.length - 1 && (t -= w[i]) > 0) i++;
    const p = this.sources[i], c = this.make(); let v = p.speed(c.L) * c.pace, room = Infinity;
    for (const q of [p, ...p.next]) for (const o of q.on) { const d = o.tail + (q === p ? 0 : p.len) - c.L; if (d < room) { room = d; if (d < 60) v = Math.min(v, o.car.v + 1); } }
    if (room < 5 + v * 1.4 || ego && Math.hypot(p.x[0] - ego.x, p.z[0] - ego.z) < 40) return; this.enter(c, p, c.L + .1, v);
  }

  /** Metres until the first red light where the driver stops, seen from `s` with `v` m/s. */
  private red(route: { p: Piece; at: number }[], s: number, v: number, reach: number, clock: number) {
    for (const { p, at } of route) {
      if (at - s > reach) break;
      for (const [m, li] of p.stops) { const d = at + m - s; if (d < 0 || d > reach) continue; const b = this.o.light(li, clock); if (!(b & 4) && (v < 1 || d > (b === 2 ? v * v / 6 + LINE : v * v / 12))) return d; }
    }
    return Infinity;
  }
  /** Tells the crossings ahead that this car is coming. Returns the distance to a red light. */
  private announce(c: Car, clock: number) {
    const reach = 25 + c.v * 3.5 + c.v * c.v / 5, hold = this.red(c.route, c.s, c.v, reach, clock); c.visits.length = 0;
    const clears = c.light >= 0 && c.s - c.lit < 45 && !(this.o.light(c.light, clock) & 4) ? 3 : 0; // still in the junction after the light has changed: the others let it out
    for (const { p, at } of c.route) {
      if (at - c.s > reach) break;
      for (const side of p.sides) {
        const a = at + side.from - c.s, b = at + side.to - c.s + c.L; if (b <= 0 || a > reach || a > hold) continue;
        const top = Math.max(2, p.speed(side.from)), v: Visit = { car: c, side, in: a, out: b, a: after(a, c.v, top), b: after(b, c.v, top), rank: p.rank + clears + Math.min(2.5, c.wait / 15), firm: a < c.v * c.v / 7 + .3, stuck: c.stuck && c.v < .5 }; side.visits.push(v); c.visits.push(v);
      }
    }
    c.visits.sort((a, b) => a.in - b.in); return hold;
  }
  /** The car under test counts like the others, on every way it could take from its lane. */
  private announceEgo(e: Ego, clock: number) {
    const v = Math.max(0, e.speed), reach = 12 + v * 2.5 + v * v / 5, S = Math.sin(e.yaw), C = Math.cos(e.yaw), car: Driver = { id: -1, v, L: e.length }, near = new Map<Piece, number>(), fx = e.x + S * e.length / 2, fz = e.z + C * e.length / 2; let nearest = 1.5;
    for (const dx of [-8, 0, 8]) for (const dz of [-8, 0, 8]) for (const [p, i] of this.grid.get(key(fx + dx, fz + dz)) ?? []) {
      const ux = p.x[i + 1] - p.x[i], uz = p.z[i + 1] - p.z[i], l = Math.hypot(ux, uz), t = ((fx - p.x[i]) * ux + (fz - p.z[i]) * uz) / l; if (t < 0 || t > l || (ux * S + uz * C) / l < .75 || Math.abs(p.y[i] - e.y) > 2.5) continue;
      const d = Math.abs((fx - p.x[i]) * uz - (fz - p.z[i]) * ux) / l; if (d < 1.5) near.set(p, p.s[i] + t); nearest = Math.min(nearest, d);
    }
    const seen = new Set<Side>(), go = (p: Piece, at: number, hold: number) => {
      hold = Math.min(hold, this.red([{ p, at }], 0, v, reach, clock));
      for (const side of p.sides) { const a = at + side.from, b = at + side.to + e.length; if (b <= 0 || a > reach || a > hold || seen.has(side)) continue; seen.add(side); const top = Math.max(2, p.speed(side.from)); side.visits.push({ car, side, in: a, out: b, a: after(a, v, top), b: after(b, v, top), rank: p.rank, firm: a < v * v / 6 + .3, stuck: v < .3 }); }
      if (at + p.len < reach && at + p.len < hold) for (const n of p.next) go(n, at + p.len, hold);
    };
    for (const [p, s] of near) go(p, -s, Infinity);
  }

  /** The acceleration this driver wants. */
  private decide(c: Car, hold: number, ego: Ego | undefined, dt: number) {
    const reach = 30 + c.v * 3 + c.v * c.v / 4; const top = this.wish(c, reach); let gap = Infinity, lead = 0;
    for (const { p, at } of c.route) {
      const d = at - c.s; if (d > reach) break; if (d + p.len < 0) continue;
      if (gap < Infinity) continue;
      for (const o of p.on) if (o.car !== c && d + o.front > 0 && d + o.tail < gap) { gap = d + o.tail; lead = o.car.v; }
      for (const [q, end] of p.beside) for (const o of q.on) if (o.car !== c && o.tail < end && d + o.front > 0 && d + o.tail < gap) { gap = d + o.tail; lead = o.car.v; }
    }
    let a = follow(c, top, gap, lead); const free = a;
    if (ego) { const e = this.behind(c, ego, reach); if (e) { a = Math.min(a, follow(c, top, e[0], e[1])); if (e[0] < gap) [gap, lead] = e; } }
    if (hold < Infinity) a = Math.min(a, stopAt(c, hold - LINE, a));
    // crossings: the first one where someone else goes before decides where to stop
    let halt = Infinity, yields = false; const V = c.visits, across = (v: Visit) => !v.side.along, pairs = new Map<Driver, [Visit, Visit]>();
    for (const m of V) for (const o of m.side.other.visits) if (o.car !== c) { const q = pairs.get(o.car); pairs.set(o.car, [whole(q?.[0], m), whole(q?.[1], o)]); }
    const before = new Set<Driver>(); for (const [o, [m, n]] of pairs) if (!first(m, n)) before.add(o);
    for (let i = 0; i < V.length && halt === Infinity; i++) {
      const m = V[i]; let stop = false;
      for (const o of m.side.other.visits) {
        if (o.car === c) continue; const waits = before.has(o.car);
        if (across(m)) { if (m.in > 0 && (o.in <= 0 || waits && o.a < m.b + 1.2 && o.b + .3 > m.a)) stop = yields = true; } else if (waits) {
          const d = m.out - c.L - o.out, w = follow(c, top, d, o.car.v); a = Math.min(a, m.in > 0 ? Math.max(w, -3) : Math.max(w, -6)); if (d < 1 && m.in > 0) stop = yields = true; // side by side: fall back before the lanes come together
        }
      }
      if (!stop && across(m) && m.in > 0 && lead < 2 && gap < m.out + 1) stop = true; // no room behind the crossing
      if (!stop) continue;
      let j = i; while (j > 0 && V[j - 1].in > c.v * c.v / 8 + LINE && across(V[j - 1]) && V[j].in - (V[j - 1].out - c.L) < c.L + 1.5) j--; // do not wait in the middle of the crossing before
      halt = V[j].in;
    }
    if (halt < Infinity) a = Math.min(a, stopAt(c, halt - LINE, a));
    c.wait = c.v > 2 ? 0 : c.v < .3 && yields ? c.wait + dt : c.wait; c.stuck = !yields && halt < Infinity || gap < 4;
    c.brake = c.brake ? a < -.15 || c.v < .1 && a < .2 : a < -.7 || c.v < .1 && free < .2; return Math.max(-8, a);
  }
  /** Distance to the car under test and its speed, if it is in the way. */
  private behind(c: Car, e: Ego, reach: number): [number, number] | undefined {
    if (Math.hypot(e.x - c.x, e.z - c.z) > reach + 10) return; const S = Math.sin(e.yaw), C = Math.cos(e.yaw), W = (e.width + c.model.W) / 2 + .2, H = e.length / 2;
    for (const { p, at } of c.route) {
      if (at - c.s > reach) return; if (at + p.len < c.s) continue;
      for (let i = p.seek(Math.max(0, c.s - at)); i < p.n - 1; i++) {
        const l = p.s[i + 1] - p.s[i]; if (Math.hypot(p.x[i] - e.x, p.z[i] - e.z) > l + W + H) continue;
        for (let t = 0; t < l; t += .5) {
          const d = at + p.s[i] + t - c.s; if (d < -.3) continue; const dx = p.x[i] + (p.x[i + 1] - p.x[i]) * t / l - e.x, dz = p.z[i] + (p.z[i + 1] - p.z[i]) * t / l - e.z;
          if (Math.abs(dx * S + dz * C) < H && Math.abs(dx * C - dz * S) < W && Math.abs(p.y[i] - e.y) < 3) return [Math.max(0, d), e.speed * ((p.x[i + 1] - p.x[i]) * S + (p.z[i + 1] - p.z[i]) * C) / l];
        }
      }
    }
  }

  // ---------- for the test situations ----------
  /** The lane under the car under test, from `back` metres behind its front to `reach` metres ahead, straight on where the lane divides. `s`: its front on it. */
  lane(e: Ego, back: number, reach: number): { route: Route; s: number } | undefined {
    const S = Math.sin(e.yaw), C = Math.cos(e.yaw), hit = this.nearest(e.x + S * e.length / 2, e.z + C * e.length / 2, e.y, e.yaw, 1.3); if (!hit) return;
    const straight = (n: Piece[]) => n.reduce((a, b) => Math.abs(b.turn) - b.rank * .2 < Math.abs(a.turn) - a.rank * .2 ? b : a), route: Route = [{ p: hit.p, at: 0 }], s = hit.at;
    while (route[0].at > s - back && route[0].p.before.length) { const p = straight(route[0].p.before); route.unshift({ p, at: route[0].at - p.len }); }
    for (let q = route[route.length - 1]; q.at + q.p.len < s + reach && q.p.next.length; q = route[route.length - 1]) route.push({ p: straight(q.p.next), at: q.at + q.p.len });
    return { route, s };
  }
  /** The lane closest to a point that goes the same way as `yaw`, or the opposite way with `back`. `left`: metres from the lane to the point, to the left of `yaw`. */
  nearest(x: number, z: number, y: number, yaw: number, within: number, back = false) {
    let best: { p: Piece; at: number; left: number } | undefined; const S = Math.sin(yaw), C = Math.cos(yaw);
    for (const dx of [-8, 0, 8]) for (const dz of [-8, 0, 8]) for (const [p, i] of this.grid.get(key(x + dx, z + dz)) ?? []) {
      const ux = p.x[i + 1] - p.x[i], uz = p.z[i + 1] - p.z[i], l = Math.hypot(ux, uz), t = ((x - p.x[i]) * ux + (z - p.z[i]) * uz) / l, c = (ux * S + uz * C) / l * (back ? -1 : 1); if (t < 0 || t > l || c < .85 || Math.abs(p.y[i] - y) > 2) continue;
      const left = ((x - p.x[i]) * uz - (z - p.z[i]) * ux) / l * (back ? -1 : 1); if (Math.abs(left) < within && (!best || Math.abs(left) < Math.abs(best.left))) best = { p, at: p.s[i] + t, left };
    }
    return best;
  }
  /** Position and heading of a route at `s`. */
  at(route: Route, s: number) { return this.point({ route }, s); }
  /** The next car on a route in front of `s`, and the metres to its rear. */
  ahead(route: Route, s: number, reach: number) {
    let car: Car | undefined, gap = reach; for (const c of this.cars) for (const { p, at } of route) for (const q of c.route) if (q.p === p) { const d = at + c.s - c.L - q.at - s; if (d + c.L > 0 && d < gap && q.at <= c.s && q.at + p.len > c.s - c.L) { gap = d; car = c; } }
    return car && { car, gap };
  }
  /** Puts a new car on a route with its front at `s`. */
  add(route: Route, s: number, v: number, off = 0) { const c = this.make(); c.off = off; this.place(c, route.map((q) => ({ ...q })), s, v); return c; }

  /** Puts the car on its lane: both axles are on the line. */
  private pose(c: Car, dt: number) {
    const m = c.model, s = c.s - m.L / 2, f = this.point(c, s + m.front), r = this.point(c, s + m.rear), k = -m.rear / (m.front - m.rear); let dx = f[0] - r[0], dz = f[2] - r[2], l = Math.hypot(dx, dz) || 1;
    if (c.off || c.slant) { // beside the lane; the front is further over than the rear while it changes
      for (const [q, o] of [[f, c.off + c.slant * m.front], [r, c.off + c.slant * m.rear]] as const) { q[0] += Math.cos(q[3]) * o; q[2] -= Math.sin(q[3]) * o; const h = [true, false].map((up) => this.o.height(q[0], q[2], up)).sort((a, b) => Math.abs(a - q[1]) - Math.abs(b - q[1]))[0]; if (Math.abs(h - q[1]) < .8) q[1] = h; }
      dx = f[0] - r[0]; dz = f[2] - r[2]; l = Math.hypot(dx, dz) || 1;
    }
    c.x = r[0] + dx * k; c.y = r[1] + (f[1] - r[1]) * k; c.z = r[2] + dz * k; c.yaw = Math.atan2(dx, dz); c.tilt = -Math.atan2(f[1] - r[1], l);
    c.spin = (c.spin + c.v * dt / m.wheel) % (2 * Math.PI); c.steer = clamp(wrap(f[3] - c.yaw), -.6, .6);
    let side = c.signal; if (!side) for (const { p, at } of c.route) if (at + p.len > c.s - m.L / 2 && at - c.s < 32 && !p.rank && Math.abs(p.turn) > .45) { side = p.turn; break; }
    c.lights = LIT.day + (c.brake ? LIT.brake : 0) + (side && Math.floor(this.time * 2.8 + c.id * .37) % 2 ? side === 2 ? LIT.left + LIT.right : side > 0 ? LIT.left : LIT.right : 0);
  }
  /** x, y, z and heading of the lane, `s` metres driven. */
  private point(c: { route: Route }, s: number): [number, number, number, number] {
    let e = c.route[0]; for (const q of c.route) { if (q.at > s) break; e = q; }
    const p = e.p, i = p.seek(s - e.at), f = (s - e.at - p.s[i]) / (p.s[i + 1] - p.s[i]); return [p.x[i] + (p.x[i + 1] - p.x[i]) * f, p.y[i] + (p.y[i + 1] - p.y[i]) * f, p.z[i] + (p.z[i + 1] - p.z[i]) * f, Math.atan2(p.x[i + 1] - p.x[i], p.z[i + 1] - p.z[i])];
  }
}

const key = (x: number, z: number) => Math.floor(x / 8 + 200) * 1000 + Math.floor(z / 8 + 200);
/** How many metres two pieces from the same point stay closer together than a car is wide. */
function together(a: Piece, b: Piece) { const n = Math.min(a.len, b.len); let s = 0; for (; s < n; s++) { const i = a.seek(s), f = (s - a.s[i]) / (a.s[i + 1] - a.s[i]), x = a.x[i] + (a.x[i + 1] - a.x[i]) * f, z = a.z[i] + (a.z[i + 1] - a.z[i]) * f; let d = 1e9; for (let j = Math.max(0, b.seek(s) - 3); j < Math.min(b.n, b.seek(s) + 5); j++) d = Math.min(d, Math.hypot(b.x[j] - x, b.z[j] - z)); if (d > 2.6) break; } return s; }
/** Acceleration to come to rest after `d` metres: roll, then brake evenly. `a` is what the driver would do otherwise. */
function stopAt(c: Car, d: number, a: number) { const need = c.v * c.v / (2 * Math.max(d, .05)); return need > 1.4 ? -need * 1.03 : need > .7 ? Math.min(a, -.2) : d < .15 ? -1.5 : a; }
/** Intelligent driver model: acceleration for a wish speed, a gap and the speed of the car in front. */
function follow(c: Car, top: number, gap: number, lead: number) {
  const free = c.v > top ? -BRAKE * (1 - (top / c.v) ** 2) : c.pull * (1 - (c.v / top) ** 4); if (gap === Infinity) return free;
  const want = SPACE + Math.max(0, c.v * c.gap + c.v * (c.v - lead) / (2 * Math.sqrt(c.pull * BRAKE))); return free - c.pull * (want / Math.max(.1, gap)) ** 2;
}
