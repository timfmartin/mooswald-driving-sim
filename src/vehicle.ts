import * as THREE from 'three';
import { surfaceAt } from './world/data';
import type { Physics } from './world/physics';

/** What drives the car. `steer` is the angle of the steering wheel in degrees, left is positive, as in openpilot. */
export interface Controls {
  steer: number;
  /** 0 to 1 */
  throttle: number;
  /** 0 to 1 */
  brake: number;
  /** Without throttle and brake the car slows down by itself. Off while openpilot drives: its request already is the acceleration it wants. */
  coast: boolean;
  /** Keyboard only: brake becomes reverse once the car stands. */
  reverse?: boolean;
}

/**
 * A car that answers the way openpilot expects from the one it believes to be in (Honda Civic 2022): same wheelbase, steering ratio
 * and understeer as in opendbc, so that a steering wheel angle leads to the curve openpilot calculated.
 */
export const CAR = {
  wheelbase: 2.7,
  steerRatio: 15.38,
  /** Metres from the middle of the car to the rear axle. */
  rear: 1.35,
  /** Understeer: curvature = steer / ratio / wheelbase / (1 + understeer * v^2). From mass 1326 kg, tyres 192.15 and 202.5 kN/rad, 40 % of the wheelbase in front of the centre of mass. */
  understeer: 5.64e-4,
  /** Full throttle and full brake in m/s^2, the scale used by openpilot's simulator bridge. */
  throttle: 1.6,
  brake: 4,
  maxSteer: 480,
  /** Degrees per second */
  steerRate: 400,
  steerLag: .08,
  pedalLag: .15,
  yawLag: .06,
  size: { width: 1.8, height: 1.45, length: 4.3 },
};
const RAD = Math.PI / 180;

/** Another car, seen from above. */
export interface Box { x: number; y: number; z: number; yaw: number; v: number; model: { L: number; W: number } }
/** True when two boxes on the ground overlap: there is no line along one of their sides that separates them. */
function touch(a: Box, b: Box) {
  const dx = b.x - a.x, dz = b.z - a.z, turn = b.yaw - a.yaw, c = Math.abs(Math.cos(turn)), s = Math.abs(Math.sin(turn)), A = [a.model.L / 2, a.model.W / 2], B = [b.model.L / 2, b.model.W / 2];
  const apart = (yaw: number, [l, w]: number[], [m, n]: number[]) => { const S = Math.sin(yaw), C = Math.cos(yaw); return Math.abs(dx * S + dz * C) > l + m * c + n * s || Math.abs(dx * C - dz * S) > w + m * s + n * c; };
  return Math.abs(a.y - b.y) < 2.5 && !apart(a.yaw, A, B) && !apart(b.yaw, B, A);
}

export class Vehicle {
  readonly pos = new THREE.Vector3();
  /** Heading: the car points to (sin yaw, cos yaw) in (x, z). Grows when turning left. */
  yaw = 0;
  /** m/s along the car, negative in reverse */
  speed = 0;
  accel = 0;
  /** Angle of the steering wheel in degrees */
  steer = 0;
  /** rad/s, left is positive */
  yawRate = 0;
  /** Nose up and left side up are positive, in radians. */
  pitch = 0;
  roll = 0;
  pitchRate = 0;
  rollRate = 0;
  /** Vertical speed, up is positive */
  climb = 0;
  /** Metres driven */
  way = 0;
  /** Speed lost in the last collision step in m/s, 0 when nothing was hit. */
  hit = 0;

  /** `others`: the moving cars. */
  constructor(private physics: Physics, private others: () => readonly Box[] = () => []) {}

  place(x: number, z: number, yaw: number, y = 0) {
    this.pos.set(x, surfaceAt(x, z, y), z);
    this.yaw = yaw;
    this.speed = this.accel = this.steer = this.yawRate = this.climb = this.hit = this.pitchRate = this.rollRate = this.way = 0;
    [this.pitch, this.roll] = this.slope();
  }

  /** The steering wheel angle for a curvature in 1/m at the present speed. */
  angleFor(curvature: number) {
    return curvature * CAR.wheelbase * CAR.steerRatio * (1 + CAR.understeer * this.speed ** 2) / RAD;
  }

  step(dt: number, c: Controls) {
    const n = Math.max(1, Math.round(dt / .01)), h = dt / n, p = this.pos, was = { x: p.x, y: p.y, z: p.z, pitch: this.pitch, roll: this.roll, speed: this.speed, yaw: this.yaw };
    const target = THREE.MathUtils.clamp(c.steer, -CAR.maxSteer, CAR.maxSteer);
    let yaw = this.yaw, x = p.x - Math.sin(yaw) * CAR.rear, z = p.z - Math.cos(yaw) * CAR.rear; // the rear axle rolls straight ahead
    for (let i = 0; i < n; i++) {
      this.steer += THREE.MathUtils.clamp((target - this.steer) * (1 - Math.exp(-h / CAR.steerLag)), -CAR.steerRate * h, CAR.steerRate * h);
      let want = c.throttle * CAR.throttle - c.brake * CAR.brake;
      if (c.coast) {
        want = c.throttle * 3.2 - c.brake * 7; // a person at the pedals gets the whole car
        if (Math.abs(this.speed) > .02) want -= Math.sign(this.speed) * (.18 + .0006 * this.speed ** 2 + (c.throttle ? 0 : .5));
        if (c.reverse && c.brake > 0 && this.speed <= .05) want = this.speed > -4 ? -1.6 * c.brake : 0;
        else if (this.speed < -.05 && c.throttle > 0) want = 5 * c.throttle;
      }
      this.accel += (want - this.accel) * (1 - Math.exp(-h / CAR.pedalLag));
      const v = this.speed + this.accel * h, back = c.coast && c.reverse;
      if (this.speed > 0 && v <= 0 || !back && v < 0 || c.coast && !c.throttle && !c.brake && Math.abs(v) < .06) { this.speed = 0; this.accel = 0; } else this.speed = v;
      const rate = this.speed * Math.tan(this.steer * RAD / CAR.steerRatio) / CAR.wheelbase / (1 + CAR.understeer * this.speed ** 2);
      this.yawRate += (rate - this.yawRate) * (1 - Math.exp(-h / CAR.yawLag));
      if (this.speed === 0) this.yawRate = 0;
      const mid = yaw + this.yawRate * h / 2;
      x += Math.sin(mid) * this.speed * h; z += Math.cos(mid) * this.speed * h; yaw += this.yawRate * h;
    }
    const dx = x + Math.sin(yaw) * CAR.rear - p.x, dz = z + Math.cos(yaw) * CAR.rear - p.z, planned = Math.hypot(dx, dz);
    this.yaw = this.physics.drive(p, this.yaw, yaw, dx, dz);
    const model = { L: CAR.size.length, W: CAR.size.width }, near = this.others().filter((o) => Math.abs(o.x - p.x) + Math.abs(o.z - p.z) < 12), now: Box = { x: p.x, y: p.y, z: p.z, yaw: this.yaw, v: this.speed, model }, before: Box = { ...now, x: was.x, z: was.z, yaw: was.yaw };
    const away = (a: Box, o: Box) => Math.hypot(a.x - o.x, a.z - o.z), other = near.find((o) => touch(now, o) && !(touch(before, o) && away(now, o) > away(before, o)));
    if (other) { p.set(was.x, was.y, was.z); this.yaw = was.yaw; } // it stays where it was; driving apart is allowed
    const real = Math.hypot(p.x - was.x, p.z - was.z);
    this.hit = 0;
    if (other) { const along = other.v * Math.cos(other.yaw - this.yaw); this.hit = Math.max(.6, Math.abs(this.speed - along)); this.speed = this.speed > 0 ? Math.max(0, Math.min(this.speed, along * .9)) : 0; this.accel = 0; }
    else if (planned > .005 && real < planned * .9) { // something is in the way
      const kept = ((p.x - was.x) * dx + (p.z - was.z) * dz) / planned / planned;
      this.hit = Math.abs(this.speed) * (1 - Math.max(0, kept)); this.speed *= Math.max(0, kept); this.accel = 0;
    }
    this.way += real;
    // springs: the body follows the ground a little late
    const [pitch, roll] = this.slope(), k = 1 - Math.exp(-dt / .12);
    this.pitch += (pitch - this.pitch) * k; this.roll += (roll - this.roll) * k;
    this.pitchRate = (this.pitch - was.pitch) / dt; this.rollRate = (this.roll - was.roll) / dt;
    this.climb = (p.y - was.y) / dt;
  }

  /** Slope of the ground under the wheels: [pitch, roll]. Limited, because next to a wall one wheel would stand far below the others. */
  private slope(): [number, number] {
    const p = this.pos, sx = Math.sin(this.yaw), cx = Math.cos(this.yaw);
    const h = (ahead: number, left: number) => surfaceAt(p.x + sx * ahead + cx * left, p.z + cx * ahead - sx * left, p.y);
    const lim = (a: number) => THREE.MathUtils.clamp(a, -.35, .35);
    return [lim(Math.atan2(h(1.35, 0) - h(-1.35, 0), 2.7)), lim(Math.atan2(h(0, .78) - h(0, -.78), 1.56))];
  }
}
