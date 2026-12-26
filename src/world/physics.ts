import RAPIER from '@dimforge/rapier3d-compat';
import * as THREE from 'three';
import { surfaceAt } from './data';
import type { Obstacle } from './street';

/** The car gets this far from the middle of the district in metres, along both axes. */
export const EDGE = 980;
const turn = (a: number) => ({ x: 0, y: Math.sin(a / 2), z: 0, w: Math.cos(a / 2) });

/** Static city collisions and one box for the car. The ground itself comes from the height grid. */
export class Physics {
  private world!: RAPIER.World;
  private mover!: RAPIER.KinematicCharacterController;
  private box!: RAPIER.Collider;
  private half = new THREE.Vector3();

  /** `half` is half the width, height and length of the car. */
  static async create(buildings: Float32Array, obstacles: Obstacle[], half: THREE.Vector3) {
    await RAPIER.init();
    const p = new Physics();
    p.world = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
    p.half.copy(half);
    p.world.createCollider(RAPIER.ColliderDesc.trimesh(buildings, Uint32Array.from({ length: buildings.length / 3 }, (_, i) => i)));
    for (const o of obstacles) {
      if (o.floor) continue;
      const d = o.r ? RAPIER.ColliderDesc.cylinder(o.h / 2, o.r) : RAPIER.ColliderDesc.cuboid(o.hx!, o.h / 2, o.hz!);
      d.setTranslation(o.x, o.y, o.z);
      if (o.yaw) d.setRotation(turn(o.yaw));
      p.world.createCollider(d);
    }
    p.mover = p.world.createCharacterController(.04);
    p.mover.setSlideEnabled(true);
    p.box = p.world.createCollider(RAPIER.ColliderDesc.cuboid(half.x, half.y, half.z));
    p.world.step();
    return p;
  }

  /** Moves the car from `p` by (dx, dz) and turns it from `yaw` to `next`. Returns the new heading: against a wall it slides off a little, or the turn is refused. */
  drive(p: THREE.Vector3, yaw: number, next: number, dx: number, dz: number) {
    const y = p.y + .35 + this.half.y, other = (c: RAPIER.Collider) => c !== this.box;
    const shape = new RAPIER.Cuboid(this.half.x, this.half.y, this.half.z);
    const hits = (x: number, z: number, a: number) => !!this.world.intersectionWithShape({ x, y, z }, turn(a), shape, undefined, undefined, undefined, undefined, other);
    if (next !== yaw && hits(p.x, p.z, next)) {
      let found = false;
      for (const r of [.05, .12]) for (let i = 0; i < 8 && !found; i++) {
        const a = yaw + i * Math.PI / 4, x = p.x + Math.sin(a) * r, z = p.z + Math.cos(a) * r;
        if (!hits(x, z, next)) { p.x = x; p.z = z; found = true; }
      }
      if (!found) next = yaw;
    }
    this.box.setTranslation({ x: p.x, y, z: p.z });
    this.box.setRotation(turn(next));
    this.mover.computeColliderMovement(this.box, { x: dx, y: 0, z: dz }, undefined, undefined, other);
    const m = this.mover.computedMovement();
    p.x = THREE.MathUtils.clamp(p.x + m.x, -EDGE, EDGE);
    p.z = THREE.MathUtils.clamp(p.z + m.z, -EDGE, EDGE);
    p.y = surfaceAt(p.x, p.z, p.y);
    return next;
  }

  /** Free distance from a point in a direction, used to keep the outside camera out of walls. */
  clear(from: THREE.Vector3, dir: THREE.Vector3, max: number) {
    const h = this.world.castRay(new RAPIER.Ray(from, dir), max, true, undefined, undefined, undefined, undefined, (c) => c !== this.box);
    return h ? h.timeOfImpact : max;
  }
}
