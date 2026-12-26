import * as THREE from 'three';
import type { Vehicle } from './vehicle';
import { carKit } from './world/carkit';
import { painted } from './world/shapes';
import { wheelGeometry } from './world/wheels';

/** The car that drives, as seen from outside. The dashcams never see it. */
export async function buildEgo() {
  const kit = await carKit(0, true), { wheel, front, rear, track, rim } = kit.type, root = new THREE.Group(), group = new THREE.Group();
  root.add(group);
  const paint = new THREE.InstancedBufferAttribute(new Float32Array(new THREE.Color(0x2c5f8a).toArray()), 3), live = new THREE.InstancedBufferAttribute(new Float32Array([0, 0, 0, 5]), 4);
  for (const [g, m] of [[kit.near, kit.solid], [kit.pane, kit.glass]] as const) {
    g.setAttribute('paint', paint); g.setAttribute('live', live);
    const o = new THREE.InstancedMesh(g, m, 1);
    o.setMatrixAt(0, new THREE.Matrix4()); o.frustumCulled = false; o.castShadow = m === kit.solid; o.receiveShadow = m === kit.solid; o.renderOrder = m === kit.glass ? 2 : 0;
    group.add(o);
  }
  const [tyre, metal] = wheelGeometry(wheel, .21, 1, rim), alloy = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .36, metalness: .85 });
  const wheels = [[track, front], [-track, front], [track, rear], [-track, rear]].map(([x, z]) => {
    const steer = new THREE.Group(), spin = new THREE.Group(), side = new THREE.Group();
    steer.position.set(x, wheel, z); side.rotation.y = x > 0 ? 0 : Math.PI;
    for (const o of [new THREE.Mesh(tyre, painted), new THREE.Mesh(metal, alloy)]) { o.castShadow = o.receiveShadow = true; side.add(o); }
    spin.add(side); steer.add(spin); root.add(steer);
    return { steer, spin, front: z === front };
  });
  return {
    root, update(car: Vehicle) {
      for (const w of wheels) { w.spin.rotation.x = car.way / wheel * Math.sign(car.speed || 1) % (Math.PI * 2); if (w.front) w.steer.rotation.y = car.steer / 15.38 * Math.PI / 180; }
      group.rotation.set(-car.accel * -.004, 0, car.speed * car.yawRate * -.005); // the body leans a little; negative x is nose up
    },
  };
}
