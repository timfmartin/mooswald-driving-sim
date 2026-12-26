import '@fontsource/barlow-semi-condensed/latin-600.css';
import '@fontsource/barlow-semi-condensed/latin-700.css';
import './style.css';
import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { Dashcam, HEIGHT, MOUNT, FOCAL, WIDTH, type Lens } from './cameras';
import { buildEgo } from './ego';
import { Keys } from './keys';
import { askConfig, follow, type Order } from './link';
import { buildScene } from './scene';
import type { Kind } from './situations';
import { STARTS } from './starts';
import { TRAFFIC, type Amount } from './traffic';
import { CAR, Vehicle, type Controls } from './vehicle';
import { surfaceAt } from './world/data';
import { EDGE } from './world/physics';
import { level, Q, setLevel, type Level } from './world/quality';
import { createRenderer, createView } from './world/render';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('view'), title = $('title'), go = $<HTMLButtonElement>('go'), hud = $('hud'), note = $('note');
const query = new URLSearchParams(location.search), linked = query.has('bridge');
const IDLE: Controls = { steer: 0, throttle: 0, brake: 0, coast: true };

async function start() {
  const renderer = createRenderer(canvas), config = linked ? await askConfig() : undefined;
  if (linked && !config) throw new Error('The bridge does not answer. Start bridge/run_bridge.py first.');
  const loading = (p: number) => { const t = `Loading ${Math.round(p * 100)}%`; go.textContent = t; if (linked) note.textContent = t; };
  hud.hidden = !linked; title.hidden = linked;

  const place = $<HTMLSelectElement>('start'), graphics = $<HTMLSelectElement>('graphics'), traffic = $<HTMLSelectElement>('traffic');
  place.replaceChildren(...STARTS.map((s) => new Option(s.name, s.id)));
  place.value = STARTS.find((s) => s.id === (config?.start ?? query.get('start')))?.id ?? STARTS[0].id;
  const wanted = config?.traffic ?? query.get('traffic') ?? ''; traffic.value = wanted in TRAFFIC ? wanted : 'normal';
  graphics.value = level; graphics.onchange = () => setLevel(graphics.value as Level);

  const world = await buildScene(renderer, loading), { scene } = world, ego = await buildEgo(), car = new Vehicle(world.physics, () => world.traffic.cars);
  ego.root.rotation.order = 'YXZ'; scene.add(ego.root); world.finish();
  const rig = new THREE.Object3D(); rig.rotation.order = 'YXZ'; scene.add(rig); // follows the car, but is not hidden with it: the dashcams hang here
  const me = () => ({ x: car.pos.x, y: car.pos.y, z: car.pos.z, yaw: car.yaw, speed: car.speed, width: CAR.size.width, length: CAR.size.length, hit: car.hit, accel: car.accel });
  const reset = () => { const s = STARTS.find((q) => q.id === place.value)!; car.place(s.x, s.z, s.yaw); world.restart(me(), traffic.value as Amount); }; reset(); place.onchange = traffic.onchange = reset;

  /** Lets the car drive for `dt` seconds and brings the scene up to date. True when it reached the edge of the district and is back at the start. */
  function step(dt: number, c: Controls) {
    world.drive(dt, me()); car.step(dt, c); const edge = Math.max(Math.abs(car.pos.x), Math.abs(car.pos.z)) > EDGE - .5; if (edge) reset();
    settle(dt); return edge;
  }
  function settle(dt: number) {
    for (const o of [rig, ego.root]) { o.position.copy(car.pos); o.rotation.set(-car.pitch, car.yaw, car.roll); }
    ego.update(car); world.update(dt, car.pos, car.yaw); rig.updateMatrixWorld(true);
  }

  const keys = new Keys(), speed = $('speed'), street = $('street'), test = $('test'); let since = 1;
  function show(dt: number) {
    for (const [k, kind] of Object.entries(TESTS)) if (keys.hit(k)) world.situations.ask(kind); if (test.textContent !== world.situations.text) test.textContent = world.situations.text;
    speed.textContent = String(Math.round(Math.abs(car.speed) * 3.6));
    if ((since += dt) > .4) { since = 0; street.textContent = world.street(car.pos.x, car.pos.z); }
  }

  const cams: Partial<Record<Lens, Dashcam>> = {};
  const cam = (lens: Lens, scale = 1) => { const c = new Dashcam(renderer, scene, lens, scale); rig.add(c.camera); cams[lens] = c; return c; };
  /** Draws the dashcam pictures and fetches them as NV12, without the car itself in view. */
  async function shoot(...lenses: Lens[]) {
    ego.root.visible = false; for (const l of lenses) cams[l]!.render(); ego.root.visible = true;
    return Promise.all(lenses.map((l) => cams[l]!.read()));
  }
  Object.assign(window, { sim: { car, world, renderer, scene, rig, ego, cams, cam, step, settle, shoot, reset, STARTS, CAR, surfaceAt } });

  if (linked) await linkedLoop(config!.wide); else freeLoop();

  /** openpilot looks through the dashcams and drives. */
  async function linkedLoop(wide: boolean) {
    const lenses: Lens[] = wide ? ['road', 'wide'] : ['road']; lenses.forEach((l) => cam(l));
    const info = renderer.getContext().getExtension('WEBGL_debug_renderer_info'), gpu = String(renderer.getContext().getParameter(info ? info.UNMASKED_RENDERER_WEBGL : renderer.getContext().RENDERER));
    const screen = new FullScreenQuad(new THREE.ShaderMaterial({
      depthTest: false, uniforms: { picture: { value: null }, fit: { value: new THREE.Vector2(1, 1) } }, vertexShader: 'varying vec2 at; uniform vec2 fit; void main() { at = (position.xy * fit + 1.) / 2.; gl_Position = vec4(position.xy, 0., 1.); }',
      fragmentShader: 'varying vec2 at; uniform sampler2D picture; void main() { vec2 e = abs(at - .5); gl_FragColor = max(e.x, e.y) > .5 ? vec4(.03, .04, .05, 1.) : vec4(texture2D(picture, at).rgb, 1.); }' }));
    const size = () => renderer.setSize(innerWidth, innerHeight, false); addEventListener('resize', size); renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); size();
    let seen: Lens = 'road', frame = 0, ms = 0, last = performance.now(), rate = 0; const pace = $('pace');
    await follow({ ...IDLE, dt: .05, engaged: false, reset: false }, async (o: Order) => {
      const begun = performance.now(); if (o.reset) reset();
      const edge = step(o.dt, o), pictures = await shoot(...lenses);
      const u = (screen.material as THREE.ShaderMaterial).uniforms, k = innerWidth / innerHeight / (WIDTH / HEIGHT); u.picture.value = cams[seen]!.picture; u.fit.value.set(Math.max(1, k), Math.max(1, 1 / k)); renderer.setRenderTarget(null); screen.render(renderer);
      if (keys.hit('KeyC') && wide) seen = seen === 'road' ? 'wide' : 'road';
      const now = performance.now(); rate += (1000 / (now - last) - rate) * .1; last = now; ms = now - begun; show(o.dt);
      if (frame++ % 10 === 0) { note.textContent = o.engaged ? 'openpilot drives' : 'You drive'; pace.textContent = `${rate.toFixed(0)} pictures/s, ${ms.toFixed(0)} ms each`; hud.classList.toggle('slow', frame > 60 && rate < 18.5); }
      const { pos, yaw, pitch, roll, accel, climb, yawRate, pitchRate, rollRate, steer, hit } = car;
      return { pictures, state: { frame, x: pos.x, y: pos.y + MOUNT.up, z: pos.z, yaw, pitch, roll, speed: car.speed, accel, climb, yawRate, pitchRate, rollRate, steer, edge, hit: +hit.toFixed(2), ms: Math.round(ms), commands: keys.commands(), news: world.situations.news(), ...(frame === 1 ? { gpu } : {}) } };
    }, (gone) => { note.textContent = gone ? 'Bridge lost, waiting for it to come back' : ''; });
  }

  /** Without openpilot: drive with the keyboard. */
  function freeLoop() {
    const camera = new THREE.PerspectiveCamera(55, 1, .12, 6000), ratio = Math.min(devicePixelRatio, Q.ratio), view = createView(renderer, scene, camera, innerWidth, innerHeight, 1, true);
    const fit = () => { renderer.setPixelRatio(ratio); renderer.setSize(innerWidth, innerHeight, false); view.resize(innerWidth, innerHeight, ratio); }; fit(); addEventListener('resize', fit);
    const views = ['Chase', 'Dashcam', 'Wide dashcam'], from = new THREE.Vector3(), to = new THREE.Vector3(), dir = new THREE.Vector3(); let mode = 0, playing = false, angle = car.yaw, last = performance.now();
    function look(dt: number) {
      if (mode) { // the same place and height as the device; the window decides how much is seen to the sides
        const c = 2 * Math.atan(HEIGHT / 2 / FOCAL[mode === 1 ? 'road' : 'wide']) * 180 / Math.PI; if (camera.fov !== c) { camera.fov = c; camera.updateProjectionMatrix(); }
        to.set(0, MOUNT.up, MOUNT.ahead).applyMatrix4(rig.matrixWorld); camera.position.copy(to); rig.getWorldQuaternion(camera.quaternion).multiply(HALF_TURN); return;
      }
      if (camera.fov !== 55) { camera.fov = 55; camera.updateProjectionMatrix(); }
      angle += Math.atan2(Math.sin(car.yaw - angle), Math.cos(car.yaw - angle)) * (1 - Math.exp(-dt * 4)); to.copy(car.pos); to.y += 1.35;
      dir.set(-Math.sin(angle), .3, -Math.cos(angle)).normalize(); camera.position.copy(to).addScaledVector(dir, Math.max(1.5, world.physics.clear(from.copy(to), dir, 7.2) - .3)); camera.position.y = Math.max(camera.position.y, surfaceAt(camera.position.x, camera.position.z, car.pos.y) + .4); camera.lookAt(to);
    }
    go.disabled = false; go.textContent = 'Drive'; go.onclick = () => { playing = true; title.hidden = true; hud.hidden = false; go.blur(); };
    requestAnimationFrame(function frame(now) {
      requestAnimationFrame(frame); const dt = Math.min(.05, Math.max(.001, (now - last) / 1000)); last = now;
      if (playing) { if (keys.hit('KeyC')) mode = (mode + 1) % 3; if (keys.hit('KeyR')) { reset(); angle = car.yaw; } if (step(dt, keys.drive(car, dt))) angle = car.yaw; show(dt); note.textContent = car.hit > .5 ? 'Collision' : views[mode]; } else { step(dt, IDLE); angle = car.yaw; }
      look(dt); ego.root.visible = mode === 0; view.draw();
    });
  }
}
/** Keys that start a test situation. */
const TESTS: Record<string, Kind> = { Digit4: 'brake', Digit5: 'cutin', Digit6: 'standing' };
const HALF_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI);

start().catch((e) => { console.error(e); hud.hidden = false; title.hidden = true; note.textContent = e instanceof Error ? e.message : 'Could not start'; });
