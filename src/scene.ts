import * as THREE from 'three';
import { SunLight } from 'three/addons/lights/SunLight.js';
import { Situations } from './situations';
import { Traffic, type Amount, type Ego } from './traffic';
import { CAR } from './vehicle';
import { buildBuildings } from './world/buildings';
import { deckAt, heightAt, loadWorld, rng } from './world/data';
import { Physics } from './world/physics';
import { Q } from './world/quality';
import { hookShadows } from './world/render';
import { buildRoads } from './world/roads';
import { buildSky, HAZE, SUN } from './world/sky';
import { buildStadium } from './world/stadium';
import { buildStreet, streetLookup } from './world/street';
import { buildTerrain } from './world/terrain';
import { buildBeds, buildFences, buildGrass, buildShrubs, buildTrees, tickPlants } from './world/vegetation';

/** Puts the whole district together. `say` reports the progress from 0 to 1. */
export async function buildScene(renderer: THREE.WebGLRenderer, say: (part: number) => void) {
  const breath = (part: number) => { say(part); return new Promise((r) => setTimeout(r, 20)); };
  const scene = new THREE.Scene(); scene.fog = new THREE.FogExp2(HAZE, .00085);
  const data = await loadWorld((f) => say(f * .7));
  await Promise.all([600, 700].map((w) => document.fonts.load(`${w} 40px "Barlow Semi Condensed"`))).catch(() => 0); // street signs and number plates are drawn with it
  await breath(.72);

  const sky = buildSky(renderer); scene.add(sky.dome); scene.environment = sky.environment; scene.environmentIntensity = .95;
  const sun = new SunLight(0xffe3bd, 4.3); sun.position.copy(SUN); sun.castShadow = true; sun.shadow.mapSize.set(Q.shadow, Q.shadow); sun.shadow.camera.far = Q.reach; sun.shadow.bias = -.0003; sun.shadow.normalBias = .035; scene.add(sun);
  const terrain = buildTerrain(data); scene.add(terrain.group);
  const city = await buildBuildings(data); scene.add(city.group); await breath(.86);

  const look = streetLookup(data), anywhere = () => true;
  const roads = buildRoads(data, look.edge), street = await buildStreet(data, anywhere, look.edge), beds = buildBeds(data), shrubs = buildShrubs(data);
  const trees = buildTrees(data, renderer, anywhere), fences = buildFences(data), grass = buildGrass(data), stadium = buildStadium();
  scene.add(roads.group, street.group, beds.group, shrubs.group, trees.group, fences.group, grass.mesh, stadium.group); await breath(.95);
  const { width, height, length } = CAR.size;
  const physics = await Physics.create(city.collide, [roads, street, trees, fences, beds, stadium].flatMap((p) => p.obstacles), new THREE.Vector3(width / 2, (height - .35) / 2, length / 2));

  const traffic = new Traffic({ net: data.lanes, models: street.models, height: (x, z, bridge) => (bridge ? deckAt(x, z) : undefined) ?? heightAt(x, z), light: roads.light, random: rng }), situations = new Situations(traffic);

  let clock = 0;
  return {
    scene, data, physics, traffic, situations, street: look.name, edge: look.edge,
    /** Call after everything that is visible has been added to the scene. */
    finish: () => hookShadows(scene, sun),
    /** The same beginning every time: the traffic lights and the other cars start again, with room around the car under test. */
    restart(ego: Ego, amount: Amount) { situations.clear(); clock = traffic.reset(ego, amount); },
    /** Lets the other cars drive. */
    drive(dt: number, ego: Ego) { situations.step(dt, ego); traffic.step(dt, clock, ego); },
    /** Lets time pass for traffic lights, clouds and leaves, and brings in the detail around a point. */
    update(dt: number, at: THREE.Vector3, yaw: number) {
      clock += dt; tickPlants(clock); roads.update(clock); sky.update(dt, at);
      terrain.update(at); street.update(at, traffic.cars); trees.update(at, yaw); shrubs.update(at); fences.update(at); city.update(at); grass.update(at);
    },
  };
}
export type District = Awaited<ReturnType<typeof buildScene>>;
