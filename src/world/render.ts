import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { SMAAPass } from 'three/addons/postprocessing/SMAAPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { N8AOPass } from 'n8ao';
import { Q } from './quality';

/** Camera-like tone curve: true to the measured paint colours in the lower range, soft in the highlights. The stock film curves make strong colours glow. */
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace('vec3 CustomToneMapping( vec3 color ) { return color; }', `vec3 CustomToneMapping( vec3 color ) {
  const vec3 Y = vec3(.2126, .7152, .0722); vec3 c = max(vec3(0.), color * toneMappingExposure * vec3(.97, 1., 1.06)); float L = dot(c, Y); c = max(vec3(0.), mix(vec3(L), c, .88)); c *= pow(max(L, 1e-5) / .18, .1);
  return mix(c, .42 + .58 * (1. - exp(-(c - .42) / .58)), step(.42, c)); }`);

/** Simple stand-ins that only throw shadows. three.js collects what is seen first and draws the shadows after that, so they are switched on in between. */
export const shadowOnly: THREE.Object3D[] = [];
export function hookShadows(scene: THREE.Scene, light: { shadow: unknown }) {
  const shadow = light.shadow as { updateMatrices: (...a: unknown[]) => void }, old = shadow.updateMatrices;
  shadow.updateMatrices = function (...a) { for (const o of shadowOnly) o.visible = o.userData.on !== false; old.apply(this, a); };
  for (const o of shadowOnly) o.visible = false;
  scene.onAfterRender = () => { for (const o of shadowOnly) o.visible = false; };
}

export function createRenderer(canvas: HTMLCanvasElement) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.CustomToneMapping; renderer.toneMappingExposure = .8; renderer.info.autoReset = false;
  return renderer;
}

/** One way of looking at the scene, on the screen or into a texture: on High with soft contact shadows, glow and edge smoothing. */
export interface View { draw(): void; resize(w: number, h: number, ratio: number): void; readonly picture: THREE.Texture }
export function createView(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera, w: number, h: number, ratio: number, screen: boolean): View {
  const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(w * ratio, h * ratio, { type: THREE.HalfFloatType, samples: Q.post ? 0 : 4 }));
  composer.renderToScreen = screen;
  if (Q.post) {
    const ao = new N8AOPass(scene, camera, w * ratio, h * ratio); ao.setQualityMode('Medium');
    Object.assign(ao.configuration, { aoRadius: 1.6, distanceFalloff: 1, intensity: 2.6, halfRes: true, gammaCorrection: false }); ao.configuration.color.set(0x0a0d14);
    ao.beautyRenderTarget.samples = ratio > 1.3 ? 2 : 4; composer.addPass(ao); composer.addPass(new UnrealBloomPass(new THREE.Vector2(w / 2, h / 2), .12, .5, 3.2));
  } else composer.addPass(new RenderPass(scene, camera));
  composer.addPass(new OutputPass());
  if (Q.post) composer.addPass(new SMAAPass());
  const view: View = {
    draw() { composer.render(); },
    resize(w, h, ratio) { composer.setPixelRatio(ratio); composer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); },
    get picture() { return composer.readBuffer.texture; },
  };
  view.resize(w, h, ratio); return view;
}
