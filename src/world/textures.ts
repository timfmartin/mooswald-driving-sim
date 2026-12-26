import * as THREE from 'three';
import { Q } from './quality';

export interface Surfaces { asphalt: THREE.Texture; slabs: THREE.Texture; pavers: THREE.Texture; plaster: THREE.Texture; tiles: THREE.Texture; grass: THREE.Texture }

/** Loads an image as a texture. Large maps are shrunk for the smaller presets to save memory. */
export async function loadTexture(url: string, o: { srgb?: boolean; repeat?: boolean; nearest?: boolean; mips?: boolean; flip?: boolean } = {}) {
  const img = await new Promise<HTMLImageElement>((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error(`Could not load ${url}`)); i.src = url; });
  let src: HTMLImageElement | HTMLCanvasElement = img;
  if (img.width > Q.tex) { const c = document.createElement('canvas'); c.width = c.height = Q.tex; c.getContext('2d')!.drawImage(img, 0, 0, Q.tex, Q.tex); src = c; }
  const t = new THREE.Texture(src); t.colorSpace = o.srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.flipY = !!o.flip; t.needsUpdate = true;
  if (o.repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  if (o.nearest) { t.minFilter = t.magFilter = THREE.NearestFilter; t.generateMipmaps = false; } else { t.anisotropy = 8; if (o.mips === false) { t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; } }
  return t;
}
export async function loadSurfaces(): Promise<Surfaces> {
  const n = ['asphalt', 'slabs', 'pavers', 'plaster', 'tiles', 'grass'] as const, t = await Promise.all(n.map((k) => loadTexture(`tex/${k}.jpg`, { repeat: true, srgb: k === 'grass' })));
  return Object.fromEntries(n.map((k, i) => [k, t[i]])) as unknown as Surfaces;
}
/** Unpacks a surface texture: xy is the normal, z the brightness. */
export const UNPACK = 'vec3 pk(sampler2D t, vec2 u) { vec3 c = texture2D(t, u).rgb; return vec3(c.rg * 2. - 1., c.b); }';

/** Vertex-coloured material with fine plaster grain projected from three sides, for hand-built objects. */
export function grainMaterial(s: Surfaces, o: THREE.MeshStandardMaterialParameters = {}, strength = .35) {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .82, ...o });
  m.onBeforeCompile = (k) => {
    k.uniforms.uPlaster = { value: s.plaster };
    k.vertexShader = k.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vGp, vGn;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvGp = position; vGn = normal;');
    k.fragmentShader = k.fragmentShader.replace('#include <common>', `#include <common>\nuniform sampler2D uPlaster; varying vec3 vGp, vGn; ${UNPACK}`)
      .replace('#include <normal_fragment_maps>', `vec3 aN = abs(vGn); vec2 gu = aN.y > aN.x && aN.y > aN.z ? vGp.xz : aN.x > aN.z ? vGp.zy : vGp.xy; vec3 gt = pk(uPlaster, gu / 1.3);
        normal = normalize(normal + (viewMatrix * vec4(gt.x, gt.y * .6, gt.y, 0.)).xyz * ${strength.toFixed(2)}); diffuseColor.rgb *= .82 + .35 * gt.z;`);
  };
  return m;
}
