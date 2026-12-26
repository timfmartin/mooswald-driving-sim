import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { createView, type View } from './world/render';

/** Picture size and focal lengths in pixels of the comma 3X cameras (openpilot: common/transformations/camera.py). */
export const WIDTH = 1928, HEIGHT = 1208;
export const FOCAL = { road: 2648, wide: 567 };
export type Lens = keyof typeof FOCAL;
/** Where the device hangs: metres above the road and in front of the middle of the car. */
export const MOUNT = { up: 1.22, ahead: .45 };

/**
 * Turns the finished picture into NV12, the format openpilot's cameras deliver: first the brightness of every pixel, then one pair of
 * colour values for every 2 x 2 pixels. Four bytes go into one pixel of the target. Whole-number BT.601 as in openpilot's
 * tools/sim/lib/camerad.py, but with the colours at full strength: the factors there (56, 37, 19) are half of the standard ones.
 */
const NV12 = /* glsl */`
  precision highp float; precision highp int; precision highp sampler2D;
  uniform sampler2D picture; uniform ivec2 size; out vec4 bytes;
  ivec3 at(int x, int y) { return ivec3(clamp(texelFetch(picture, ivec2(x, size.y - 1 - y), 0).rgb, 0., 1.) * 255. + .5); }
  int luma(ivec3 c) { return clamp(((c.b * 13 + c.g * 65 + c.r * 33 + 64) >> 7) + 16, 0, 255); }
  ivec2 chroma(int x, int y) {
    ivec3 c = (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1) + 2) >> 2;
    return clamp(ivec2(c.b * 112 - c.g * 74 - c.r * 38 + 0x8080, c.r * 112 - c.g * 94 - c.b * 18 + 0x8080) >> 8, 0, 255);
  }
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy); int x = p.x * 4;
    ivec4 v = p.y < size.y ? ivec4(luma(at(x, p.y)), luma(at(x + 1, p.y)), luma(at(x + 2, p.y)), luma(at(x + 3, p.y)))
      : ivec4(chroma(x, (p.y - size.y) * 2), chroma(x + 2, (p.y - size.y) * 2));
    bytes = vec4(v) / 255.;
  }`;

/** One camera of the device, drawn off screen at the size openpilot expects. */
export class Dashcam {
  readonly camera: THREE.PerspectiveCamera;
  readonly bytes: Uint8Array<ArrayBuffer>;
  private view: View;
  private target: THREE.WebGLRenderTarget;
  private quad: FullScreenQuad;

  /** `scale` makes a smaller picture with the same view. */
  constructor(private renderer: THREE.WebGLRenderer, scene: THREE.Scene, readonly lens: Lens, scale = 1) {
    const w = Math.round(WIDTH * scale / 4) * 4, h = Math.round(HEIGHT * scale / 2) * 2; // NV12 needs whole blocks
    this.camera = new THREE.PerspectiveCamera(2 * Math.atan(HEIGHT / 2 / FOCAL[lens]) * 180 / Math.PI, w / h, .12, 6000);
    this.camera.position.set(0, MOUNT.up, MOUNT.ahead);
    this.camera.rotation.y = Math.PI; // cameras look along -z, the car drives along +z
    this.view = createView(renderer, scene, this.camera, w, h, 1, false);
    this.target = new THREE.WebGLRenderTarget(w / 4, h * 1.5, { depthBuffer: false, magFilter: THREE.NearestFilter, minFilter: THREE.NearestFilter });
    this.bytes = new Uint8Array(w * h * 1.5);
    this.quad = new FullScreenQuad(new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, blending: THREE.NoBlending,
      uniforms: { picture: { value: null }, size: { value: new THREE.Vector2(w, h) } },
      vertexShader: 'in vec3 position; void main() { gl_Position = vec4(position.xy, 0., 1.); }', fragmentShader: NV12,
    }));
  }

  /** The finished picture, for showing it on the screen. */
  get picture() { return this.view.picture; }

  render() { this.view.draw(); }

  /** Converts the picture and fetches it from the graphics card. The bytes stay valid until the next call. */
  async read() {
    const m = this.quad.material as THREE.RawShaderMaterial, before = this.renderer.getRenderTarget();
    m.uniforms.picture.value = this.view.picture;
    this.renderer.setRenderTarget(this.target); this.quad.render(this.renderer); this.renderer.setRenderTarget(before);
    await this.renderer.readRenderTargetPixelsAsync(this.target, 0, 0, this.target.width, this.target.height, this.bytes);
    return this.bytes;
  }
}
