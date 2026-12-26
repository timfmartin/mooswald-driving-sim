declare module 'n8ao' {
  import type { Camera, Color, Scene, WebGLRenderTarget } from 'three';
  import { Pass } from 'three/addons/postprocessing/Pass.js';
  export class N8AOPass extends Pass { constructor(scene: Scene, camera: Camera, width?: number, height?: number); beautyRenderTarget: WebGLRenderTarget; configuration: { aoRadius: number; distanceFalloff: number; intensity: number; color: Color; halfRes: boolean; gammaCorrection: boolean; transparencyAware: boolean; screenSpaceRadius: boolean }; setQualityMode(m: 'Performance' | 'Low' | 'Medium' | 'High' | 'Ultra'): void; }
}
