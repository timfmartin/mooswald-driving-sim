import * as THREE from 'three';

export const SUN = new THREE.Vector3(.60, .56, .57).normalize(), HAZE = 0xd9e5eb;
const GLSL = `
  float h(vec2 p) { p = fract(p * vec2(123.34, 345.45)); p += dot(p, p + 34.345); return fract(p.x * p.y); }
  float ns(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
  float fbm(vec2 p) { float s = 0., a = .5; for (int i = 0; i < 6; i++) { s += a * ns(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p; a *= .5; } return s; }
  vec3 sky(vec3 d, vec3 sun, float t, bool disc) {
    float y = max(d.y, 0.), s = max(dot(d, sun), 0.); vec3 c = mix(vec3(.50, .63, .74), vec3(.075, .215, .50), 1. - exp(-y * 3.4)); c = mix(c, vec3(.74, .80, .83), exp(-y * 9.) * .75); c += vec3(1., .72, .42) * (pow(s, 5.) * .10 + pow(s, 40.) * .20);
    if (d.y > .015) { vec2 p = d.xz / (d.y + .09) * .85 + vec2(t * .0035, t * .0012); float n = fbm(p * 1.1), n2 = fbm(p * 1.1 + sun.xz * .16), cov = smoothstep(.50, .74, n), lit = clamp(.62 + (n - n2) * 3.4, 0., 1.); float wisp = smoothstep(.45, .95, fbm(p * vec2(.7, 2.6) + 9.)) * .28; vec3 cc = mix(vec3(.50, .56, .64), vec3(1.30, 1.24, 1.16), lit) + vec3(1., .8, .55) * pow(s, 7.) * .5; float f = smoothstep(.015, .16, d.y); c = mix(c, vec3(1.02, 1.04, 1.06), wisp * f); c = mix(c, cc, cov * .92 * f); }
    if (disc) c += vec3(1., .93, .8) * smoothstep(.99955, .99985, dot(d, sun)) * 26.; return c; }`;

/** Sky dome with moving clouds; the same sky also lights the scene through reflections. */
export function buildSky(renderer: THREE.WebGLRenderer) {
  const time = { value: 0 }, make = (disc: boolean, gain: number) => new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, uniforms: { sun: { value: SUN }, uT: time }, vertexShader: 'varying vec3 d; void main() { d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
    fragmentShader: `varying vec3 d; uniform vec3 sun; uniform float uT; ${GLSL}\nvoid main() { vec3 n = normalize(d); vec3 c = sky(n, sun, uT, ${disc}); ${disc ? '' : 'c = mix(vec3(dot(c, vec3(.2126, .7152, .0722))), c, .6); c = mix(c, vec3(.17, .185, .12), smoothstep(.0, -.06, n.y));'} gl_FragColor = vec4(c * ${gain.toFixed(2)}, 1.);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}` });
  const dome = new THREE.Mesh(new THREE.SphereGeometry(5600, 48, 24), make(true, 1.05)); dome.frustumCulled = false; dome.renderOrder = -1;
  const stage = new THREE.Scene(); stage.add(new THREE.Mesh(new THREE.SphereGeometry(50, 48, 24), make(false, 1.15))); const pm = new THREE.PMREMGenerator(renderer), environment = pm.fromScene(stage, .0).texture; pm.dispose();
  return { dome, environment, update: (dt: number, p: THREE.Vector3) => { time.value += dt; dome.position.set(p.x, 0, p.z); } };
}
