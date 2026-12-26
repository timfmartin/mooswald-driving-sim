/** Graphics presets. `?graphics=High|Medium|Low` in the address wins over the choice remembered on this computer. */
export type Level = 'High' | 'Medium' | 'Low';
const LEVELS: Level[] = ['High', 'Medium', 'Low'], KEY = 'driving-sim-graphics';
const read = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
const wanted = new URLSearchParams(location.search).get('graphics') ?? read();
export const level: Level = LEVELS.find((l) => l === wanted) ?? 'High';
export function setLevel(l: Level) { try { localStorage.setItem(KEY, l); } catch { /* private mode: applies to this visit only */ } location.reload(); }
export const Q = {
  High: { tex: 4096, ratio: 2, shadow: 4096, reach: 200, grass: 30000, grassR: 30, full: 22, mid: 220, near: 100, post: true, photo: true, cars: 80, far: 1.1 },
  Medium: { tex: 2048, ratio: 1.5, shadow: 1536, reach: 95, grass: 8000, grassR: 20, full: 6, mid: 80, near: 60, post: false, photo: true, cars: 45, far: .8 },
  Low: { tex: 2048, ratio: 1, shadow: 1024, reach: 60, grass: 0, grassR: 12, full: 0, mid: 40, near: 40, post: false, photo: false, cars: 25, far: .6 },
}[level];
