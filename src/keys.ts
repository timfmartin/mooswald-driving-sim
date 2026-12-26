import type { Controls, Vehicle } from './vehicle';

/** Single key presses and the commands they stand for in openpilot's simulator bridge (tools/sim/lib/keyboard_ctrl.py). */
const PRESS: Record<string, string> = { Digit1: 'cruise_up', Digit2: 'cruise_down', Digit3: 'cruise_cancel', KeyZ: 'blinker_left', KeyX: 'blinker_right', KeyI: 'ignition', KeyR: 'reset' };

export class Keys {
  private held = new Set<string>();
  private pressed = new Set<string>();
  private wheel = 0;

  constructor() {
    addEventListener('keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.target instanceof HTMLSelectElement) return;
      if (!e.repeat) this.pressed.add(e.code);
      this.held.add(e.code);
      if (/^(Arrow|Space)/.test(e.code) && !(e.target instanceof HTMLButtonElement)) e.preventDefault();
    });
    addEventListener('keyup', (e) => this.held.delete(e.code));
    addEventListener('blur', () => this.held.clear());
  }
  hit(code: string) { return this.pressed.delete(code); }
  private on(...codes: string[]) { return codes.some((c) => this.held.has(c)) ? 1 : 0; }

  /** Keyboard to pedals and steering wheel, gentler at speed: full lock asks for 4 m/s^2 sideways at most. */
  drive(car: Vehicle, dt: number): Controls {
    const side = this.on('KeyA', 'ArrowLeft') - this.on('KeyD', 'ArrowRight'), limit = Math.min(470, car.angleFor(4 / Math.max(4, car.speed ** 2)));
    this.wheel += (side * limit - this.wheel) * (1 - Math.exp(-dt / (side ? .25 : .12)));
    return { steer: this.wheel, throttle: this.on('KeyW', 'ArrowUp'), brake: this.on('Space') || this.on('KeyS', 'ArrowDown') * .6, coast: true, reverse: !this.on('Space') };
  }

  /** The same keys as commands for the bridge. */
  commands() {
    const out = Object.entries(PRESS).filter(([k]) => this.hit(k)).map(([, c]) => c);
    if (this.on('KeyW', 'ArrowUp')) out.push('throttle_1.0');
    if (this.on('KeyS', 'ArrowDown', 'Space')) out.push('brake_1.0');
    const side = this.on('KeyD', 'ArrowRight') - this.on('KeyA', 'ArrowLeft'); if (side) out.push(`steer_${side * .15}`);
    return out;
  }
}
