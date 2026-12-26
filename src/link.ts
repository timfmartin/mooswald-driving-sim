import type { Controls } from './vehicle';

/** What the bridge sends back for every frame. */
export interface Order extends Controls {
  /** Seconds to simulate before the next picture. */
  dt: number;
  engaged: boolean;
  reset: boolean;
}
export interface Config { wide: boolean; start: string; traffic: string }

/** The answer from the bridge, or undefined while it cannot be reached. */
async function ask<T>(url: string, body?: Uint8Array<ArrayBuffer>): Promise<T | undefined> {
  try { const r = await fetch(url, body ? { method: 'POST', body, headers: { 'Content-Type': 'application/octet-stream' } } : undefined); return r.ok ? await r.json() as T : undefined; } catch { return undefined; }
}
export const askConfig = () => ask<Config>('link/config');

/** Bytes set aside for the state of the car in front of the pictures. */
export const HEAD = 1024;

/**
 * Runs in step with the bridge: send the state and the pictures, wait for its answer, simulate that much time, draw. The bridge holds
 * its answer back until the next picture is due, so it sets the pace and the browser's own frame rate does not matter.
 */
export async function follow(first: Order, frame: (o: Order) => Promise<{ state: object; pictures: Uint8Array[] }>, lost: (gone: boolean) => void) {
  let order = first, body = new Uint8Array(0), gone = false; const text = new TextEncoder();
  for (;;) {
    const { state, pictures } = await frame(order), size = HEAD + pictures.reduce((n, p) => n + p.length, 0);
    if (body.length !== size) body = new Uint8Array(size);
    body.fill(32, 0, HEAD); text.encodeInto(JSON.stringify(state), body.subarray(0, HEAD));
    let at = HEAD; for (const p of pictures) { body.set(p, at); at += p.length; }
    let next = await ask<Order>('link/frame', body);
    while (!next) { if (!gone) lost(gone = true); await new Promise((r) => setTimeout(r, 1000)); next = await ask<Order>('link/frame', body); }
    if (gone) lost(gone = false);
    order = next;
  }
}
