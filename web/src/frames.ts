/** Reads and smooths the live stream. The byte layout is defined in src/robotlab/view.py. */

export interface Frame {
  seq: number;
  version: number; // which scene these poses belong to
  time: number; // simulated seconds
  poses: Float32Array; // per body: x, y, z, then rotation w, x, y, z
}

const HEADER_BYTES = 16;
const POSE = 7;

export function parseFrame(data: ArrayBuffer): Frame {
  const view = new DataView(data);
  return {
    seq: view.getUint32(0, true),
    version: view.getUint32(4, true),
    time: view.getFloat64(8, true),
    poses: new Float32Array(data, HEADER_BYTES),
  };
}

/** Where each object of the world is among the bodies. The simulation puts the fixed ones first. */
export function objectPlaces(bodies: string[]): Map<number, number> {
  const places = new Map<number, number>();
  bodies.forEach((name, i) => {
    if (name.startsWith("object")) places.set(Number(name.slice(6)), i);
  });
  return places;
}

/**
 * The simulation sends 50 poses a second but screens draw 60 or more. Drawing slightly in the
 * past lets us blend between two known poses, so motion looks smooth without guessing.
 */
export class FrameBuffer {
  private frames: Frame[] = [];
  private offset: number | null = null; // screen clock minus simulated clock

  constructor(private readonly delay = 0.04) {}

  add(frame: Frame, now: number): void {
    const last = this.frames.at(-1);
    if (last && (frame.time < last.time || frame.version !== last.version)) {
      this.frames = []; // restarted
      this.offset = null;
    }
    const offset = now - frame.time;
    this.offset =
      this.offset === null || Math.abs(offset - this.offset) > 0.1
        ? offset // first frame, or just resumed after a pause
        : this.offset + 0.1 * (offset - this.offset);
    this.frames.push(frame);
    if (this.frames.length > 12) this.frames.shift();
  }

  get version() {
    return this.frames.at(-1)?.version ?? null;
  }

  /** The simulated time being drawn at this moment. */
  clock(now: number): number {
    const newest = this.frames.at(-1);
    return newest && this.offset !== null ? Math.min(newest.time, now - this.offset - this.delay) : 0;
  }

  sample(now: number): Float32Array | null {
    const newest = this.frames.at(-1);
    if (!newest) return null;
    const time = this.clock(now);
    const next = this.frames.findIndex((f) => f.time > time);
    if (next === -1) return newest.poses;
    const a = this.frames[next - 1];
    const b = this.frames[next]!;
    if (!a) return b.poses;
    return blend(a.poses, b.poses, (time - a.time) / (b.time - a.time));
  }
}

function blend(a: Float32Array, b: Float32Array, t: number): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i += POSE) {
    for (let k = 0; k < 3; k++) out[i + k] = a[i + k]! * (1 - t) + b[i + k]! * t;
    let dot = 0;
    for (let k = 3; k < POSE; k++) dot += a[i + k]! * b[i + k]!;
    const sign = dot < 0 ? -1 : 1; // q and -q are the same rotation; pick the nearer one
    let length = 0;
    for (let k = 3; k < POSE; k++) {
      out[i + k] = a[i + k]! * (1 - t) + sign * b[i + k]! * t;
      length += out[i + k]! ** 2;
    }
    length = Math.sqrt(length);
    for (let k = 3; k < POSE; k++) out[i + k]! /= length;
  }
  return out;
}
