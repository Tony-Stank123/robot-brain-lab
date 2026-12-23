/** The last seconds of measurements, for the charts under the 3D view. */

export interface Sample {
  time: number; // simulated seconds
  speed: number; // forward m/s
  turning: number; // rad/s
  height: number; // metres
  feet: number; // one bit for each foot that touches the ground
  asked: number; // the speed you asked for
  turn: number; // and the turning
  wanted: number; // and, for a drone, the height
}

/** What the engine sends for one step: time, speed, turning, height and feet. */
export type Row = [number, number, number, number, number];

export class Telemetry {
  readonly samples: Sample[] = [];

  constructor(private readonly keep = 11) {}

  add(rows: Row[], asked: number, turn: number, wanted: number) {
    for (const [time, speed, turning, height, feet] of rows) {
      const last = this.samples.at(-1);
      if (last && time <= last.time) this.samples.length = 0; // it was restarted
      this.samples.push({ time, speed, turning, height, feet, asked, turn, wanted });
    }
    const end = this.samples.at(-1)?.time ?? 0;
    const old = this.samples.findIndex((s) => s.time >= end - this.keep);
    if (old > 0) this.samples.splice(0, old);
  }

  clear() {
    this.samples.length = 0;
  }
}

/** The stretches of time in which one foot is on the ground. */
export function contacts(samples: Sample[], foot: number): [from: number, to: number][] {
  const found: [number, number][] = [];
  let from: number | null = null;
  for (const s of samples) {
    const down = (s.feet >> foot) & 1;
    if (down && from === null) from = s.time;
    if (!down && from !== null) {
      found.push([from, s.time]);
      from = null;
    }
  }
  if (from !== null) found.push([from, samples.at(-1)!.time]);
  return found;
}
