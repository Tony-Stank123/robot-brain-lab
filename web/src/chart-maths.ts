/** Small calculations behind the charts and time estimates. */

export function ticks(min: number, max: number, count: number): number[] {
  if (!(max > min)) return [min];
  const rough = (max - min) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const off = (step: number) => Math.abs(Math.log(step / rough));
  const step = [1, 2, 5, 10].map((m) => m * power).reduce((a, b) => (off(b) < off(a) ? b : a));
  const out: number[] = [];
  for (let i = Math.ceil(min / step - 1e-9); i * step <= max * (1 + 1e-9); i++)
    out.push(Number((i * step).toPrecision(12)) + 0);
  return out;
}

export function nearest(points: { x: number }[], x: number): number {
  let best = -1;
  points.forEach((p, i) => {
    if (best < 0 || Math.abs(p.x - x) < Math.abs(points[best]!.x - x)) best = i;
  });
  return best;
}

export function minutesAt(progress: { steps: number; minutes: number }[], steps: number): number | null {
  return (progress.find((p) => p.steps >= steps) ?? progress.at(-1))?.minutes ?? null;
}

export function duration(minutes: number): string {
  if (minutes < 0.75) return "less than a minute";
  const whole = Math.round(minutes);
  if (whole === 1) return "1 minute";
  if (whole < 90) return `${whole} minutes`;
  return `${Math.floor(whole / 60)} h ${whole % 60} min`;
}

export function timeLeft(done: number, total: number, perSecond: number | null): number | null {
  return perSecond ? (total - done) / perSecond / 60 : null;
}

export const millions = (steps: number) => `${(steps / 1e6).toFixed(1)} million`;
