/** Drawing at a steady pace. The physics sends 60 pictures a second, so a fast screen is no reason to draw 144. */

const WANTED = 1000 / 60; // milliseconds between pictures
const REMEMBER = 15;

/** Says for every refresh of the screen whether to draw. It skips whole refreshes, so the movement stays even. */
export function pace() {
  const times: number[] = [];
  let skipped = 0;
  return (now: number) => {
    times.push(now);
    if (times.length > REMEMBER) times.shift();
    const gaps = times.slice(1).map((t, i) => t - times[i]!);
    const refresh = gaps.sort((a, b) => a - b)[gaps.length >> 1] ?? WANTED;
    if (++skipped < Math.floor((WANTED + 1) / refresh)) return false;
    skipped = 0;
    return true;
  };
}

/** Calls `draw` at that pace until the returned function is called. */
export function drawing(draw: () => void) {
  const due = pace();
  let frame = requestAnimationFrame(function next(now) {
    frame = requestAnimationFrame(next);
    if (due(now)) draw();
  });
  return () => cancelAnimationFrame(frame);
}
