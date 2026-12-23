import { expect, test } from "vitest";
import { pace } from "./pace";

/** How many pictures a second are drawn on a screen that refreshes `hertz` times a second. */
function drawn(hertz: number) {
  const due = pace();
  let count = 0;
  for (let i = 0; i < hertz * 3; i++) if (due((i * 1000) / hertz) && i >= hertz) count++;
  return count / 2;
}

test("a fast screen doesn't make the computer draw more than anyone can see", () => {
  expect(drawn(120)).toBe(60);
  expect(drawn(144)).toBe(72); // every second refresh, because 60 wouldn't fit evenly
  expect(drawn(165)).toBeCloseTo(82.5, 0);
  expect(drawn(240)).toBe(60);
});
test("an ordinary or a slow screen shows every picture", () => {
  for (const hertz of [30, 60, 75, 100]) expect(drawn(hertz)).toBe(hertz);
});
