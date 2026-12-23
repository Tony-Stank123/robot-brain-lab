import { expect, test } from "vitest";
import { arc } from "./motion";

test("a straight path goes where the robot faces", () => {
  const end = arc([1, 1], Math.PI / 2, 0.5, 0, 0.4).at(-1)!;
  expect(end[0]).toBeCloseTo(1);
  expect(end[1]).toBeCloseTo(1.6);
});
test("a turning path bends to the left when turning left", () => {
  const end = arc([0, 0], 0, 0.5, 0.5, 0.4).at(-1)!;
  expect(end[0]).toBeCloseTo(Math.sin(0.6));
  expect(end[1]).toBeCloseTo(1 - Math.cos(0.6));
});
test("turning on the spot is an arc around the robot, and standing still is nothing", () => {
  const path = arc([0, 0], 0, 0, 0.5, 0.4);
  expect(path[0]).toEqual([0.4, 0]);
  expect(Math.hypot(...path.at(-1)!)).toBeCloseTo(0.4);
  expect(arc([0, 0], 0, 0.01, 0.02, 0.4)).toEqual([]);
});
