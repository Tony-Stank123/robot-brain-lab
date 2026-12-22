import { describe, expect, it } from "vitest";
import { duration, minutesAt, nearest, ticks, timeLeft } from "./chart-maths";

describe("ticks", () => {
  it("uses round numbers that cover the range", () => {
    expect(ticks(0, 80, 4)).toEqual([0, 20, 40, 60, 80]);
    expect(ticks(0, 0.7, 3)).toEqual([0, 0.2, 0.4, 0.6]);
    expect(ticks(-3, 40, 4)).toEqual([0, 10, 20, 30, 40]);
  });
  it("copes with an empty range", () => expect(ticks(5, 5, 4)).toEqual([5]));
});

it("finds the nearest point", () => {
  const points = [{ x: 0 }, { x: 10 }, { x: 30 }];
  expect(nearest(points, 21)).toBe(2);
  expect(nearest(points, 19)).toBe(1);
  expect(nearest([], 1)).toBe(-1);
});

it("finds how many minutes of practice a brain had", () => {
  const progress = [
    { steps: 100, minutes: 1 },
    { steps: 200, minutes: 2 },
  ];
  expect(minutesAt(progress, 200)).toBe(2);
  expect(minutesAt(progress, 150)).toBe(2);
  expect(minutesAt([], 150)).toBeNull();
});

it("writes durations the way people say them", () => {
  expect(duration(0.4)).toBe("less than a minute");
  expect(duration(1.2)).toBe("1 minute");
  expect(duration(9.6)).toBe("10 minutes");
  expect(duration(130)).toBe("2 h 10 min");
});

it("estimates the time left, or says nothing without a speed", () => {
  expect(timeLeft(0, 6_000_000, 50_000)).toBeCloseTo(2);
  expect(timeLeft(0, 6_000_000, null)).toBeNull();
});
