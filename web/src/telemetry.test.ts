import { expect, test } from "vitest";
import { contacts, Telemetry, type Row } from "./telemetry";

const rows = (from: number, count: number, feet = 0): Row[] =>
  Array.from({ length: count }, (_, i) => [Number((from + i * 0.02).toFixed(2)), 0.5, 0, 0.3, feet]);

test("keeps only the last seconds, with what was asked at the time", () => {
  const t = new Telemetry(1);
  t.add(rows(0, 50), 0, 0, 1);
  t.add(rows(1, 50), 0.5, 0.1, 1);
  expect(t.samples[0]!.time).toBeCloseTo(0.98);
  expect(t.samples.at(-1)!.time).toBeCloseTo(1.98);
  expect(t.samples[0]!.asked).toBe(0);
  expect(t.samples.at(-1)!.asked).toBe(0.5);
});

test("starts again when the robot is restarted", () => {
  const t = new Telemetry(5);
  t.add(rows(3, 10), 0, 0, 1);
  t.add(rows(0, 2), 0, 0, 1);
  expect(t.samples.map((s) => s.time)).toEqual([0, 0.02]);
});

test("finds when each foot was on the ground", () => {
  const t = new Telemetry(5);
  t.add([...rows(0, 5, 1), ...rows(0.1, 5, 2), ...rows(0.2, 5, 3)], 0, 0, 1);
  expect(contacts(t.samples, 0)).toEqual([[0, 0.1], [0.2, 0.28]]);
  expect(contacts(t.samples, 1)).toEqual([[0.1, 0.28]]);
  expect(contacts([], 0)).toEqual([]);
});
