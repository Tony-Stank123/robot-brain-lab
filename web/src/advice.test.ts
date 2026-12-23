import { expect, test } from "vitest";
import { advice } from "./advice";

const run = (test: object, goals = {}) => ({
  steps_total: 100,
  injury: "",
  goals,
  tests: [{ steps: 90, successes: 0, trials: 10, falls: 0, speed: 0.5, problems: [], passed: false, ...test }],
});

test("explains standing still, and blames strict goals only when they are strict", () => {
  expect(advice(run({ speed: 0.01 }))).toContain("raising Follow commands");
  expect(advice(run({ speed: 0.01 }, { smooth: 4 }))).toContain("lowering Move smoothly");
});
test("explains falling", () => {
  expect(advice(run({ falls: 9 }, { pushes: 2 }))).toContain("shoves are set high");
});
test("says nothing when it works, or when it is too early to tell", () => {
  expect(advice(run({ passed: true }))).toBeNull();
  expect(advice(run({ steps: 10 }))).toBeNull();
});
