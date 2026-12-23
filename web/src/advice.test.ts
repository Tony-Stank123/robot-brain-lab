import { expect, test } from "vitest";
import { advice } from "./advice";

const run = (test: object, goals = {}, task: "steer" | "flag" = "steer") => ({
  task,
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
test("has other advice for a flag", () => {
  const flag = (test: object, goals = {}) => advice(run({ speed: undefined, seconds: null, ...test }, goals, "flag"));
  expect(flag({ successes: 7 })).toContain("7 of 10");
  expect(flag({})).toContain("easier course");
  expect(flag({}, { punish: 3 })).toContain("afraid");
  expect(flag({ falls: 8 }, { hurry: 3 })).toContain("hurry");
  expect(flag({ passed: true })).toBeNull();
});
