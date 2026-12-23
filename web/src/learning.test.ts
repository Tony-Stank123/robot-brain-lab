import { expect, test } from "vitest";
import { advance, reachedBy, type Progress } from "./learning";

const at = (active: string, reached = 0): Progress => ({ active, reached: { [active]: reached }, done: [] });

test("reaching the last goal finishes the lesson, once", () => {
  const almost = at("push", 2);
  const done = advance(almost, 1);
  expect(done.done).toEqual(["push"]);
  expect(advance({ ...done, reached: { push: 2 } }, 1).done).toEqual(["push"]);
  expect(advance(done, 1).reached.push).toBe(3);
});
test("one act can reach two goals", () => {
  expect(reachedBy(at("reward"), "judged", true)).toBe(2);
  expect(reachedBy(at("reward"), "judged", false)).toBe(1);
  expect(reachedBy(at("reward", 1), "judged", false)).toBe(0);
});
test("nothing counts without a lesson", () => {
  const idle = { active: null, reached: {}, done: [] };
  expect(reachedBy(idle, "shove")).toBe(0);
  expect(advance(idle, 1)).toBe(idle);
});
