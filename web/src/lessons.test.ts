import { describe, expect, it } from "vitest";
import { isQuiz, LESSONS, Watcher } from "./lessons";
import type { Status } from "./live";

const status = (part: Partial<Status>): Status => ({ state: "walking", message: "", paused: false, time: 0, ...part });

describe("the learning path", () => {
  it("has ten lessons, each with goals, and one right answer to every question", () => {
    expect(LESSONS).toHaveLength(10);
    expect(new Set(LESSONS.map((l) => l.id)).size).toBe(10);
    for (const lesson of LESSONS) {
      expect(lesson.goals.length).toBeGreaterThan(1);
      for (const g of lesson.goals)
        if (isQuiz(g)) expect(g.options[g.right]).toBeTruthy();
        else expect("when" in g || "event" in g).toBe(true);
    }
  });
});

describe("a goal", () => {
  const [ahead, , stop] = LESSONS[0]!.goals;
  it("counts only when it lasts, and not while paused", () => {
    const w = new Watcher(ahead!);
    const moving = { asked: [0.5, 0, 0] as [number, number, number], walking_speed: 0.4 };
    expect(w.sees(status({ ...moving, time: 1 }))).toBe(false);
    expect(w.sees(status({ ...moving, time: 2 }))).toBe(false);
    expect(w.sees(status({ time: 2.2, walking_speed: 0 }))).toBe(false); // starts again from here
    expect(w.sees(status({ ...moving, time: 2.4 }))).toBe(false);
    expect(w.sees(status({ ...moving, time: 9, paused: true }))).toBe(false);
    expect(w.sees(status({ ...moving, time: 9.1 }))).toBe(false);
    expect(w.sees(status({ ...moving, time: 10.7 }))).toBe(true);
  });
  it("copes with a robot that starts again", () => {
    const w = new Watcher(stop!);
    const still = { asked: [0, 0, 0] as [number, number, number], walking_speed: 0 };
    w.sees(status({ ...still, time: 50 }));
    expect(w.sees(status({ ...still, time: 0.1 }))).toBe(false);
    expect(w.sees(status({ ...still, time: 1.2 }))).toBe(true);
  });
  it("can be something you do, with a condition", () => {
    const w = new Watcher(LESSONS.find((l) => l.id === "reward")!.goals[1]!);
    expect(w.hears("judged", false)).toBe(false);
    expect(w.hears("shove", true)).toBe(false);
    expect(w.hears("judged", true)).toBe(true);
  });
  it("tells early brains of a run from late ones", () => {
    const [, early, late] = LESSONS.find((l) => l.id === "learn")!.goals;
    const brain = (id: string) => status({ brain: { id, label: "", learned: true, steers: true }, time: 5 });
    const [a, b] = [new Watcher(early!), new Watcher(late!)];
    a.sees({ ...brain("example-walk/5013504"), time: 1 });
    b.sees({ ...brain("2026-12-23_004345_walk_s1/12386304"), time: 1 });
    expect(a.sees(brain("example-walk/5013504"))).toBe(true);
    expect(b.sees(brain("2026-12-23_004345_walk_s1/12386304"))).toBe(true);
    expect(new Watcher(late!).sees(brain("walker"))).toBe(false);
  });
});
