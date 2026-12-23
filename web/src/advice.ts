/** Say in plain words why a machine isn't doing well, and what to try. */
import type { Run } from "./api";

export function advice(run: Pick<Run, "tests" | "goals" | "steps_total" | "injury">): string | null {
  const last = run.tests.at(-1);
  if (!last || last.passed || last.steps < run.steps_total * 0.3) return null;
  const g = run.goals;
  if (last.falls > last.trials / 2) {
    const why = (g.pushes ?? 1) > 1 ? "The random shoves are set high. Try lowering them." : "Give it more practice.";
    return `It keeps falling over. ${why}`;
  }
  if (Math.abs(last.speed) < 0.15) {
    const strict = (g.smooth ?? 1) > 1 || (g.high_steps ?? 1) > 1;
    return (
      "It found that standing still is the safest way to earn points. " +
      (strict
        ? "Moving costs it too much. Try lowering Move smoothly and Lift the feet."
        : "Try raising Follow commands, or give it more practice.")
    );
  }
  if (last.problems.length) return `It moves, but not properly. ${last.problems[0]} Try raising Lift the feet.`;
  if (last.speed < 0.35) return "It moves, but too slowly. Try raising Follow commands, or give it more practice.";
  if (last.speed > 0.65) return "It moves faster than you ask. Try raising Follow commands.";
  return "It nearly passes. A little more practice may be enough.";
}
