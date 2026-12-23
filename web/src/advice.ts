/** Say in plain words why a machine isn't doing well, and what to try. */
import type { Run, Test } from "./api";

export function advice(run: Pick<Run, "tests" | "goals" | "steps_total" | "injury" | "task">): string | null {
  const last = run.tests.at(-1);
  if (!last || last.passed || last.steps < run.steps_total * 0.3) return null;
  const g = run.goals;
  if (run.task === "flag") return aboutFlag(last, g);
  const speed = last.speed ?? 0;
  if (last.falls > last.trials / 2) {
    const why = (g.pushes ?? 1) > 1 ? "The random shoves are set high. Try lowering them." : "Give it more practice.";
    return `It keeps falling over. ${why}`;
  }
  if (Math.abs(speed) < 0.15) {
    const strict = (g.smooth ?? 1) > 1 || (g.high_steps ?? 1) > 1;
    return (
      "It found that standing still is the safest way to earn points. " +
      (strict
        ? "Moving costs it too much. Try lowering Move smoothly and Lift the feet."
        : "Try raising Follow commands, or give it more practice.")
    );
  }
  if (last.problems.length) return `It moves, but not properly. ${last.problems[0]} Try raising Lift the feet.`;
  if (speed < 0.35) return "It moves, but too slowly. Try raising Follow commands, or give it more practice.";
  if (speed > 0.65) return "It moves faster than you ask. Try raising Follow commands.";
  return "It nearly passes. A little more practice may be enough.";
}

function aboutFlag(last: Test, g: Record<string, number>): string {
  if (last.falls > last.trials / 2)
    return "It keeps falling or crashing on the way. " + ((g.hurry ?? 1) > 1 ? "It may be in too much of a hurry. Try lowering Reward being fast." : "Try raising Punish failures.");
  if (last.successes)
    return `It got there in ${last.successes} of ${last.trials} tries. More practice usually makes it reliable.`;
  if ((g.punish ?? 1) > 1) return "It hasn't got there yet. If failing costs a lot, it may be afraid to try. Lower Punish failures.";
  return "It hasn't got there yet. Give it more practice, or begin with an easier course: move the flag closer, train, and then train it further.";
}
