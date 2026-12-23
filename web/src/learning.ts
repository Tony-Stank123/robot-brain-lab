/** Which lessons are done, and the goal you are working on. Kept in a file beside your work. */
import { useCallback, useEffect, useRef, useState } from "react";
import { ask } from "./api";
import { isQuiz, LESSONS, Watcher, type Goal, type Lesson } from "./lessons";
import { getStatus, onHappened, send, useStatus } from "./store";
import { complain } from "./ui";

export interface Progress {
  reached: Record<string, number>; // how many goals of each lesson, this time round
  done: string[];
  active: string | null;
}

export interface Learning extends Progress {
  ready: boolean;
  lesson: Lesson | null; // the active one
  goal: Goal | null; // its next goal, or null when all are reached
  start: (lesson: string) => void;
  answered: () => void; // a question, with the right answer
  leave: () => void;
}

const EMPTY: Progress = { reached: {}, done: [], active: null };

/** One goal further, or several. The last one finishes the lesson. */
export function advance(now: Progress, by: number): Progress {
  const lesson = LESSONS.find((l) => l.id === now.active);
  if (!lesson || !by) return now;
  const count = Math.min(lesson.goals.length, (now.reached[lesson.id] ?? 0) + by);
  const finished = count === lesson.goals.length && !now.done.includes(lesson.id);
  return {
    ...now,
    reached: { ...now.reached, [lesson.id]: count },
    done: finished ? [...now.done, lesson.id] : now.done,
  };
}

/** One act can reach two goals in a row, such as "judge a reward" and "write a good one". */
export function reachedBy(now: Progress, what: string, detail?: unknown): number {
  const goals = LESSONS.find((l) => l.id === now.active)?.goals ?? [];
  const from = now.reached[now.active ?? ""] ?? 0;
  let at = from;
  while (goals[at] && new Watcher(goals[at]!).hears(what, detail)) at++;
  return at - from;
}

export function useLearning(): Learning {
  const [progress, setProgress] = useState<Progress | null>(null);
  const latest = useRef(EMPTY);
  const change = useCallback((next: Progress) => {
    if (next === latest.current) return;
    latest.current = next;
    setProgress(next);
    ask("progress", next, "PUT").catch(complain);
  }, []);
  useEffect(() => {
    ask<Partial<Progress>>("progress").then(
      (p) => setProgress((latest.current = { ...EMPTY, ...p })),
      () => setProgress(EMPTY),
    );
    return onHappened((what, detail) => change(advance(latest.current, reachedBy(latest.current, what, detail))));
  }, [change]);

  const now = progress ?? EMPTY;
  const lesson = LESSONS.find((l) => l.id === now.active) ?? null;
  const goal = lesson?.goals[now.reached[lesson.id] ?? 0] ?? null;

  const watcher = useRef<Watcher | null>(null);
  if (goal && !isQuiz(goal) && watcher.current?.goal !== goal) watcher.current = new Watcher(goal);
  const moment = useStatus((s) => `${s.time} ${s.state}`);
  useEffect(() => {
    if (goal && watcher.current?.goal === goal && watcher.current.sees(getStatus())) change(advance(latest.current, 1));
  }, [moment, goal, change]);

  return {
    ...now,
    ready: progress !== null,
    lesson,
    goal,
    start: (id) => {
      const { goals, begin } = LESSONS.find((l) => l.id === id)!;
      const again = (now.reached[id] ?? 0) >= goals.length;
      if (begin && (again || !now.reached[id])) send(begin);
      change({ ...now, active: id, reached: again ? { ...now.reached, [id]: 0 } : now.reached });
    },
    answered: () => change(advance(latest.current, 1)),
    leave: () => change({ ...now, active: null }),
  };
}
