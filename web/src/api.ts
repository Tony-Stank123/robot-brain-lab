/** Everything the page asks the engine for. */
import { useEffect, useState } from "react";

export interface Goal {
  name: string;
  plain: string;
  help: string;
  technical: string;
  min: number;
  max: number;
  step: number;
  default: number;
  unit: string;
}

export interface Test {
  steps: number;
  successes: number;
  trials: number;
  falls: number;
  speed: number;
  problems: string[];
  passed: boolean;
}

export interface RunSummary {
  id: string;
  name: string;
  seed: number;
  goals: Record<string, number>;
  state: "starting" | "running" | "pausing" | "paused" | "stopped" | "interrupted" | "failed" | "done";
  reason: string;
  steps_done: number;
  steps_total: number;
  minutes: number;
  steps_per_second: number | null;
  newest: number | null;
  first_walk_steps: number | null;
  can_continue: boolean;
}

export interface Run extends RunSummary {
  progress: { steps: number; minutes: number; score: number | null; upright: number | null }[];
  tests: Test[];
  checkpoints: number[];
}

export interface Setup {
  goals: Goal[];
  steps: number;
  pretrained: string;
}

export const isActive = (state: RunSummary["state"]) => ["starting", "running", "pausing"].includes(state);

export async function ask<T>(path: string, body?: object): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/${path}`, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
  } catch {
    throw new Error("Can't reach the app. Check that the Robot Brain Lab window is still open.");
  }
  const text = await response.text();
  const answer = text ? JSON.parse(text) : undefined;
  if (!response.ok)
    throw new Error(typeof answer?.detail === "string" ? answer.detail : "That didn't work. Try again.");
  return answer as T;
}

/** Fetch now, then again every `seconds` for as long as `keepGoing` says so. */
export function usePolled<T>(path: string | null, seconds: number, keepGoing: (value: T) => boolean) {
  const [value, setValue] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [version, setVersion] = useState(0);
  useEffect(() => {
    if (!path) return;
    let timer = 0;
    let over = false;
    const load = async () => {
      let again = true;
      try {
        const fresh = await ask<T>(path);
        if (over) return;
        setValue(fresh);
        setError(null);
        again = keepGoing(fresh);
      } catch (e) {
        if (over) return;
        setError((e as Error).message);
      }
      if (again) timer = window.setTimeout(() => void load(), seconds * 1000);
    };
    void load();
    return () => {
      over = true;
      clearTimeout(timer);
    };
    // keepGoing is a pure function of the fetched value
  }, [path, seconds, version]);
  return { value, error, refresh: () => setVersion((v) => v + 1) };
}
