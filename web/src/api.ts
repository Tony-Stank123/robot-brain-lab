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
  robot: string;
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
  can_build_on: boolean;
  instinct: string;
  sensors: string[];
  rhythm: number;
  memory: number;
  real_senses: boolean;
  obstacles: number;
  injury: string;
  start_from: string;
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

export interface Machine {
  id: string;
  name: string;
  kind: "legs" | "wheels" | "rotors";
  motors: number;
  limbs: string[];
  feet: string[];
  steer_limits: [number, number, number];
  pretrained: string | null;
  problem?: string;
}

export interface BrainChoice {
  id: string;
  label?: string;
  run?: string; // for brains trained here
  steps?: number;
}

export const brainName = (b: BrainChoice) =>
  b.label ?? `Trained ${runName(b.run!)}, ${(b.steps! / 1e6).toFixed(1)}M steps`;

export const isActive = (state: RunSummary["state"]) => ["starting", "running", "pausing"].includes(state);

type Method = "GET" | "POST" | "PUT" | "DELETE";

export async function ask<T>(path: string, body?: object, method?: Method): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/${path}`, {
      method: method ?? (body ? "POST" : "GET"),
      headers: body && !(body instanceof File) ? { "Content-Type": "application/json" } : {},
      body: body instanceof File ? body : body ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
  } catch {
    throw new Error("Can't reach the app. Check that the Robot Brain Lab window is still open.");
  }
  const text = await response.text();
  const answer = text ? JSON.parse(text) : undefined;
  if (!response.ok) {
    const message = typeof answer?.detail === "string" ? answer.detail : "That didn't work. Try again.";
    throw Object.assign(new Error(message), { node: answer?.node ?? null });
  }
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

/** 2026-12-23_004345_walk_s1 becomes "23 Dec, 00:43". */
export function runName(id: string): string {
  const m = /^(\d{4})-(\d\d)-(\d\d)_(\d\d)(\d\d)/.exec(id);
  if (!m) return id;
  const date = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  return `${date.toLocaleDateString("en-GB", { day: "numeric", month: "short" })}, ${m[4]}:${m[5]}`;
}
