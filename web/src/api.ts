/** Everything the page asks the engine for. */
import { useEffect, useState } from "react";
import type { Option } from "./ui";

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
  task: "" | Task; // the one task it belongs to
}

/** Go where you steer it, or find its own way to the flag. */
export type Task = "steer" | "flag";

/** How the machine on show gets to the flag. */
export interface Way {
  flag: [number, number] | null;
  length: number; // metres, the shortest way round
  seconds: number; // allowed for one try
  reachable: boolean;
}

export interface Test {
  steps: number;
  successes: number;
  trials: number;
  falls: number;
  speed?: number; // m/s, in the walking test
  seconds?: number | null; // to the flag, on average
  problems: string[];
  passed: boolean;
}

export interface RunSummary {
  id: string;
  example: boolean; // comes with the app
  name: string;
  robot: string;
  task: Task;
  flag: [number, number] | null;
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
  progress: {
    steps: number;
    minutes: number;
    score: number | null;
    upright: number | null;
    reached: number | null; // share of whole tries that got to the flag
    seconds: number | null; // how long those took
  }[];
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
  imported: string | null; // the day you brought it in
  notes: { level: "good" | "note" | "warn"; text: string }[];
  settings: ImportSettings | null; // only while the app still has its files
}

export interface ImportSettings {
  model: string;
  models?: string[]; // everything in the files that describes a machine
  name: string;
  kind: "" | Machine["kind"];
  front: number; // degrees
  strength: number;
}

export interface BrainChoice {
  id: string;
  label?: string;
  run?: string; // for brains trained here
  steps?: number;
  made?: "blocks" | "code" | "file";
  task?: Task;
}

/** Brains as a list to choose from, in groups. `now` is added when it isn't in the list, such as an older one of a run. */
export function brainOptions(brains: BrainChoice[] | null, now?: { id: string; label: string } | null): Option[] {
  const found = (brains ?? []).map((b): Option => {
    if (b.id === "walker") return { value: b.id, label: "Pre-trained brain", note: "comes with the app" };
    if (b.id === "stand") return { value: b.id, label: "Resting rule", note: "only holds still" };
    if (b.run) return { value: b.id, label: runName(b.run), note: `${b.task === "flag" ? "to the flag, " : ""}${(b.steps! / 1e6).toFixed(1)}M steps`, group: "Trained here" };
    return { value: b.id, label: b.label!, group: b.made === "file" ? "Imported" : "Built here" };
  });
  if (now && brains && !found.some((o) => o.value === now.id)) found.push({ value: now.id, label: now.label, group: "On show" });
  return found;
}

export const isActive = (state: RunSummary["state"]) => ["starting", "running", "pausing"].includes(state);

type Method = "GET" | "POST" | "PUT" | "DELETE";

export async function ask<T>(path: string, body?: object, method?: Method): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/${path}`, {
      method: method ?? (body ? "POST" : "GET"),
      headers: body && !(body instanceof Blob) ? { "Content-Type": "application/json" } : {},
      body: body instanceof Blob ? body : body ? JSON.stringify(body) : undefined,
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

/** Make a file on the other side, and hand it over with its name. */
export async function fetchFile(path: string, body?: Blob | null): Promise<{ blob: Blob; name: string }> {
  const answer = await fetch(`/api/${path}`, body === undefined ? {} : { method: "POST", body });
  if (!answer.ok) throw new Error(((await answer.json()) as { detail?: string }).detail ?? "That didn't work. Try again.");
  const name = /filename="(.+)"/.exec(answer.headers.get("Content-Disposition") ?? "")?.[1] ?? "robot.zip";
  return { blob: await answer.blob(), name };
}

/** A brain's id as part of an address. */
export const idPath = (id: string) => id.split("/").map(encodeURIComponent).join("/");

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
  if (id === "example-walk") return "Example: learning to walk";
  if (id === "example-flag") return "Example: reaching a flag";
  const m = /^(\d{4})-(\d\d)-(\d\d)_(\d\d)(\d\d)/.exec(id);
  if (!m) return id;
  const date = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  return `${date.toLocaleDateString("en-GB", { day: "numeric", month: "short" })}, ${m[4]}:${m[5]}`;
}
