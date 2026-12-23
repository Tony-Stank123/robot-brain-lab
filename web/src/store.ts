/** What the simulation says right now. Each part of the page listens only to what it shows. */
import { useRef, useSyncExternalStore } from "react";
import { Live, type Message, type Status } from "./live";
import { Telemetry } from "./telemetry";

let status: Status = { state: "starting", message: "Starting the simulation", paused: false, time: 0 };
let live: Live | null = null;
const listeners = new Set<() => void>();

/** Your robot's measurements, and those of the second one. */
export const telemetry = [new Telemetry(), new Telemetry()] as const;

function receive(next: Status) {
  const [asked = 0, , turn = 0] = next.asked ?? [];
  [next, next.rival].forEach((robot, i) => {
    if (robot?.samples) telemetry[i]!.add(robot.samples, asked, turn, next.target_height ?? 0);
    else if (i) telemetry[1].clear();
  });
  status = next;
  listeners.forEach((f) => f());
}

export function connect(): Live {
  live = new Live(receive);
  return live;
}

export const getStatus = () => status;

/** Part of the status. The component is drawn again only when that part changes. */
export function useStatus<T>(pick: (s: Status) => T): T {
  const last = useRef<{ value: T; text: string } | null>(null);
  return useSyncExternalStore(
    (f) => (listeners.add(f), () => listeners.delete(f)),
    () => {
      const value = pick(status);
      const text = JSON.stringify(value) ?? "";
      if (last.current?.text !== text) last.current = { value, text };
      return last.current.value;
    },
  );
}

/** What you did, for the lessons: "shove", "code", "project" and so on. */
const watchers = new Set<(what: string, detail?: unknown) => void>();
export const happened = (what: string, detail?: unknown) => watchers.forEach((f) => f(what, detail));
export function onHappened(f: (what: string, detail?: unknown) => void) {
  watchers.add(f);
  return () => void watchers.delete(f);
}

export function send(message: Message) {
  if ("shove" in message) happened("shove");
  live?.send(message);
}
export const watch = (brain: string) => send({ brain });

export const isRunning = (s: Status) => !["starting", "stopped", "lost"].includes(s.state);
