/** Five small goals that show a newcomer around. They tick themselves off. */
import { useEffect, useRef, useState } from "react";
import type { Status } from "./live";

const MISSIONS = [
  { id: "steer", text: "Make it turn", where: "watch", how: "Use the Turn buttons below." },
  { id: "shove", text: "Shove it", where: "test", how: "Open Test and press From the right." },
  { id: "build", text: "Run a brain made of blocks", where: "build", how: "Open Build and press Run it." },
  { id: "change", text: "Change your blocks while it runs", where: "build", how: "Try another Lift or Stride." },
  { id: "train", text: "Let a machine teach itself", where: "train", how: "Open Train and press Start training. It takes about 10 minutes." },
];
const KEY = "missions";

const saved = (): string[] => {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? "[]") as string[];
  } catch {
    return [];
  }
};

export function Missions({ status, shoved }: { status: Status; shoved: boolean }) {
  const [done, setDone] = useState(saved);
  const first = useRef<{ brain: string; scene: number } | null>(null); // the first look at your own brain
  const brain = status.brain?.id ?? "";
  const now: Record<string, boolean> = {
    steer: !!status.asked?.[2],
    shove: shoved,
    build: brain.startsWith("design:"),
    train: /^\d{4}-/.test(brain),
  };
  if (now.build && status.scene !== undefined) {
    if (first.current?.brain !== brain) first.current = { brain, scene: status.scene };
    else if (status.scene > first.current.scene) now.change = true;
  }
  const fresh = MISSIONS.filter((m) => now[m.id] && !done.includes(m.id)).map((m) => m.id);
  useEffect(() => {
    if (!fresh.length) return;
    const all = [...done, ...fresh];
    setDone(all);
    try {
      localStorage.setItem(KEY, JSON.stringify(all));
    } catch {
      // private windows can refuse to remember
    }
  }, [fresh.join()]);
  const count = MISSIONS.filter((m) => done.includes(m.id)).length;
  if (count === MISSIONS.length) return null;
  const next = MISSIONS.find((m) => !done.includes(m.id))!;
  return (
    <details>
      <summary>
        Missions: {count} of {MISSIONS.length}
      </summary>
      <ul className="missions">
        {MISSIONS.map((m) => (
          <li key={m.id} className={done.includes(m.id) ? "done" : ""}>
            <a href={`#${m.where}`}>{m.text}</a>
            {done.includes(m.id) ? <span> Done</span> : m === next && <small>{m.how}</small>}
          </li>
        ))}
      </ul>
    </details>
  );
}
