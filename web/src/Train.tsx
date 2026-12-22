import { useEffect, useState } from "react";
import { ask, isActive, usePolled, type Run, type RunSummary, type Setup } from "./api";
import { Chart } from "./Chart";
import { duration, millions, minutesAt, timeLeft } from "./chart-maths";

interface Props {
  setup: Setup | null;
  runId: string | null;
  open: (run: string | null) => void;
  watching: string | null; // id of the brain in the live view
  watch: (brain: string) => void;
}

export function Train(props: Props) {
  return props.runId ? (
    <RunPanel key={props.runId} {...props} runId={props.runId} />
  ) : (
    <NewRun {...props} />
  );
}

function NewRun({ setup, open }: Props) {
  const runs = usePolled<RunSummary[]>("runs", 5, () => true);
  const computer = usePolled<{ problems: string[] }>("computer", 5, () => true);
  const [goals, setGoals] = useState<Record<string, number>>({});
  const [steps, setSteps] = useState(30);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const active = runs.value?.find((r) => isActive(r.state));
  const measured = runs.value?.find((r) => r.steps_per_second)?.steps_per_second ?? null;
  const minutes = 1 + timeLeft(0, steps * 1e6, measured ?? 55_000)!;
  const changed = Object.keys(goals).length > 0 || steps !== 30;

  const start = async () => {
    setStarting(true);
    setError(null);
    try {
      open((await ask<{ id: string }>("runs", { goals, steps: steps * 1e6 })).id);
    } catch (e) {
      setError((e as Error).message);
      setStarting(false);
    }
  };

  return (
    <aside className="side" aria-label="Train">
      <h2>Train your own dog</h2>
      <p className="soft">
        4,096 copies of the dog practise at once and{" "}
        <dfn title="Reinforcement learning: PPO on a sum of weighted reward terms">earn points</dfn> for doing what
        you ask. Choose what earns points, then watch it learn.
      </p>
      {setup?.goals.map((g) => (
        <Slider
          key={g.name}
          {...g}
          value={goals[g.name] ?? g.default}
          onChange={(v) =>
            setGoals(({ [g.name]: _, ...rest }) => (v === g.default ? rest : { ...rest, [g.name]: v }))
          }
        />
      ))}
      <Slider
        plain="Practice"
        help="More practice usually means a steadier walk. In our tests it first walked after about 12 million."
        technical="Total environment steps, summed over all parallel robots"
        min={5}
        max={100}
        step={5}
        default={30}
        unit=" million steps"
        value={steps}
        onChange={setSteps}
      />
      {computer.value?.problems.map((p) => (
        <p className="warning" key={p}>
          {p}
        </p>
      ))}
      {error && (
        <p className="warning" role="alert">
          {error}
        </p>
      )}
      {active ? (
        <p className="warning">
          One dog is already training.{" "}
          <button className="link" onClick={() => open(active.id)}>
            Watch it learn
          </button>
        </p>
      ) : (
        <div className="actions">
          <button className="main" disabled={starting || !setup} onClick={() => void start()}>
            {starting ? "Starting" : "Start training"}
          </button>
          {changed && (
            <button
              onClick={() => {
                setGoals({});
                setSteps(30);
              }}
            >
              Reset sliders
            </button>
          )}
        </div>
      )}
      <p className="soft">
        Takes about {duration(minutes)}
        {measured ? ", going by your earlier runs." : " on a laptop with an RTX 4050."}
      </p>
      {!!runs.value?.length && (
        <>
          <h3>Your dogs</h3>
          <ul className="list">
            {runs.value.map((r) => (
              <li key={r.id}>
                <button onClick={() => open(r.id)}>
                  <b>{runName(r.id)}</b>
                  <span>{outcome(r)}</span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </aside>
  );
}

function RunPanel({ setup, runId, open, watching, watch }: Props & { runId: string }) {
  const { value: run, error, refresh } = usePolled<Run>(
    `runs/${encodeURIComponent(runId)}`,
    2,
    (r) => isActive(r.state) || r.tests.length < r.checkpoints.length,
  );
  const [follow, setFollow] = useState(true);
  const [problem, setProblem] = useState<string | null>(null);
  const newest = run?.newest ?? null;

  useEffect(() => {
    if (follow && newest !== null) watch(`${runId}/${newest}`);
  }, [follow, newest, runId]);

  if (!run)
    return (
      <aside className="side">
        <p className="soft">{error ?? "Loading"}</p>
        {error && <button onClick={() => open(null)}>Back</button>}
      </aside>
    );

  const act = async (action: "pause" | "continue") => {
    setProblem(null);
    try {
      await ask(`runs/${encodeURIComponent(runId)}/${action}`, {});
    } catch (e) {
      setProblem((e as Error).message);
    }
    refresh();
  };
  const pick = (steps: number) => {
    setFollow(steps === newest);
    watch(`${runId}/${steps}`);
  };
  const minutes = (steps: number) => minutesAt(run.progress, steps);
  const watched = watching?.startsWith(`${runId}/`) ? Number(watching.split("/")[1]) : undefined;
  const scores = run.progress.filter((p) => p.score !== null);
  const top = Math.max(20, ...scores.map((p) => p.score!)) * 1.05;
  const changes = setup?.goals.filter((g) => run.goals[g.name] !== g.default) ?? [];

  return (
    <aside className="side" aria-label="Training run">
      <button className="link" onClick={() => open(null)}>
        Back to all dogs
      </button>
      <h2>{TITLES[run.state]}</h2>
      <p aria-live="polite">{situation(run)}</p>
      {run.reason && <p className="warning">{run.reason}</p>}
      {problem && (
        <p className="warning" role="alert">
          {problem}
        </p>
      )}
      <progress max={run.steps_total} value={run.steps_done} aria-label="Practice done" />
      <div className="actions">
        {isActive(run.state) && (
          <button disabled={run.state !== "running"} onClick={() => void act("pause")}>
            {run.state === "pausing" ? "Saving" : "Pause training"}
          </button>
        )}
        {run.can_continue && (
          <button className="main" onClick={() => void act("continue")}>
            Continue training
          </button>
        )}
        {!follow && (
          <button onClick={() => setFollow(true)}>Watch the newest brain</button>
        )}
      </div>

      <h3>Can it walk?</h3>
      <p className="soft">
        Each saved brain takes the same{" "}
        <dfn title="walk-flat@1: 10 fixed starts, no falls, within 0.15 m/s of the command in at least 9">
          walking test
        </dfn>
        : walk at 0.5 metres a second for 10 seconds, 10 times. Click a dot to watch that brain.
      </p>
      <Chart
        label={`Walking speed of ${run.tests.length} saved brains. The table below has the numbers.`}
        dots
        points={run.tests.map((t) => ({
          x: t.steps,
          y: Math.min(Math.max(t.speed, 0), 0.8),
          good: t.passed,
          value: `${t.speed.toFixed(2)} m/s, ${t.passed ? "passed" : "not yet"}`,
          note: `${millions(t.steps)} steps`,
        }))}
        xMax={run.steps_total}
        yMin={0}
        yMax={0.8}
        height={150}
        band={{ from: 0.35, to: 0.65, label: "Right speed" }}
        selected={watched}
        onPick={pick}
      />
      <p className="axis">Speed in m/s against million steps of practice. Filled dots passed.</p>

      <h3>Practice score</h3>
      <p className="soft">
        Average points in the last 100 tries. A dog can score well without walking, for example by
        standing safely still. Engineers call that{" "}
        <dfn title="Scoring well without doing what was intended">reward hacking</dfn>, and it's why there is a
        separate walking test.
      </p>
      <Chart
        label={`Practice score, now ${scores.at(-1)?.score?.toFixed(0) ?? "not known yet"}`}
        points={scores.map((p) => ({
          x: p.steps,
          y: Math.max(p.score!, 0),
          value: `${p.score!.toFixed(1)} points`,
          note: `${millions(p.steps)} steps, ${duration(p.minutes)}`,
        }))}
        xMax={run.steps_total}
        yMin={0}
        yMax={top}
        height={130}
      />
      <p className="axis">Points against million steps of practice.</p>

      <h3>Saved brains</h3>
      {run.checkpoints.length === 0 && <p className="soft">The first one appears soon after practice begins.</p>}
      <ul className="list">
        {[...run.checkpoints].reverse().map((steps) => {
          const test = run.tests.find((t) => t.steps === steps);
          const m = minutes(steps);
          return (
            <li key={steps}>
              <button aria-pressed={steps === watched} onClick={() => pick(steps)}>
                <b>{millions(steps)} steps</b>
                <span>
                  {m !== null && `${m.toFixed(1)} min. `}
                  {test
                    ? `${test.passed ? "Passed" : "Not yet"}: ${test.speed.toFixed(2)} m/s, ${test.falls} falls`
                    : "Being tested"}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
      <p className="soft">
        {changes.length
          ? `Changed goals: ${changes.map((g) => `${g.plain.toLowerCase()} ${run.goals[g.name]}${g.unit}`).join(", ")}. `
          : "Standard goals. "}
        Seed {run.seed}. Everything is saved in runs/{run.id}.
      </p>
    </aside>
  );
}

const TITLES: Record<Run["state"], string> = {
  starting: "Getting ready",
  running: "Learning to walk",
  pausing: "Saving",
  paused: "Paused",
  stopped: "Stopped",
  interrupted: "Interrupted",
  failed: "Training failed",
  done: "Training finished",
};

function situation(run: Run): string {
  if (isActive(run.state) && !run.progress.length)
    return "Setting up thousands of dogs on the graphics card. This takes about a minute.";
  const first = run.first_walk_steps;
  const when = first === null ? null : minutesAt(run.progress, first);
  const walked =
    first === null
      ? run.state === "done" && run.tests.length === run.checkpoints.length
        ? " It never passed the walking test."
        : ""
      : ` It first passed the walking test after ${duration(when ?? 0)}.`;
  const amount = `${millions(run.steps_done)} of ${millions(run.steps_total)} steps`;
  if (run.state !== "running") return `${amount}, ${duration(run.minutes)} of practice.${walked}`;
  const left = timeLeft(run.steps_done, run.steps_total, run.steps_per_second);
  return `${amount}. About ${duration(left ?? 0)} left.${walked}`;
}

function outcome(r: RunSummary): string {
  if (isActive(r.state)) return "Training now";
  const walks = r.first_walk_steps !== null ? "learned to walk" : "no walking test passed";
  return `${TITLES[r.state]}, ${millions(r.steps_done)} steps, ${walks}`;
}

/** 2026-12-23_004345_walk_s1 becomes "23 Dec, 00:43". */
function runName(id: string): string {
  const m = /^(\d{4})-(\d\d)-(\d\d)_(\d\d)(\d\d)/.exec(id);
  if (!m) return id;
  const date = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  return `${date.toLocaleDateString("en-GB", { day: "numeric", month: "short" })}, ${m[4]}:${m[5]}`;
}

interface SliderProps {
  plain: string;
  help: string;
  technical: string;
  min: number;
  max: number;
  step: number;
  default: number;
  unit: string;
  value: number;
  onChange: (value: number) => void;
}

function Slider({ plain, help, technical, min, max, step, unit, value, onChange }: SliderProps) {
  return (
    <label className="slider">
      <span>
        <dfn title={technical}>{plain}</dfn>
        <output>
          {value}
          {unit}
        </output>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ "--fill": `${((value - min) / (max - min)) * 100}%` } as React.CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <small>{help}</small>
    </label>
  );
}
