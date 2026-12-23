import { useEffect, useState } from "react";
import {
  ask,
  isActive,
  runName,
  usePolled,
  type BrainChoice,
  type Machine,
  type Run,
  type RunSummary,
  type Setup,
} from "./api";
import { SensorTicks } from "./Build";
import { TrainingParts, useParts } from "./TrainingParts";
import type { Editor } from "./designs";
import { advice } from "./advice";
import { Chart } from "./Chart";
import { Pick, RealRobot, Slider } from "./ui";
import { duration, millions, minutesAt, timeLeft } from "./chart-maths";

interface Props {
  machine: Machine;
  setup: Setup | null;
  runId: string | null;
  open: (run: string | null) => void;
  kinds: Record<string, Machine["kind"]>; // by machine id
  watching: string | null; // id of the brain in the live view
  watch: (brain: string) => void;
}

export function Train(props: Props) {
  const on = props.runId?.startsWith("on:") ? props.runId.slice(3) : "";
  return props.runId && !on ? (
    <RunPanel key={props.runId} {...props} runId={props.runId} />
  ) : (
    <NewRun key={on} {...props} on={on} />
  );
}

/** What each kind of machine calls itself and its test. */
const WORDS = {
  legs: { one: "dog", title: "Learning to walk", can: "Can it walk?", test: "walking" },
  wheels: { one: "rover", title: "Learning to drive", can: "Can it drive?", test: "driving" },
  rotors: { one: "drone", title: "Learning to fly", can: "Can it fly?", test: "flying" },
};
type Words = (typeof WORDS)[keyof typeof WORDS];

/** Everything besides the sliders. The defaults are the plain way to learn. */
const PLAIN = {
  instinct: "",
  correction: 0.5,
  sensors: [] as string[],
  rhythm: 0,
  memory: 0,
  real_senses: false,
  injury: "",
  start_from: "",
};

function NewRun({ machine, setup, open, on }: Props & { on: string }) {
  const words = WORDS[machine.kind];
  const [more, setMore] = useState({ ...PLAIN, instinct: on });
  const [inWorld, setInWorld] = useState(false);
  const editor = usePolled<Editor>(`editor?for=${machine.id}`, 60, () => false);
  const brains = usePolled<(BrainChoice & { made?: string })[]>(`brains?for=${machine.id}`, 60, () => false);
  const designs = (brains.value ?? []).filter((b) => b.made === "blocks" || b.made === "code").map((b) => b.label!);
  const set = (part: Partial<typeof PLAIN>) => setMore((m) => ({ ...m, ...part }));
  const runs = usePolled<RunSummary[]>("runs", 5, () => true);
  const computer = usePolled<{ problems: string[] }>("computer", 5, () => true);
  const parts = useParts();
  const [goals, setGoals] = useState<Record<string, number>>({});
  const [steps, setSteps] = useState(30);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const active = runs.value?.find((r) => isActive(r.state));
  const measured = runs.value?.find((r) => r.steps_per_second)?.steps_per_second ?? null;
  const minutes = 1 + timeLeft(0, steps * 1e6, measured ?? 55_000)!;
  const changed = Object.keys(goals).length > 0 || steps !== 30 || inWorld || JSON.stringify(more) !== JSON.stringify(PLAIN);
  const mine = (runs.value ?? []).filter((r) => r.robot === machine.id);
  const earlier = (runs.value ?? []).filter((r) => r.robot === machine.id && r.can_build_on);

  const start = async () => {
    setStarting(true);
    setError(null);
    try {
      const world = inWorld ? (await ask<{ now: object }>("worlds")).now : {};
      const name = more.injury ? "injured" : more.instinct ? "hybrid" : { legs: "walk", wheels: "drive", rotors: "fly" }[machine.kind];
      const what = { ...more, name, world, goals, robot: machine.id, steps: steps * 1e6 };
      open((await ask<{ id: string }>("runs", what)).id);
    } catch (e) {
      setError((e as Error).message);
      setStarting(false);
    }
  };

  return (
    <aside className="side" aria-label="Train">
      <h2>Train your own {words.one}</h2>
      <p className="soft">
        4,096 copies of the {words.one} practise at once and{" "}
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
      <details className="more" open={!!on}>
        <summary>More ways to train</summary>
        <Pick
          label="Carry on from"
          value={more.start_from}
          options={[["", "Nothing, start new"], ...earlier.map((r) => [r.id, `${runName(r.id)}${kindOf(r)}`] as const)]}
          onChange={(start_from) => setMore({ ...PLAIN, injury: more.injury, start_from })}
        />
        <p className="soft">
          {more.start_from
            ? "It keeps the brain and senses it already has, and practises more with the settings here."
            : "Pick an earlier one to teach it something new, such as walking with a limp leg."}
        </p>
        {!more.start_from && (
          <>
            <Pick
              label="Instinct"
              value={more.instinct}
              options={[["", "None, learn everything"], ...designs.map((d) => [d, d] as const)]}
              onChange={(instinct) => set({ instinct })}
            />
            <p className="soft">
              An instinct is a brain you built. The{" "}
              <dfn title="A residual policy: action = instinct + scale x network output">network learns to correct it</dfn>{" "}
              instead of starting from nothing. That's a hybrid.
            </p>
            {more.instinct && (
              <Slider
                plain="Freedom to correct"
                help="How much the network may change what the instinct says."
                technical="Residual scale"
                min={0.1}
                max={1.5}
                step={0.1}
                default={0.5}
                unit="x"
                value={more.correction}
                onChange={(correction) => set({ correction })}
              />
            )}
            <Slider
              plain="Rhythm"
              help="A clock it can feel, which helps with regular steps. 0 means none."
              technical="Adds sin and cos of a phase clock to the observation"
              min={0}
              max={5}
              step={0.5}
              default={0}
              unit=" ticks a second"
              value={more.rhythm}
              onChange={(rhythm) => set({ rhythm })}
            />
            <Slider
              plain="Memory"
              help="Past moments it can still feel, 0.02 seconds apart. More memory makes practice slower."
              technical="Stacks past observations: a frame history for the policy and the critic"
              min={0}
              max={10}
              step={1}
              default={0}
              unit=" moments"
              value={more.memory}
              onChange={(memory) => set({ memory })}
            />
            <SensorTicks
              all={Object.keys(editor.value?.sensors ?? {})}
              used={more.sensors}
              onChange={(sensors) => set({ sensors })}
            />
            <label className="tick">
              <input
                type="checkbox"
                checked={more.real_senses}
                onChange={(e) => set({ real_senses: e.target.checked })}
              />
              Only senses a real robot has
            </label>
            <p className="soft">Leaves out exact speed, which real robots can't feel. Choose this if you'll export it to one.</p>
          </>
        )}
        <Pick
          label="Injury"
          value={more.injury}
          options={[["", "None"], ["any", "A different limb each"], ...machine.limbs.map((l) => [l, `Limp ${l}`] as const)]}
          onChange={(injury) => set({ injury })}
        />
        <label className="tick">
          <input type="checkbox" checked={inWorld} onChange={(e) => setInWorld(e.target.checked)} />
          Practise in the world on show
        </label>
        <p className="soft">Uses the obstacles from the World screen. This makes practice slower.</p>
      </details>
      {(!parts || parts.state === "there") && computer.value?.problems.map((p) => (
        <p className="warning" key={p}>
          {p}
        </p>
      ))}
      {error && (
        <p className="warning" role="alert">
          {error}
        </p>
      )}
      {parts && parts.state !== "there" ? (
        <TrainingParts parts={parts} />
      ) : active ? (
        <p className="warning">
          Something is already training.{" "}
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
                setMore(PLAIN);
                setInWorld(false);
              }}
            >
              Reset all
            </button>
          )}
        </div>
      )}
      {(!parts || parts.state === "there") && (
        <p className="soft">
          Takes about {duration(minutes)}
          {measured ? ", going by your earlier runs." : " on a laptop with an RTX 4050."}
        </p>
      )}
      {!!mine.length && (
        <>
          <h3>Trained here</h3>
          <ul className="list">
            {mine.map((r) => (
              <li key={r.id}>
                <button onClick={() => open(r.id)}>
                  <b>{runName(r.id)}</b>
                  <span>
                    {kindOf(r).slice(2)}
                    {kindOf(r) && ". "}
                    {outcome(r)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </aside>
  );
}

function RunPanel({ kinds, setup, runId, open, watching, watch }: Props & { runId: string }) {
  const { value: run, error, refresh } = usePolled<Run>(
    `runs/${encodeURIComponent(runId)}`,
    2,
    (r) => isActive(r.state) || r.tests.length < r.checkpoints.length,
  );
  const words = WORDS[kinds[run?.robot ?? ""] ?? "legs"];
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
        Back
      </button>
      <h2>{run.state === "running" ? words.title : TITLES[run.state]}</h2>
      <p aria-live="polite">{situation(run, words)}</p>
      {run.reason && <p className="warning">{run.reason}</p>}
      {problem && (
        <p className="warning" role="alert">
          {problem}
        </p>
      )}
      {advice(run) && <p className="advice">{advice(run)}</p>}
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
        <a className="button" href={`#lab/${encodeURIComponent(runId)}`}>
          Open in Lab
        </a>
        {newest !== null && !isActive(run.state) && <RealRobot brain={`${runId}/${watched ?? newest}`} />}
      </div>

      <h3>{words.can}</h3>
      <p className="soft">
        Each saved brain takes the same{" "}
        <dfn title="walk-flat@1 or move@1: 10 fixed starts, no falls, within 0.15 m/s of the command in at least 9">
          {words.test} test
        </dfn>
        : move at 0.5 metres a second for 10 seconds, 10 times. Click a dot to watch that brain.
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
        Average points in the last 100 tries. A machine can score well without doing its job, for example by
        staying safely still. Engineers call that{" "}
        <dfn title="Scoring well without doing what was intended">reward hacking</dfn>, and it's why there is a
        separate test.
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
        {kindOf(run) && `This one: ${kindOf(run).slice(2)}. `}
        {run.real_senses && "It only uses senses a real robot has. "}
        Seed {run.seed}. Everything is saved in runs/{run.id}.
      </p>
    </aside>
  );
}

const TITLES: Record<Run["state"], string> = {
  starting: "Getting ready",
  running: "Learning",
  pausing: "Saving",
  paused: "Paused",
  stopped: "Stopped",
  interrupted: "Interrupted",
  failed: "Training failed",
  done: "Training finished",
};

function situation(run: Run, words: Words): string {
  if (isActive(run.state) && !run.progress.length)
    return "Setting up thousands of copies on the graphics card. This takes about a minute.";
  const first = run.first_walk_steps;
  const when = first === null ? null : minutesAt(run.progress, first);
  const walked =
    first === null
      ? run.state === "done" && run.tests.length === run.checkpoints.length
        ? ` It never passed the ${words.test} test.`
        : ""
      : ` It first passed the ${words.test} test after ${duration(when ?? 0)}.`;
  const amount = `${millions(run.steps_done)} of ${millions(run.steps_total)} steps`;
  if (run.state !== "running") return `${amount}, ${duration(run.minutes)} of practice.${walked}`;
  const left = timeLeft(run.steps_done, run.steps_total, run.steps_per_second);
  return `${amount}. About ${duration(left ?? 0)} left.${walked}`;
}

/** ", hybrid on Trot" and so on, for telling runs apart. */
function kindOf(r: RunSummary): string {
  const found = [];
  if (r.instinct) found.push(`hybrid on ${r.instinct}`);
  if (r.start_from) found.push("trained further");
  if (r.injury) found.push(r.injury === "any" ? "limp limbs" : `limp ${r.injury}`);
  if (r.sensors.length) found.push(`with ${r.sensors.join(" and ")}`);
  if (r.memory) found.push("with memory");
  if (r.obstacles) found.push("among obstacles");
  return found.map((f) => `, ${f}`).join("");
}

function outcome(r: RunSummary): string {
  if (isActive(r.state)) return "Training now";
  const walks = r.first_walk_steps !== null ? "passed its test" : "test not passed";
  return `${TITLES[r.state]}, ${millions(r.steps_done)} steps, ${walks}`;
}
