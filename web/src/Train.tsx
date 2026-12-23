/** The Train screen: set up a run, watch it learn, and look back at earlier ones. */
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
  type Test,
  type Task,
  type Way,
} from "./api";
import { advice } from "./advice";
import { SensorTicks } from "./Sensors";
import { Chart } from "./Chart";
import { duration, millions, minutesAt, nearest, timeLeft } from "./chart-maths";
import type { Editor } from "./designs";
import { Icon } from "./icons";
import { happened, useStatus, watch } from "./store";
import { TrainingParts, useParts } from "./TrainingParts";
import { Button, Choice, complain, IconButton, Menu, MenuItem, More, Notice, say, Section, Select, Slider, sure, Switch, Term } from "./ui";

interface Props {
  machine: Machine;
  machines: Machine[];
  setup: Setup | null;
  item: string | null; // "runs", "flag", a run, or on:<name of an instinct>
}

export function Train({ machine, machines, setup, item }: Props) {
  const on = item?.startsWith("on:") ? item.slice(3) : "";
  if (item === "runs") return <Runs machine={machine} />;
  if (item && !on && item !== "flag") return <RunPanel key={item} id={item} machines={machines} setup={setup} />;
  return <NewRun key={`${machine.id} ${item}`} machine={machine} setup={setup} on={on} toFlag={item === "flag"} />;
}

/** What each kind of machine calls itself and its test. */
const WORDS = {
  legs: { one: "dog", verb: "walk", test: "walking" },
  wheels: { one: "rover", verb: "drive", test: "driving" },
  rotors: { one: "drone", verb: "fly", test: "flying" },
};

const Parts = ({ at }: { at: "new" | "runs" }) => (
  <Choice
    hideName
    name="Part of this screen"
    options={[["New training", "new"], ["Runs", "runs"]] as const}
    value={at}
    onChange={(to) => (location.hash = to === "runs" ? "train/runs" : "train")}
  />
);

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
const FRESH = { task: "steer" as Task, goals: {} as Record<string, number>, steps: 30, inWorld: false, more: PLAIN };

/** Finding the way to a flag starts from a brain that can already move, if there is one. That takes minutes instead of hours. */
const flagDraft = (machine: Machine): typeof FRESH => ({
  ...FRESH,
  task: "flag",
  steps: machine.pretrained ? 15 : 30,
  more: { ...PLAIN, start_from: machine.pretrained ? "walker" : "" },
});

/** What you were setting up, for each machine. It is still there when you come back to this screen. */
const drafts = new Map<string, typeof FRESH>();

function NewRun({ machine, setup, on, toFlag }: { machine: Machine; setup: Setup | null; on: string; toFlag: boolean }) {
  const words = WORDS[machine.kind];
  const [draft, setDraft] = useState(() => {
    const kept = drafts.get(machine.id) ?? FRESH;
    if (toFlag && kept.task !== "flag") return flagDraft(machine);
    return on ? { ...kept, more: { ...kept.more, start_from: "", instinct: on } } : kept;
  });
  const change = (part: Partial<typeof FRESH>) => {
    const next = { ...draft, ...part };
    drafts.set(machine.id, next);
    setDraft(next);
  };
  const { task, goals, steps, inWorld, more } = draft;
  const fresh = task === "flag" ? flagDraft(machine) : FRESH;
  const set = (part: Partial<typeof PLAIN>) => change({ more: { ...more, ...part } });
  const editor = usePolled<Editor>(`editor?for=${machine.id}`, 60, () => false);
  const brains = usePolled<BrainChoice[]>(`brains?for=${machine.id}`, 60, () => false);
  const runs = usePolled<RunSummary[]>("runs", 5, () => true);
  // Every question wakes the graphics card, so ask when you come back to the window and while something is wrong
  const computer = usePolled<{ problems: string[]; can_train: boolean }>("computer", 5, (c) => c.can_train && c.problems.length > 0);
  useEffect(() => {
    addEventListener("focus", computer.refresh);
    return () => removeEventListener("focus", computer.refresh);
  }, []);
  const scene = useStatus((s) => s.scene);
  const [way, setWay] = useState<Way | null>(null);
  useEffect(() => {
    if (task === "flag") ask<Way>("way").then(setWay, complain);
  }, [task, scene, machine.id]);
  const parts = useParts();
  const [starting, setStarting] = useState(false);

  const designs = (brains.value ?? []).filter((b) => b.made === "blocks" || b.made === "code").map((b) => b.label!);
  const active = runs.value?.find((r) => isActive(r.state));
  const earlier = (runs.value ?? []).filter((r) => r.robot === machine.id && r.can_build_on);
  const measured = runs.value?.find((r) => !r.example && r.steps_per_second)?.steps_per_second ?? null;
  const minutes = 1 + timeLeft(0, steps * 1e6, measured ?? 55_000)!;
  const changed = JSON.stringify(draft) !== JSON.stringify(fresh);
  const cannot = computer.value?.can_train === false;
  const ready = !parts || parts.state === "there";

  const start = async () => {
    setStarting(true);
    try {
      const world = inWorld || task === "flag" ? (await ask<{ now: object }>("worlds")).now : {};
      const name = task === "flag" ? "flag" : more.injury ? "injured" : more.instinct ? "hybrid" : words.verb;
      const { id } = await ask<{ id: string }>("runs", { ...more, task, name, world, goals, robot: machine.id, steps: steps * 1e6 });
      location.hash = `train/${encodeURIComponent(id)}`;
    } catch (e) {
      complain(e);
      setStarting(false);
    }
  };

  return (
    <div className="panel scrolls">
      <header>
        <h2>Train your own {words.one}</h2>
        <p className="soft">
          4,096 copies practise at once and{" "}
          <Term means="Reinforcement learning: PPO on a sum of weighted reward terms">earn points</Term> for doing what you ask. You
          choose what earns points.
        </p>
      </header>
      <Parts at="new" />
      <Choice
        name="What should it learn?"
        options={[["Go where I steer", "steer"], ["Reach the flag", "flag"]] as const}
        value={task}
        onChange={(to) => change(to === "flag" ? flagDraft(machine) : FRESH)}
      />
      {task === "flag" && <Course machine={machine} way={way} />}
      {cannot && (
        <Notice kind="warn">
          <p>
            This computer has no NVIDIA graphics card, which this kind of training needs. A brain you built can still{" "}
            <a href="#build">practise on Build</a>, and you can <a href="#train/example-walk">look through a finished run</a>.
          </p>
        </Notice>
      )}
      {setup?.goals.filter((g) => g.task === "" || g.task === task).map((g) => (
        <Slider
          key={g.name}
          {...g}
          value={goals[g.name] ?? g.default}
          onChange={(v) => {
            const { [g.name]: _, ...rest } = goals;
            change({ goals: v === g.default ? rest : { ...rest, [g.name]: v } });
          }}
        />
      ))}
      <Slider
        plain="Practice"
        help={
          task === "flag"
            ? "More practice makes it faster and more reliable. In our tests, the dog reached the flag every time after about 10 million, from the pre-trained brain or from nothing."
            : "More practice usually means steadier movement. In our tests, the dog first walked after about 12 million."
        }
        technical="Total environment steps, summed over all parallel robots"
        min={5}
        max={100}
        step={5}
        default={fresh.steps}
        unit=" million steps"
        value={steps}
        onChange={(v) => change({ steps: v })}
      />
      <More title="More ways to train" open={!!on || JSON.stringify(more) !== JSON.stringify(fresh.more)}>
        <Select
          label="Start from"
          value={more.start_from}
          options={[
            { value: "", label: "Nothing, a new brain" },
            ...(task === "flag" && machine.pretrained ? [{ value: "walker", label: "The pre-trained brain", note: `can already ${words.verb}` }] : []),
            ...earlier.map((r) => ({ value: r.id, label: runName(r.id), note: kindOf(r) })),
          ]}
          onChange={(start_from) => change({ more: { ...PLAIN, injury: more.injury, start_from } })}
        />
        {more.start_from ? (
          <p className="small soft">
            {task === "flag"
              ? "It keeps what that brain can do, and learns to find its way on top of it."
              : "It keeps the brain and senses it already has, and practises more with the settings here."}
          </p>
        ) : (
          <>
            <Select
              label="Instinct"
              value={more.instinct}
              options={[{ value: "", label: "None, learn everything" }, ...designs.map((d) => ({ value: d, label: d }))]}
              onChange={(instinct) => set({ instinct })}
            />
            <p className="small soft">
              An instinct is a brain you built. The{" "}
              <Term means="A residual policy: action = instinct + scale × network output">network learns to correct it</Term> instead of
              starting from nothing. That is a hybrid.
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
                unit="×"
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
            <SensorTicks all={Object.keys(editor.value?.sensors ?? {})} used={more.sensors} onChange={(sensors) => set({ sensors })} />
            <Switch
              label="Only senses a real robot has"
              help="Leaves out exact speed, which real robots can't feel. Choose this if the brain should go to one."
              checked={more.real_senses}
              onChange={(real_senses) => set({ real_senses })}
            />
          </>
        )}
        {!!machine.limbs.length && (
          <Select
            label="Injury"
            value={more.injury}
            options={[
              { value: "", label: "None" },
              { value: "any", label: "A different limb each" },
              ...machine.limbs.map((l) => ({ value: l, label: `Limp ${l}` })),
            ]}
            onChange={(injury) => set({ injury })}
          />
        )}
        {task === "steer" && (
          <Switch
            label="Practise in the world on show"
            help="Uses the obstacles from the World screen. This makes practice slower."
            checked={inWorld}
            onChange={(v) => change({ inWorld: v })}
          />
        )}
      </More>
      <footer className="foot">
        {ready && !cannot && computer.value?.problems.map((p) => (
          <Notice key={p} kind="warn">
            {p}
          </Notice>
        ))}
        {active ? (
          <div className="split-row">
            <p>Something is training already.</p>
            <a className="button primary" href={`#train/${encodeURIComponent(active.id)}`}>
              Watch it learn
            </a>
          </div>
        ) : cannot ? null : !ready ? (
          <TrainingParts parts={parts} />
        ) : (
          <>
            <div className="split-row">
              <Button className="primary grow" disabled={starting || !setup || (task === "flag" && !way?.flag)} onClick={() => void start()}>
                {starting ? "Starting" : "Start training"}
              </Button>
              {changed && (
                <Button kind="plain" onClick={() => change(fresh)}>
                  Reset
                </Button>
              )}
            </div>
            <p className="small soft">
              Takes about {duration(minutes)}
              {measured ? ", going by your earlier runs." : " on a laptop with an RTX 4050."}
            </p>
          </>
        )}
      </footer>
    </div>
  );
}

/** The flag it should reach, and what earns and costs points. */
function Course({ machine, way }: { machine: Machine; way: Way | null }) {
  const use = () =>
    ask<{ presets: Record<string, object> }>("worlds")
      .then((w) => ask("world", w.presets.flag!))
      .catch(complain);
  if (!way) return null;
  if (!way.flag)
    return (
      <Notice>
        <p>There is no flag yet. Place one among your own obstacles, or take the course that is ready.</p>
        <div className="actions">
          <a className="button primary" href="#world">
            Place a flag
          </a>
          <Button onClick={() => void use()}>Use the ready course</Button>
        </div>
      </Notice>
    );
  return (
    <>
      <p className="soft">
        The flag is {Math.hypot(...way.flag).toFixed(1)} m away, and the shortest way there is {way.length.toFixed(1)} m.{" "}
        <a href="#world">Change the course</a>
      </p>
      {!way.reachable && (
        <Notice kind="warn">{machine.name} can&apos;t get there without climbing over something too high for it. It will probably never succeed.</Notice>
      )}
      <ul className="scoring">
        <li className="plus">Getting closer, the shortest way round</li>
        <li className="plus">Reaching the flag, and more the sooner it does</li>
        <li className="minus">Falling, or crashing into the ground</li>
        <li className="minus">Not being there after {way.seconds.toFixed(0)} seconds</li>
        <li className="minus">Every second it takes</li>
      </ul>
    </>
  );
}

function Runs({ machine }: { machine: Machine }) {
  const runs = usePolled<RunSummary[]>("runs", 5, () => true);
  const mine = (runs.value ?? []).filter((r) => r.robot === machine.id);
  const others = (runs.value?.length ?? 0) - mine.length;
  return (
    <div className="panel scrolls">
      <header>
        <h2>Training runs</h2>
        <p className="soft">Open one to see how it learned, and to watch the brains it saved on the way.</p>
      </header>
      <Parts at="runs" />
      <Notice kind="bad">{runs.error}</Notice>
      {runs.value && !mine.length && <p className="soft">Nothing has been trained for {machine.name} yet.</p>}
      <div className="rows">
        {mine.map((r) => (
          <a key={r.id} href={`#train/${encodeURIComponent(r.id)}`}>
            <Mark run={r} />
            <span className="main">
              <b>{runName(r.id)}</b>
              <small>{[kindOf(r), outcome(r)].filter(Boolean).join(". ")}</small>
            </span>
            <Icon name="chevron_right" size={16} />
          </a>
        ))}
      </div>
      {others > 0 && (
        <p className="small soft">
          {others} more {others > 1 ? "belong" : "belongs"} to other machines. Choose the machine at the top to see them.
        </p>
      )}
    </div>
  );
}

const Mark = ({ run: r }: { run: RunSummary }) => {
  const passed = r.first_walk_steps !== null;
  const icon = isActive(r.state) ? "record-filled" : passed ? "checkmark_circle-filled" : r.state === "done" ? "circle" : "warning";
  return (
    <span className={isActive(r.state) ? "mark live" : passed ? "mark good" : "mark"}>
      <Icon name={icon} />
    </span>
  );
};

function RunPanel({ id, machines, setup }: { id: string; machines: Machine[]; setup: Setup | null }) {
  const { value: run, error, refresh } = usePolled<Run>(
    `runs/${encodeURIComponent(id)}`,
    2,
    (r) => isActive(r.state) || r.tests.length < r.checkpoints.length,
  );
  const watching = useStatus((s) => s.brain?.id ?? "");
  const [follow, setFollow] = useState(true);
  const newest = run?.newest ?? null;
  useEffect(() => {
    if (follow && newest !== null) watch(`${id}/${newest}`);
  }, [follow, newest, id]);
  useEffect(() => {
    if (run) happened("run opened");
  }, [run]);

  const back = <IconButton icon="arrow_left" label="All runs" onClick={() => (location.hash = "train/runs")} />;
  if (!run)
    return (
      <div className="panel">
        <header className="back">
          {back}
          <span className="soft">{error ? "" : "Opening the run"}</span>
        </header>
        <Notice kind="bad">{error}</Notice>
      </div>
    );

  const words = WORDS[machines.find((m) => m.id === run.robot)?.kind ?? "legs"];
  const act = (action: "pause" | "continue") => ask(`runs/${encodeURIComponent(id)}/${action}`, {}).then(refresh, complain);
  const pick = (steps: number) => {
    // The run that comes with the app holds only a few of its brains
    const nearby = run.checkpoints[nearest(run.checkpoints.map((x) => ({ x })), steps)];
    if (nearby === undefined) return;
    setFollow(nearby === newest);
    watch(`${id}/${nearby}`);
  };
  const remove = async () => {
    const yes = await sure({
      title: "Delete this run?",
      body: "Its saved brains, measurements and settings are removed from your computer for good.",
      action: "Delete",
      danger: true,
    });
    if (!yes) return;
    if (watching.startsWith(`${id}/`)) watch("walker");
    ask(`runs/${encodeURIComponent(id)}`, undefined, "DELETE").then(() => {
      location.hash = "train/runs";
      say("Deleted the run.");
    }, complain);
  };
  const onward = () => {
    drafts.set(run.robot, { ...FRESH, task: run.task, more: { ...PLAIN, start_from: id } });
    location.hash = run.task === "flag" ? "train/flag" : "train";
  };
  const watched = watching.startsWith(`${id}/`) ? Number(watching.split("/")[1]) : undefined;
  const scores = run.progress.filter((p) => p.score !== null);
  const top = Math.max(20, ...scores.map((p) => p.score!)) * 1.05;
  const bottom = Math.max(-top, Math.min(0, ...scores.map((p) => p.score! * 1.05)));
  const changes = setup?.goals.filter((g) => run.goals[g.name] !== g.default) ?? [];
  const toFlag = run.task === "flag";
  const live = isActive(run.state);
  const left = timeLeft(run.steps_done, run.steps_total, run.steps_per_second);

  return (
    <div className="panel scrolls">
      <header className="back">
        {back}
        <span className="soft grow">{runName(run.id)}</span>
        <Menu button={{ icon: "more_horizontal", label: "More for this run" }}>
          <MenuItem icon="beaker" onClick={() => (location.hash = `lab/${encodeURIComponent(id)}`)}>
            Open in the Lab
          </MenuItem>
          {run.can_build_on && (
            <MenuItem icon="brain_circuit" onClick={onward}>
              Train it further
            </MenuItem>
          )}
          {!run.example && !live && (
            <>
              <hr />
              <MenuItem icon="delete" danger onClick={() => void remove()}>
                Delete
              </MenuItem>
            </>
          )}
        </Menu>
      </header>
      <h2>{run.state === "running" || run.example ? `Learning to ${toFlag ? "reach the flag" : words.verb}` : TITLES[run.state]}</h2>
      {run.example && (
        <p className="soft">
          This run was trained on an RTX 4050 laptop before it came with the app. Every number here was measured in that run.
        </p>
      )}
      {live && (
        <div className="working">
          <p role="status">
            {run.progress.length ? `${millions(run.steps_done)} of ${millions(run.steps_total)} steps` : "Setting up thousands of copies"}
            <span className="soft">{run.progress.length ? left !== null && `about ${duration(left)} left` : "about a minute"}</span>
          </p>
          <progress max={run.steps_total} value={run.progress.length ? run.steps_done : undefined} aria-label="Practice done" />
        </div>
      )}
      {run.reason && <Notice kind="warn">{run.reason}</Notice>}
      {!run.example && <Notice>{advice(run)}</Notice>}
      <dl className="facts">
        <div>
          <dt>Practice</dt>
          <dd>{(run.steps_done / 1e6).toFixed(1)}M steps</dd>
        </div>
        <div>
          <dt>Time</dt>
          <dd>{run.minutes < 0.75 ? "under a minute" : `${Math.round(run.minutes)} min`}</dd>
        </div>
        <div>
          <dt>First passed</dt>
          <dd>{run.first_walk_steps !== null ? `at ${(run.first_walk_steps / 1e6).toFixed(1)}M` : live ? "not yet" : "never"}</dd>
        </div>
      </dl>
      {(live || run.can_continue || (!follow && live)) && (
        <div className="actions">
          {live && (
            <Button icon="pause" disabled={run.state !== "running"} onClick={() => void act("pause")}>
              {run.state === "pausing" ? "Saving" : "Pause training"}
            </Button>
          )}
          {run.can_continue && (
            <Button className="primary" icon="play" onClick={() => void act("continue")}>
              Continue training
            </Button>
          )}
          {!follow && live && <Button onClick={() => setFollow(true)}>Watch the newest brain</Button>}
        </div>
      )}
      {toFlag ? <FlagCharts run={run} watched={watched} pick={pick} /> : (
      <Section title={`Can it ${words.verb}?`}>
        <p className="soft">
          Every saved brain takes the same{" "}
          <Term means="walk-flat@1 or move@1: 10 fixed starts, no falls, within 0.15 m/s of the command in at least 9">
            {words.test} test
          </Term>
          . Filled dots passed. Click one to watch that brain.
        </p>
        <Chart
          label={`Speed of ${run.tests.length} saved brains in the test. The list of saved brains has the numbers.`}
          dots
          points={run.tests.map((t) => ({
            x: t.steps,
            y: Math.min(Math.max(t.speed ?? 0, 0), 0.8),
            good: t.passed,
            small: !run.checkpoints.includes(t.steps),
            value: `${(t.speed ?? 0).toFixed(2)} m/s, ${t.passed ? "passed" : "not yet"}`,
            note: `after ${millions(t.steps)} steps`,
          }))}
          xMax={run.steps_total}
          yMin={0}
          yMax={0.8}
          height={168}
          unit="Speed in m/s"
          band={{ from: 0.35, to: 0.65, label: "Right speed" }}
          selected={watched}
          onPick={pick}
        />
        {run.example && (
          <p className="small soft">
            The run saved {run.tests.length} brains. The {run.checkpoints.length} large dots came along, the others left their results.
          </p>
        )}
      </Section>
      )}
      <Section title="Practice score">
        <p className="soft">
          Average points in the last 100 tries. A robot can score well without doing its job, for example by standing still. Engineers
          call that <Term means="Scoring well without doing what was intended">reward hacking</Term>, so the test above is separate.
        </p>
        <Chart
          label={`Practice score, now ${scores.at(-1)?.score?.toFixed(0) ?? "not known yet"}`}
          points={scores.map((p) => ({
            x: p.steps,
            y: Math.max(p.score!, bottom), // a few wild tries at the start would flatten the rest
            value: `${p.score!.toFixed(1)} points`,
            note: `after ${millions(p.steps)} steps, ${duration(p.minutes)}`,
          }))}
          xMax={run.steps_total}
          yMin={bottom}
          yMax={top}
          height={140}
          unit="Points"
        />
      </Section>
      <More title={`Saved brains, ${run.checkpoints.length}`}>
        {!run.checkpoints.length && <p className="soft">The first one appears soon after practice begins.</p>}
        <div className="rows">
          {[...run.checkpoints].reverse().map((steps) => {
            const test = run.tests.find((t) => t.steps === steps);
            const m = minutesAt(run.progress, steps);
            return (
              <button key={steps} type="button" aria-pressed={steps === watched} onClick={() => pick(steps)}>
                <span className={test?.passed ? "mark good" : "mark"}>
                  <Icon name={test?.passed ? "checkmark_circle-filled" : "circle"} />
                </span>
                <span className="main">
                  <b>{millions(steps)} steps</b>
                  <small>
                    {test ? inTest(test) : "Being tested"}
                    {m !== null && `. After ${duration(m)}`}
                  </small>
                </span>
              </button>
            );
          })}
        </div>
      </More>
      <p className="small soft">
        {changes.length
          ? `Changed goals: ${changes.map((g) => `${g.plain.toLowerCase()} ${run.goals[g.name]}${g.unit}`).join(", ")}. `
          : "Standard goals. "}
        {kindOf(run) && `${kindOf(run)}. `}
        {run.real_senses && "It only uses senses a real robot has. "}
        Seed {run.seed}.{!run.example && ` Everything is saved in runs/${run.id}.`}
      </p>
    </div>
  );
}

const inTest = (t: Test) => {
  const fell = `fell in ${t.falls} of ${t.trials}`;
  if (t.speed !== undefined) return `${t.speed.toFixed(2)} m/s, ${fell}`;
  return `Reached it ${t.successes} of ${t.trials} times${t.seconds ? ` in ${t.seconds.toFixed(1)} s` : `, ${fell}`}`;
};

/** How often it gets to the flag, and how fast. */
function FlagCharts({ run, watched, pick }: { run: Run; watched: number | undefined; pick: (steps: number) => void }) {
  const practice = run.progress.filter((p) => p.reached !== null);
  const timed = run.tests.filter((t) => t.seconds);
  const [first, last] = [timed[0], timed.at(-1)];
  const allowed = Math.max(5, ...timed.map((t) => t.seconds!)) * 1.15;
  return (
    <>
      <Section title="Does it reach the flag?">
        <p className="soft">
          Every saved brain gets the same <Term means="reach-flag@1: 10 fixed starts facing any way, and at least 9 must arrive in time">10 tries</Term>.
          Filled dots passed. Click one to watch that brain.
        </p>
        <Chart
          label={`Tries that reached the flag, for ${run.tests.length} saved brains`}
          dots
          points={run.tests.map((t) => ({
            x: t.steps,
            y: (100 * t.successes) / t.trials,
            good: t.passed,
            small: !run.checkpoints.includes(t.steps),
            value: `${t.successes} of ${t.trials} tries${t.seconds ? `, in ${t.seconds.toFixed(1)} s` : ""}`,
            note: `after ${millions(t.steps)} steps`,
          }))}
          xMax={run.steps_total}
          yMin={0}
          yMax={100}
          height={150}
          unit="Reached it, in %"
          selected={watched}
          onPick={pick}
        />
      </Section>
      {timed.length > 1 && (
        <Section title="Does it get faster?">
          <p className="soft">
            {last!.seconds! < first!.seconds! - 0.05
              ? `It took ${first!.seconds!.toFixed(1)} seconds at first, and ${last!.seconds!.toFixed(1)} now.`
              : `It takes ${last!.seconds!.toFixed(1)} seconds.`}{" "}
            This is the average of the tries that got there.
          </p>
          <Chart
            label="Seconds to the flag, for each saved brain"
            points={timed.map((t) => ({ x: t.steps, y: t.seconds!, value: `${t.seconds!.toFixed(1)} s`, note: `after ${millions(t.steps)} steps` }))}
            xMax={run.steps_total}
            yMin={0}
            yMax={allowed}
            height={130}
            unit="Seconds to the flag"
          />
        </Section>
      )}
      {practice.length > 1 && (
        <Section title="In practice">
          <p className="soft">
            The same, for the thousands that practise at once. They also try things out and get shoved, so they fail a little more often.
          </p>
          <Chart
            label={`Share of practice tries that reached the flag, now ${Math.round(100 * practice.at(-1)!.reached!)}%`}
            points={practice.map((p) => ({
              x: p.steps,
              y: 100 * p.reached!,
              value: `${Math.round(100 * p.reached!)}% reached it`,
              note: `after ${millions(p.steps)} steps${p.seconds ? `, in ${p.seconds.toFixed(1)} s` : ""}`,
            }))}
            xMax={run.steps_total}
            yMin={0}
            yMax={100}
            height={130}
            unit="Reached it, in %"
          />
        </Section>
      )}
    </>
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

/** "Hybrid on Trot, with memory" and so on, for telling runs apart. */
function kindOf(r: RunSummary): string {
  const found = [];
  if (r.task === "flag") found.push("to the flag");
  if (r.instinct) found.push(`hybrid on ${r.instinct}`);
  if (r.start_from) found.push(r.start_from === "walker" ? "from the pre-trained brain" : "trained further");
  if (r.injury) found.push(r.injury === "any" ? "limp limbs" : `limp ${r.injury}`);
  if (r.sensors.length) found.push(`with ${r.sensors.join(" and ")}`);
  if (r.rhythm) found.push("with a rhythm");
  if (r.memory) found.push("with memory");
  if (r.obstacles && r.task !== "flag") found.push("among obstacles");
  const text = found.join(", ");
  return text && text[0]!.toUpperCase() + text.slice(1);
}

function outcome(r: RunSummary): string {
  if (isActive(r.state)) return "Training now";
  const steps = `${(r.steps_done / 1e6).toFixed(1)}M steps`;
  const passed = r.first_walk_steps !== null ? `passed at ${(r.first_walk_steps / 1e6).toFixed(1)}M` : "never passed its test";
  return r.state === "done" ? `${steps}, ${passed}` : `${TITLES[r.state]}, ${steps}, ${passed}`;
}
