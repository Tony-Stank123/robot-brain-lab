/** The Lab: every setting, every logged number, comparisons and studies. */
import { Fragment, lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { ask, isActive, runName, usePolled, type Machine, type RunSummary } from "./api";
import { Bars, Interval, Lines, type Series } from "./Chart";
import type { Problem } from "./designs";
import { Icon } from "./icons";
import { happened } from "./store";
import { Button, Choice, complain, IconButton, Menu, MenuItem, Notice, say, Section, Select, Term } from "./ui";

const Code = lazy(() => import("./Code"));
const TABS = [["Compare runs", "runs"], ["New run", "new"], ["Rewards", "rewards"], ["Studies", "studies"]] as const;
type Tab = (typeof TABS)[number][1];
type Config = Record<string, unknown>;

interface LabRun {
  id: string;
  config: Config;
  manifest: { commit?: string; packages?: Record<string, string>; gpu?: string };
  steps: number[];
  metrics: Record<string, (number | null)[]>;
}

const pretty = (config: Config) => JSON.stringify(config, null, 2);

/** What you were writing, so that it is still there when you come back. */
const drafts: { settings: string | null; reward: { name: string; text: string } | null; charts: string[]; shown: (string | null)[] } = {
  settings: null,
  reward: null,
  charts: ["Train/mean_reward", "Train/mean_episode_length"],
  shown: [null, null, null, null],
};

export default function Lab({ machine, item }: { machine: Machine; item: string | null }) {
  const tab: Tab = TABS.some(([, id]) => id === item) ? (item as Tab) : "runs";
  const open = (to: string) => (location.hash = `lab/${encodeURIComponent(to)}`);
  return (
    <div className="work lab-work">
      <div className="toolbar">
        <Choice hideName name="Part of the Lab" options={TABS} value={tab} onChange={open} />
      </div>
      {tab === "runs" && (
        <Runs
          key={item}
          first={item && item !== "runs" ? item : null}
          copy={(config) => {
            drafts.settings = pretty(config);
            open("new");
          }}
        />
      )}
      {tab === "new" && <NewRun key={machine.id} machine={machine} />}
      {tab === "rewards" && <Rewards />}
      {tab === "studies" && <Studies />}
    </div>
  );
}

/** Differences only, so that the one setting that matters isn't lost among thirty equal ones. */
function differences(runs: LabRun[]): [string, string[]][] {
  const flat = (x: unknown, path = ""): [string, string][] =>
    x && typeof x === "object" && !Array.isArray(x) && Object.keys(x).length
      ? Object.entries(x).flatMap(([k, v]) => flat(v, path ? `${path}.${k}` : k))
      : [[path, typeof x === "string" ? x : JSON.stringify(x)]];
  const all = runs.map((r) => new Map(flat({ ...r.config, code_version: r.manifest.commit?.slice(0, 7) ?? "?" })));
  const names = [...new Set(all.flatMap((m) => [...m.keys()]))];
  return names
    .map((n): [string, string[]] => [n, all.map((m) => m.get(n) ?? "not set")])
    .filter(([, values]) => new Set(values).size > 1 || (runs.length === 1 && values[0] !== "{}" && values[0] !== ""));
}

const brief = (text: string) => (text.length > 60 ? `${text.slice(0, 57).replaceAll("\n", " ")}…` : text);

function Runs({ first, copy }: { first: string | null; copy: (c: Config) => void }) {
  const runs = usePolled<RunSummary[]>("runs", 5, () => true);
  const [slots, setSlots] = useState<(string | null)[]>(first ? [first, null, null, null] : drafts.shown);
  const [loaded, setLoaded] = useState<Record<string, LabRun>>({});
  const [charts, setCharts] = useState(drafts.charts);
  const [at, setAt] = useState<number | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const chosen = slots.filter((s): s is string => s !== null);
  drafts.shown = slots;
  drafts.charts = charts;

  useEffect(() => {
    if (runs.value?.length && !chosen.length && !first) setSlots([runs.value[0]!.id, null, null, null]);
  }, [runs.value === null]);
  useEffect(() => {
    const load = () => {
      for (const id of chosen)
        if (!loaded[id] || isActive(runs.value?.find((r) => r.id === id)?.state ?? "done"))
          ask<LabRun>(`lab/runs/${encodeURIComponent(id)}`).then(
            (r) => setLoaded((l) => ({ ...l, [id]: r })),
            (e: Error) => setProblem(e.message),
          );
    };
    load();
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, [chosen.join(), runs.value === null]);

  const toggle = (id: string) =>
    setSlots((now) => {
      if (now.includes(id)) return now.map((s) => (s === id ? null : s));
      const free = now.indexOf(null);
      return free < 0 ? now : now.map((s, i) => (i === free ? id : s));
    });
  const ready = chosen.map((id) => loaded[id]).filter((r): r is LabRun => !!r);
  const metrics = useMemo(() => [...new Set(ready.flatMap((r) => Object.keys(r.metrics)))].sort(), [ready.length]);
  const series = (metric: string): Series[] =>
    ready.map((r) => ({
      id: r.id,
      name: `${r.config.name as string}, seed ${r.config.seed as number}`,
      slot: slots.indexOf(r.id),
      points: (r.metrics[metric] ?? []).flatMap((y, i) => (y === null ? [] : [{ x: r.steps[i]!, y }])),
    }));
  const different = differences(ready);
  const unused = metrics.find((m) => !charts.includes(m));

  return (
    <div className="compare">
      <div className="run-list scrolls">
        <p className="soft">Choose up to 4 runs to compare.</p>
        {runs.value?.map((r) => {
          const slot = slots.indexOf(r.id);
          return (
            <div key={r.id} className={slot >= 0 ? "run shown" : "run"}>
              <label>
                <input
                  type="checkbox"
                  className={`box slot${slot}`}
                  checked={slot >= 0}
                  disabled={slot < 0 && chosen.length === 4}
                  onChange={() => toggle(r.id)}
                />
                <span>
                  <b>
                    {r.name}, seed {r.seed}
                  </b>
                  <small>
                    {runName(r.id)}, {r.robot}
                  </small>
                  <small>
                    {(r.steps_done / 1e6).toFixed(1)}M steps,{" "}
                    {r.first_walk_steps === null ? "never passed" : `passed at ${(r.first_walk_steps / 1e6).toFixed(1)}M`}
                  </small>
                </span>
              </label>
              <Menu button={{ icon: "more_horizontal", label: `More for ${runName(r.id)}` }}>
                <MenuItem icon="open" onClick={() => (location.hash = `train/${encodeURIComponent(r.id)}`)}>
                  Open the run
                </MenuItem>
                <MenuItem
                  icon="copy"
                  onClick={() => ask<LabRun>(`lab/runs/${encodeURIComponent(r.id)}`).then((l) => copy(l.config), complain)}
                >
                  Copy its settings to a new run
                </MenuItem>
                <a href={`/api/lab/runs/${encodeURIComponent(r.id)}/training.csv`} download>
                  <Icon name="table" />
                  Save the numbers as CSV
                </a>
              </Menu>
            </div>
          );
        })}
      </div>
      <div className="results scrolls">
        <Notice kind="bad">{problem ?? runs.error}</Notice>
        <div className="chart-grid">
          {charts.map((metric, i) => (
            <section key={i} className="plot">
              <header>
                <Select
                  label="Measure"
                  hideLabel
                  value={metric}
                  empty={metric}
                  options={metrics.map((m) => ({ value: m, label: m.slice(m.indexOf("/") + 1), group: m.slice(0, m.indexOf("/")) }))}
                  onChange={(m) => setCharts(charts.map((c, n) => (n === i ? m : c)))}
                />
                {charts.length > 1 && (
                  <IconButton icon="dismiss" label="Remove this chart" onClick={() => setCharts(charts.filter((_, n) => n !== i))} />
                )}
              </header>
              <Lines series={series(metric)} label={metric} at={at} onAt={setAt} height={250} />
            </section>
          ))}
        </div>
        <Button icon="add" disabled={!unused} onClick={() => unused && setCharts([...charts, unused])}>
          Add a chart
        </Button>
        {!!different.length && (
          <Section title={ready.length > 1 ? "What differs" : "Settings"}>
            <div className="scrolls">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Setting</th>
                    {ready.map((r) => (
                      <th scope="col" key={r.id}>
                        <i className={`swatch slot${slots.indexOf(r.id)}`} />
                        {runName(r.id)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {different.map(([name, values]) => (
                    <tr key={name}>
                      <th scope="row">{name}</th>
                      {values.map((v, i) => (
                        <td key={i} data-tip={v.length > 60 ? v.slice(0, 400) : undefined}>
                          {brief(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>
        )}
      </div>
    </div>
  );
}

function NewRun({ machine }: { machine: Machine }) {
  const known = usePolled<{ defaults: Config; expert: Record<string, unknown> }>(`lab/parameters?for=${machine.id}`, 60, () => false);
  const [text, setText] = useState(drafts.settings);
  const [search, setSearch] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const change = (next: string) => {
    drafts.settings = next;
    setText(next);
  };
  useEffect(() => {
    if (text === null && known.value) change(pretty(known.value.defaults));
  }, [text, known.value]);
  const read = (): Config | null => {
    try {
      setProblem(null);
      return JSON.parse(text ?? "") as Config;
    } catch (e) {
      setProblem(`This isn't valid JSON: ${(e as Error).message}`);
      return null;
    }
  };
  const start = () => {
    const config = read();
    if (!config) return;
    setBusy(true);
    ask<{ id: string }>("lab/runs", config)
      .then(
        (r) => (location.hash = `train/${encodeURIComponent(r.id)}`),
        (e: Error) => setProblem(e.message),
      )
      .finally(() => setBusy(false));
  };
  const words = search.toLowerCase().split(/\s+/).filter(Boolean);
  const found = Object.entries(known.value?.expert ?? {}).filter(([k]) => words.every((w) => k.toLowerCase().includes(w)));

  return (
    <div className="two">
      <div className="editor-side">
        <div className="toolbar second">
          <h3>Settings of the new run</h3>
          <span className="grow" />
          {known.value && (
            <Button kind="plain" icon="arrow_reset" onClick={() => change(pretty(known.value!.defaults))}>
              Standard settings
            </Button>
          )}
          <Button className="primary" icon="play" disabled={busy || text === null} onClick={start}>
            {busy ? "Checking" : "Start training"}
          </Button>
        </div>
        <Notice kind="bad">{problem ?? known.error}</Notice>
        <div className="well fills">
          {text === null ? (
            <p className="soft waiting" role="status">
              Reading the settings. The first time takes about 15 seconds.
            </p>
          ) : (
            <Suspense>
              <Code label="Settings of the new run" text={text} onChange={change} language="json" />
            </Suspense>
          )}
        </div>
      </div>
      <div className="help-side scrolls">
        <Section title="Numbers inside the task and the method">
          <p className="soft">
            Choose one to add it to <code>expert</code>. Physics isn't here, because practice must match what you watch and test.
            Sensors, rewards, worlds and instincts go in by name, such as <code>"rewards": ["stay level"]</code>.
          </p>
          <label className="search">
            <Icon name="search" />
            <input className="input" aria-label="Search the settings" placeholder="Search, such as weight or gamma" value={search} onChange={(e) => setSearch(e.target.value)} />
          </label>
          <div className="parameters">
            {found.slice(0, 150).map(([path, value]) => (
              <button
                key={path}
                type="button"
                data-tip="Add it to the settings"
                onClick={() => {
                  const config = read();
                  if (config) change(pretty({ ...config, expert: { ...(config.expert as Config), [path]: value } }));
                }}
              >
                <span>
                  {path.split(/(?<=[._])/).map((part, i) => (
                    <Fragment key={i}>
                      {part}
                      <wbr />
                    </Fragment>
                  ))}
                </span>
                <span className="soft">{JSON.stringify(value)?.replaceAll(",", ", ")}</span>
              </button>
            ))}
          </div>
          {found.length > 150 && <p className="small soft">{found.length - 150} more. Search to narrow them down.</p>}
          {known.value && !found.length && <p className="soft">No setting has that name.</p>}
        </Section>
      </div>
    </div>
  );
}

interface Verdict {
  problem?: Problem | null;
  rows?: { label: string; points: number; speed: number; fell: boolean }[];
  good?: boolean;
  best_other?: string;
}

function Rewards() {
  const names = usePolled<string[]>("lab/rewards", 60, () => false);
  const [now, setNow] = useState(drafts.reward);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState<"" | "save" | "judge">("");
  const [verdict, setVerdict] = useState<(Verdict & { of: string }) | null>(null);
  const change = (next: { name: string; text: string }) => {
    drafts.reward = next;
    setNow(next);
  };
  const load = useCallback(
    (name: string) =>
      ask<{ text: string }>(`lab/rewards/${encodeURIComponent(name)}`).then(
        (r) => (change({ name, text: r.text }), setProblem(null), setVerdict(null)),
        (e: Error) => setProblem(e.message),
      ),
    [],
  );
  useEffect(() => {
    if (!now && names.value?.length) void load(names.value.includes("stay level") ? "stay level" : names.value[0]!);
  }, [names.value]);

  const judge = async () => {
    setBusy("judge");
    try {
      const found = await ask<Verdict>("lab/judge", now!);
      setProblem(found.problem?.message ?? null);
      setVerdict(found.rows ? { ...found, of: now!.text } : null);
      if (found.rows) happened("judged", found.good);
    } catch (e) {
      setProblem((e as Error).message);
    }
    setBusy("");
  };
  const keep = async () => {
    setBusy("save");
    try {
      const name = now!.name.trim();
      const answer = await ask<{ problem: Problem | null }>(`lab/rewards/${encodeURIComponent(name)}`, { text: now!.text }, "PUT");
      setProblem(answer.problem?.message ?? null);
      if (!answer.problem) say(`Saved. Add it to a run with "rewards": ["${name}"].`);
      names.refresh();
    } catch (e) {
      setProblem((e as Error).message);
    }
    setBusy("");
  };

  return (
    <div className="two">
      <div className="editor-side">
        <div className="toolbar second">
          <Menu button={{ icon: "folder_open", label: "Open a reward", text: "Open" }}>
            {names.value?.map((n) => (
              <MenuItem key={n} icon="code" onClick={() => void load(n)}>
                {n}
              </MenuItem>
            ))}
          </Menu>
          <input
            className="input name"
            aria-label="Name of this reward"
            placeholder="Name this reward"
            value={now?.name ?? ""}
            maxLength={40}
            onChange={(e) => change({ name: e.target.value, text: now?.text ?? "" })}
          />
          <span className="grow" />
          <Button icon="save" disabled={!!busy || !now?.name.trim()} onClick={() => void keep()}>
            {busy === "save" ? "Checking" : "Check and save"}
          </Button>
          <Button className="primary" icon="trophy" disabled={!!busy || !now?.text} onClick={() => void judge()}>
            {busy === "judge" ? "Trying it out" : "What would this teach?"}
          </Button>
        </div>
        <Notice kind="bad">{problem}</Notice>
        <div className="well fills">
          <Suspense>
            <Code label="Your reward in Python" text={now?.text ?? ""} onChange={(text) => change({ name: now?.name ?? "", text })} />
          </Suspense>
        </div>
      </div>
      <div className="help-side scrolls">
        {verdict?.rows ? (
          <Section title="What this would teach">
            <p role="status" className="verdict">
              <Icon name={verdict.good ? "checkmark_circle-filled" : "warning"} />
              <span className={verdict.good ? "good" : "warn"}>
                {verdict.good
                  ? "Doing what you ask earns the most, so this could teach it."
                  : `"${verdict.best_other}" earns as much or more. A robot would learn that instead.`}
              </span>
            </p>
            <Bars
              label="Points a second for each behaviour"
              rows={verdict.rows.map((r, i) => ({
                label: r.label,
                value: r.points,
                note: r.fell ? "fell over" : `moved at ${r.speed.toFixed(2)} m/s`,
                kind: i === 0 ? "mine" : r.label === verdict.best_other && !verdict.good ? "wrong" : "other",
              }))}
            />
            <p className="small soft">
              Points a second, from 6 simulated seconds each. The order was 0.5 m/s ahead.
              {verdict.of !== now?.text && " You changed the reward since then, so ask again."}
            </p>
          </Section>
        ) : (
          <Section title="Points of your own">
            <div className="reading soft">
              <p>
                A reward says how many points a moment is worth. <code>give</code> gets the state of every robot at once, and returns
                one number for each.
              </p>
              <p>
                Before you spend an hour on training, ask what it would teach. The app shows it five behaviours, from doing the job to
                standing still, and compares what each one earns.
              </p>
              <p>
                When it holds up, save it and add it to a run with <code>"rewards": ["{now?.name || "name"}"]</code>.
              </p>
            </div>
          </Section>
        )}
      </div>
    </div>
  );
}

interface Cell {
  seeds: number;
  never: number;
  mean?: number;
  low?: number | null;
  high?: number | null;
}
interface Study {
  name: string;
  methods: string[];
  seeds: number[];
  finished: number;
  total: number;
  rows: {
    measure: string;
    words: string;
    less_is_better: boolean;
    methods: Record<string, Cell>;
    pairs: { first: string; second: string; clearly_better: string | null }[];
  }[];
}

const number = (x: number) => (Math.abs(x) >= 1e5 ? `${(x / 1e6).toFixed(1)}M` : Math.abs(x) < 100 ? x.toFixed(2) : x.toFixed(0));

function Studies() {
  const studies = usePolled<Study[]>("lab/studies", 10, () => true);
  return (
    <div className="studies scrolls">
      <p className="soft lead">
        A study trains several methods with the same seeds and tests them all alike. Describe one in a file, then run{" "}
        <code>robotlab study configs/instinct-study.toml</code>. Results appear here as they come in.
      </p>
      <Notice kind="bad">{studies.error}</Notice>
      {studies.value?.length === 0 && <p>No study has been started yet.</p>}
      {studies.value?.map((s) => (
        <section key={s.name} className="section">
          <h2>{s.name[0]!.toUpperCase() + s.name.slice(1)}</h2>
          <p className="soft">
            {s.finished === s.total ? `${s.total} trained brains` : `${s.finished} of ${s.total} brains finished`}, {s.seeds.length}{" "}
            seeds for each method. A dot is the mean, and the line is its{" "}
            <Term means="If the study were repeated many times, about 95 in 100 such ranges would contain the true mean">
              95% confidence interval
            </Term>
            .
          </p>
          <div className="measures">
            {s.rows.map((r) => (
              <Measure key={r.measure} row={r} methods={s.methods} />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}

/** One measure of a study: every method with its range, on one scale. */
function Measure({ row: r, methods }: { row: Study["rows"][number]; methods: string[] }) {
  const cells = methods.map((m) => r.methods[m]);
  const ends = cells.flatMap((c) => [c?.mean, c?.low, c?.high]).filter((x): x is number => x != null);
  const [low, high] = [Math.min(0, ...ends), Math.max(...ends, 1e-9)];
  const better = [...new Set(r.pairs.map((p) => p.clearly_better).filter(Boolean))];
  return (
    <table className="measure">
      <caption>
        <b>{r.words}</b>
        <small>{r.less_is_better ? "Less is better" : "More is better"}</small>
      </caption>
      <tbody>
        {methods.map((m, i) => {
          const c = cells[i];
          return (
            <tr key={m}>
              <th scope="row">{m}</th>
              <td className="range">{c?.mean !== undefined && <Interval mean={c.mean} from={c.low} to={c.high} low={low} high={high} />}</td>
              <td>
                {!c || (c.mean === undefined && r.measure === "work_per_metre") ? "n/a" : c.mean === undefined ? "never" : number(c.mean)}
                {!!c?.never && c.mean !== undefined && (
                  <small>
                    never in {c.never} of {c.seeds}
                  </small>
                )}
              </td>
              <td className="soft">{c?.low != null && c.high !== c.low && `${number(c.low)} to ${number(c.high!)}`}</td>
            </tr>
          );
        })}
      </tbody>
      <tfoot>
        <tr>
          <td colSpan={4}>
            {!r.pairs.length ? "Too few brains to compare" : better.length ? `Clearly better, seed by seed: ${better.join(", ")}` : "No clear difference"}
          </td>
        </tr>
      </tfoot>
    </table>
  );
}
