/** Lab Mode: every setting, every logged number, comparisons and studies. */
import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { ask, isActive, runName, usePolled, type Machine, type RunSummary } from "./api";
import { Lines, type Series } from "./Lines";
import { Pick, Warning } from "./ui";

const Code = lazy(() => import("./Code"));
const TABS = { runs: "Compare runs", new: "New run", rewards: "Rewards", studies: "Studies" };
type Tab = keyof typeof TABS;
type Config = Record<string, unknown>;

interface LabRun {
  id: string;
  config: Config;
  manifest: { commit?: string; packages?: Record<string, string>; gpu?: string };
  steps: number[];
  metrics: Record<string, (number | null)[]>;
}

interface Props {
  machine: Machine;
  item: string | null; // a tab, or a run to look at
  open: (item: string) => void;
  openRun: (run: string) => void;
}

export function Lab({ machine, item, open, openRun }: Props) {
  const tab: Tab = item && item in TABS ? (item as Tab) : "runs";
  const [settings, setSettings] = useState<string | null>(null); // JSON for a new run
  return (
    <aside className="side wide" aria-label="Lab">
      <h2>Lab</h2>
      <nav className="chips" aria-label="Parts of the Lab">
        {Object.entries(TABS).map(([id, label]) => (
          <button key={id} aria-pressed={tab === id} onClick={() => open(id)}>
            {label}
          </button>
        ))}
      </nav>
      {tab === "runs" && (
        <Runs
          first={item && !(item in TABS) ? item : null}
          openRun={openRun}
          copy={(config) => {
            setSettings(JSON.stringify(config, null, 2));
            open("new");
          }}
        />
      )}
      {tab === "new" && (
        <NewRun key={machine.id} machine={machine} text={settings} change={setSettings} openRun={openRun} />
      )}
      {tab === "rewards" && <Rewards />}
      {tab === "studies" && <Studies />}
    </aside>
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
    .filter(([, values]) => new Set(values).size > 1 || (runs.length === 1 && values[0] !== "{}"));
}

const brief = (text: string) => (text.length > 60 ? `${text.slice(0, 57).replaceAll("\n", " ")}...` : text);

function Runs({ first, openRun, copy }: { first: string | null; openRun: (r: string) => void; copy: (c: Config) => void }) {
  const runs = usePolled<RunSummary[]>("runs", 5, () => true);
  const [slots, setSlots] = useState<(string | null)[]>([first, null, null, null]);
  const [loaded, setLoaded] = useState<Record<string, LabRun>>({});
  const [metric, setMetric] = useState("Train/mean_reward");
  const [problem, setProblem] = useState<string | null>(null);
  const chosen = slots.filter((s): s is string => s !== null);

  useEffect(() => {
    if (runs.value?.length && !chosen.length && !first) setSlots([runs.value[0]!.id, null, null, null]);
  }, [runs.value]);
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
  const series: Series[] = ready.map((r) => ({
    id: r.id,
    name: `${r.config.name as string}, seed ${r.config.seed as number}, ${runName(r.id)}`,
    slot: slots.indexOf(r.id),
    points: (r.metrics[metric] ?? []).flatMap((y, i) => (y === null ? [] : [{ x: r.steps[i]!, y }])),
  }));
  const different = differences(ready);

  if (runs.value && !runs.value.length)
    return <p>Nothing has been trained yet. Start in New run, or on the Train screen.</p>;
  return (
    <>
      <Warning>{problem ?? runs.error}</Warning>
      <Pick label="Measure" value={metric} options={metrics.map((m) => [m, m] as const)} onChange={setMetric} />
      <Lines series={series} label={metric} />
      <h3>Runs</h3>
      <p className="soft">Choose up to 4.</p>
      <div className="scroll runs">
        <table>
          <thead>
            <tr>
              <th scope="col">Show</th>
              <th scope="col">Run</th>
              <th scope="col">Machine</th>
              <th scope="col">Steps</th>
              <th scope="col">First passed</th>
              <th scope="col">Last value</th>
              <th scope="col">
                <span className="hidden">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {runs.value?.map((r) => {
              const slot = slots.indexOf(r.id);
              const last = series.find((s) => s.id === r.id)?.points.at(-1)?.y;
              return (
                <tr key={r.id}>
                  <td>
                    <label className="legend">
                      <input
                        type="checkbox"
                        checked={slot >= 0}
                        disabled={slot < 0 && chosen.length === 4}
                        aria-label={`Show ${r.id}`}
                        onChange={() => toggle(r.id)}
                      />
                      {slot >= 0 && <i className={`slot${slot}`} />}
                    </label>
                  </td>
                  <td>
                    {r.name}, seed {r.seed}
                    <small>{runName(r.id)}</small>
                  </td>
                  <td>{r.robot}</td>
                  <td>{(r.steps_done / 1e6).toFixed(1)}M</td>
                  <td>{r.first_walk_steps === null ? "never" : `${(r.first_walk_steps / 1e6).toFixed(1)}M`}</td>
                  <td>{last === undefined ? "" : last.toPrecision(4)}</td>
                  <td className="actions">
                    <button className="link" onClick={() => openRun(r.id)}>
                      Open
                    </button>
                    {loaded[r.id] && (
                      <button className="link" onClick={() => copy(loaded[r.id]!.config)}>
                        Copy settings
                      </button>
                    )}
                    <a className="link" href={`/api/lab/runs/${encodeURIComponent(r.id)}/training.csv`} download>
                      CSV
                    </a>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {!!different.length && (
        <>
          <h3>{ready.length > 1 ? "What differs" : "Settings"}</h3>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Setting</th>
                  {ready.map((r) => (
                    <th scope="col" key={r.id}>
                      <span className="legend">
                        <i className={`slot${slots.indexOf(r.id)}`} />
                        {runName(r.id)}
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {different.map(([name, values]) => (
                  <tr key={name}>
                    <th scope="row">{name}</th>
                    {values.map((v, i) => (
                      <td key={i} title={v}>
                        {brief(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}

interface NewRunProps {
  machine: Machine;
  text: string | null;
  change: (text: string) => void;
  openRun: (run: string) => void;
}

function NewRun({ machine, text, change, openRun }: NewRunProps) {
  const known = usePolled<{ defaults: Config; expert: Record<string, unknown> }>(
    `lab/parameters?for=${machine.id}`,
    60,
    () => false,
  );
  const [search, setSearch] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (text === null && known.value) change(JSON.stringify(known.value.defaults, null, 2));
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
  const words = search.toLowerCase().split(/\s+/).filter(Boolean);
  const found = Object.entries(known.value?.expert ?? {}).filter(([k]) => words.every((w) => k.toLowerCase().includes(w)));

  return (
    <>
      <p className="soft">
        Every setting of a run. Sensors, rewards, worlds and instincts can be given by name, such as{" "}
        <code>"rewards": ["stay level"]</code>. The same settings work in a file for <code>robotlab train</code>.
      </p>
      {text === null ? (
        <p role="status">{known.error ?? "Reading the settings. The first time takes about 15 seconds."}</p>
      ) : (
        <Suspense fallback={<p className="soft">Opening the editor</p>}>
          <Code label="Settings of the new run" text={text} onChange={change} language="json" />
        </Suspense>
      )}
      <Warning>{problem}</Warning>
      <div className="actions">
        <button
          className="main"
          disabled={busy || text === null}
          onClick={() => {
            const config = read();
            if (!config) return;
            setBusy(true);
            ask<{ id: string }>("lab/runs", config)
              .then(
                (r) => openRun(r.id),
                (e: Error) => setProblem(e.message),
              )
              .finally(() => setBusy(false));
          }}
        >
          {busy ? "Checking" : "Start training"}
        </button>
        {known.value && (
          <button onClick={() => change(JSON.stringify(known.value!.defaults, null, 2))}>Back to standard</button>
        )}
      </div>
      <h3>Numbers inside the task and the learning method</h3>
      <p className="soft">
        Choose one to add it to <code>expert</code> above. Physics isn't here, because practice must match what you watch
        and test.
      </p>
      <input aria-label="Search the settings" placeholder="Search, such as weight or gamma" value={search} onChange={(e) => setSearch(e.target.value)} />
      <div className="scroll parameters">
        <table>
          <tbody>
            {found.map(([path, value]) => (
              <tr key={path}>
                <th scope="row">{path}</th>
                <td>{JSON.stringify(value)}</td>
                <td>
                  <button
                    className="link"
                    aria-label={`Add ${path}`}
                    onClick={() => {
                      const config = read();
                      if (config)
                        change(JSON.stringify({ ...config, expert: { ...(config.expert as Config), [path]: value } }, null, 2));
                    }}
                  >
                    Add
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function Rewards() {
  const names = usePolled<string[]>("lab/rewards", 60, () => false);
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const load = (n: string) =>
    ask<{ text: string }>(`lab/rewards/${encodeURIComponent(n)}`).then(
      (r) => (setName(n), setText(r.text), setNote(null), setProblem(null)),
      (e: Error) => setProblem(e.message),
    );
  useEffect(() => {
    if (!text && names.value?.length) void load(names.value.includes("stay level") ? "stay level" : names.value[0]!);
  }, [names.value]);
  return (
    <>
      <p className="soft">
        Points of your own, in Python. Add them to a run with <code>"rewards": ["{name || "name"}"]</code>.
      </p>
      <div className="row">
        <Pick
          label="Open"
          value=""
          options={[["", "Choose a reward"], ...(names.value ?? []).map((n) => [n, n] as const)]}
          onChange={(n) => n && void load(n)}
        />
        <input aria-label="Name of this reward" value={name} maxLength={40} onChange={(e) => setName(e.target.value)} />
      </div>
      <Suspense fallback={<p className="soft">Opening the editor</p>}>
        <Code label="Your reward in Python" text={text} onChange={setText} />
      </Suspense>
      <Warning>{problem}</Warning>
      <div className="actions">
        <button
          className="main"
          disabled={busy || !name.trim()}
          onClick={() => {
            setBusy(true);
            setNote(null);
            ask<{ problem: { message: string } | null }>(`lab/rewards/${encodeURIComponent(name.trim())}`, { text }, "PUT")
              .then(
                (a) => {
                  setProblem(a.problem?.message ?? null);
                  if (!a.problem) setNote("Saved. It passed its checks.");
                  names.refresh();
                },
                (e: Error) => setProblem(e.message),
              )
              .finally(() => setBusy(false));
          }}
        >
          {busy ? "Checking" : "Check and save"}
        </button>
      </div>
      {note && <p role="status">{note}</p>}
    </>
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
    methods: Record<string, Cell>;
    pairs: { first: string; second: string; difference: number; low: number; high: number; clearly_better: string | null }[];
  }[];
}

const number = (x: number) => (Math.abs(x) >= 1e5 ? `${(x / 1e6).toFixed(1)}M` : Math.abs(x) < 100 ? x.toFixed(2) : x.toFixed(0));

function Studies() {
  const studies = usePolled<Study[]>("lab/studies", 10, () => true);
  return (
    <>
      <p className="soft">
        A study trains several methods with the same seeds and tests them all alike. Describe one in a file, then run{" "}
        <code>robotlab study configs/instinct-study.toml</code>. Results appear here as they come in.
      </p>
      <Warning>{studies.error}</Warning>
      {studies.value?.length === 0 && <p>No study has been started yet.</p>}
      {studies.value?.map((s) => (
        <section key={s.name}>
          <h3>{s.name}</h3>
          <p>
            {s.finished === s.total ? "Finished" : `${s.finished} of ${s.total} brains finished`}, {s.seeds.length} seeds.
            The brackets hold the{" "}
            <dfn title="If the study were repeated many times, about 95 in 100 such ranges would contain the true mean">
              95% confidence interval
            </dfn>
            .
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Measure</th>
                  {s.methods.map((m) => (
                    <th scope="col" key={m}>
                      {m}
                    </th>
                  ))}
                  <th scope="col">Clearly better, seed by seed</th>
                </tr>
              </thead>
              <tbody>
                {s.rows.map((r) => (
                  <tr key={r.measure}>
                    <th scope="row">{r.words}</th>
                    {s.methods.map((m) => {
                      const c = r.methods[m];
                      return (
                        <td key={m}>
                          {!c || (c.mean === undefined && r.measure === "work_per_metre")
                            ? "n/a"
                            : c.mean === undefined
                              ? "never"
                              : number(c.mean)}
                          {c?.low != null && (
                            <small>
                              {number(c.low)} to {number(c.high!)}
                            </small>
                          )}
                          {!!c?.never && c.mean !== undefined && (
                            <small>
                              never in {c.never} of {c.seeds}
                            </small>
                          )}
                        </td>
                      );
                    })}
                    <td>{r.pairs.length ? (r.pairs.map((p) => p.clearly_better).filter(Boolean).join(", ") || "can't tell") : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ))}
    </>
  );
}
