/** The Build screen: design a brain from blocks or code, and make sensors for it. */
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { ask, usePolled, type BrainChoice, type Machine } from "./api";
import { firstCode, FIRST_SENSOR, type Design, type Drawing, type Editor, type Problem } from "./designs";
import { Pick, RealRobot, Warning } from "./ui";

const Blocks = lazy(() => import("./Blocks"));
const Code = lazy(() => import("./Code"));

interface Props {
  machine: Machine;
  running: string | null; // id of the brain in the live view
  watch: (brain: string) => void;
  hybrid: (design: string) => void;
}

type Made = BrainChoice & { made?: "blocks" | "code" | "file" };

export function Build({ machine, running, watch, hybrid }: Props) {
  const editor = usePolled<Editor>(`editor?for=${machine.id}`, 60, () => false);
  const brains = usePolled<Made[]>(`brains?for=${machine.id}`, 10, () => true);
  const [tab, setTab] = useState<"brain" | "sensors">("brain");
  const [design, setDesign] = useState<Design | null>(null);
  const [opened, setOpened] = useState(0); // counts openings, so that the canvas starts afresh
  const [problem, setProblem] = useState<Problem | null>(null);
  const [shown, setShown] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const timer = useRef(0);
  const history = useRef<{ time: number; drawing: Drawing }[]>([]);
  const mine = (brains.value ?? []).filter((b) => b.made === "blocks" || b.made === "code");
  const names = new Set((brains.value ?? []).map((b) => b.label));

  const open = useCallback((next: Design) => {
    clearTimeout(timer.current);
    setDesign(next);
    setOpened((n) => n + 1);
    history.current = [];
    setProblem(null);
    setShown(null);
  }, []);
  const failed = (e: Error) => setProblem({ message: e.message, node: (e as Error & { node?: string }).node ?? null });
  const freeName = (wish: string) => {
    let name = wish;
    for (let i = 2; names.has(name); i++) name = `${wish} ${i}`;
    return name;
  };

  useEffect(() => {
    if (!editor.value || design) return;
    open({ name: "", robot: machine.id, kind: "blocks", blocks: editor.value.starter });
  }, [editor.value, design, machine.id, open]);

  const id = design ? `design:${design.name}` : "";
  const isRunning = !!design?.name && running === id;

  const run = async (what: Design) => {
    const name = what.name.trim() || freeName("My brain");
    const named = { ...what, name };
    setSaving(true);
    try {
      const answer = await ask<{ problem: Problem | null }>(`designs/${encodeURIComponent(name)}`, named, "PUT");
      setDesign((now) => (now && (now === what || now.name === name) ? { ...now, name } : now));
      setProblem(answer.problem);
      if (!answer.problem) watch(`design:${name}`);
      brains.refresh();
    } catch (e) {
      failed(e as Error);
    }
    setSaving(false);
  };

  /** Once it is running, changes reach the machine by themselves. */
  const change = (part: Partial<Design>) => {
    const next = { ...design!, ...part };
    setDesign(next);
    setProblem(null);
    clearTimeout(timer.current);
    if (isRunning && next.kind === "blocks") timer.current = window.setTimeout(() => void run(next), 600);
  };
  const changeBlocks = useRef<(d: Drawing) => void>(() => {});
  changeBlocks.current = (blocks) => {
    // A drag is hundreds of small changes, but one thing to undo
    const now = performance.now();
    const last = history.current.at(-1);
    if (last && now - last.time < 700) last.time = now;
    else history.current.push({ time: now, drawing: design!.blocks! });
    change({ blocks });
  };
  const undo = () => {
    const last = history.current.pop();
    if (!last) return;
    change({ blocks: last.drawing });
    setOpened((n) => n + 1); // draw the canvas afresh
  };
  const onBlocks = useCallback((d: Drawing) => changeBlocks.current(d), []);

  const code = async () => {
    try {
      setShown((await ask<{ code: string }>("code", { ...design!, name: design!.name || "x" })).code);
      setProblem(null);
    } catch (e) {
      failed(e as Error);
    }
  };

  const bring = async (file: File) => {
    const name = freeName(file.name.replace(/\.(json|pt)$/, "").replace(/[^\w -]/g, " ").trim().slice(0, 36) || "Imported");
    try {
      const got = await ask<{ id: string; robot: string; code: boolean }>(
        `import?name=${encodeURIComponent(name)}`,
        file,
      );
      brains.refresh();
      const warning =
        "This brain contains Python code that someone wrote. It can do anything your own programs can do, " +
        "such as reading your files. Only run it if you trust where it came from. Run it now?";
      if (!got.code || confirm(warning)) watch(got.id);
    } catch (e) {
      failed(e as Error);
    }
  };

  if (!editor.value || !design)
    return (
      <aside className="side wide" aria-label="Build">
        <h2>Build a brain</h2>
        <Warning>{editor.error}</Warning>
      </aside>
    );

  return (
    <aside className="side wide" aria-label="Build">
      <div className="row">
        <h2>{tab === "brain" ? "Build a brain" : "Build a sensor"}</h2>
        <button className="link" onClick={() => setTab(tab === "brain" ? "sensors" : "brain")}>
          {tab === "brain" ? "Make your own sensors" : "Back to the brain"}
        </button>
      </div>
      {tab === "sensors" ? (
        <Sensors editor={editor.value} saved={editor.refresh} />
      ) : (
        <>
          <div className="row">
            <Pick
              label="Open"
              value=""
              options={[
                ["", "Choose a brain"],
                ["new:blocks", "New, from blocks"],
                ["new:code", "New, from code"],
                ...mine.map((b) => [b.label!, b.label!] as const),
              ]}
              onChange={(v) => {
                if (v === "new:blocks")
                  open({ name: "", robot: machine.id, kind: "blocks", blocks: editor.value!.starter });
                else if (v === "new:code")
                  open({ name: "", robot: machine.id, kind: "code", code: firstCode(editor.value!), sensors: [] });
                else if (v) ask<Design>(`designs/${encodeURIComponent(v)}`).then(open, failed);
              }}
            />
            <input
              aria-label="Name of this brain"
              placeholder="Name of this brain"
              value={design.name}
              maxLength={40}
              onChange={(e) => setDesign({ ...design, name: e.target.value })}
            />
          </div>
          <Suspense fallback={<p className="soft">Opening the editor</p>}>
            {design.kind === "blocks" ? (
              <div
                className="undoable"
                onKeyDown={(e) => {
                  if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z" || e.target instanceof HTMLInputElement) return;
                  e.preventDefault();
                  undo();
                }}
              >
              <Blocks
                key={`${opened} ${editor.value.robot}`}
                editor={editor.value}
                drawing={design.blocks!}
                wrong={problem?.node ?? null}
                onChange={onBlocks}
              />
              </div>
            ) : (
              <>
                <Code label="Your brain in Python" text={design.code!} onChange={(text) => change({ code: text })} />
                <SensorTicks
                  all={Object.keys(editor.value.sensors)}
                  used={Array.isArray(design.sensors) ? design.sensors : Object.keys(design.sensors ?? {})}
                  onChange={(sensors) => change({ sensors })}
                />
              </>
            )}
          </Suspense>
          <Warning>{problem?.message}</Warning>
          <div className="actions">
            <button className="main" disabled={saving} onClick={() => void run(design)}>
              {saving ? "Checking" : isRunning ? "Save and restart" : "Run it"}
            </button>
            {design.kind === "blocks" && (
              <button disabled={!history.current.length} onClick={undo} title="Ctrl+Z">
                Undo
              </button>
            )}
            {design.kind === "blocks" && <button onClick={() => void code()}>Show me the code</button>}
            {design.name && names.has(design.name) && (
              <>
                <button onClick={() => hybrid(design.name)}>Train on top of it</button>
                <a className="button" href={`/api/export/${encodeURIComponent(id)}`} download>
                  Export
                </a>
                <RealRobot brain={id} />
                <button
                  onClick={() => {
                    if (!confirm(`Delete "${design.name}"? This can't be undone.`)) return;
                    if (isRunning) watch(machine.pretrained ? "walker" : "stand");
                    ask(`designs/${encodeURIComponent(design.name)}`, undefined, "DELETE").then(() => {
                      brains.refresh();
                      setDesign(null);
                    }, failed);
                  }}
                >
                  Delete
                </button>
              </>
            )}
            <label className="button">
              Import
              <input
                type="file"
                accept=".json,.pt"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (file) void bring(file);
                }}
              />
            </label>
          </div>
          {isRunning && design.kind === "blocks" && (
            <p className="soft">
              It's running. Changes reach the machine as you make them. To keep a copy, change the name and run it again.
            </p>
          )}
          {shown !== null && (
            <>
              <h3>The same brain as code</h3>
              <p className="soft">
                This is what actually runs. You can copy it into a code brain, but changes to the copy won't change your
                blocks.
              </p>
              <Suspense>
                <Code label="Generated Python" text={shown} />
              </Suspense>
              <div className="actions">
                <button
                  onClick={() => {
                    const used = Object.keys(editor.value!.sensors).filter((s) => shown.includes(`senses["${s}"]`));
                    const name = freeName(`${design.name || "My brain"} code`.slice(0, 36));
                    open({ name, robot: machine.id, kind: "code", code: shown, sensors: used });
                  }}
                >
                  Copy into a code brain
                </button>
                <button onClick={() => setShown(null)}>Hide the code</button>
              </div>
            </>
          )}
        </>
      )}
    </aside>
  );
}

interface TicksProps {
  all: string[];
  used: string[];
  onChange: (used: string[]) => void;
}

export function SensorTicks({ all, used, onChange }: TicksProps) {
  if (!all.length) return null;
  return (
    <fieldset className="ticks">
      <legend>Extra sensors it can feel</legend>
      {all.map((s) => (
        <label className="tick" key={s}>
          <input
            type="checkbox"
            checked={used.includes(s)}
            onChange={(e) => onChange(e.target.checked ? [...used, s] : used.filter((u) => u !== s))}
          />
          {s}
        </label>
      ))}
    </fieldset>
  );
}

function Sensors({ editor, saved }: { editor: Editor; saved: () => void }) {
  const [name, setName] = useState("");
  const [text, setText] = useState(FIRST_SENSOR);
  const [problem, setProblem] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const all = [...Object.keys(editor.sensors), ...Object.keys(editor.broken_sensors)];
  return (
    <>
      <p className="soft">
        A sensor turns the world around the machine into numbers a brain can feel. It works in blocks, in code, and in
        training.
      </p>
      <div className="row">
        <Pick
          label="Open"
          value=""
          options={[["", "Choose a sensor"], ["new:", "New sensor"], ...all.map((s) => [s, s] as const)]}
          onChange={(v) => {
            setProblem(null);
            setNote(null);
            if (v === "new:") {
              setName("");
              setText(FIRST_SENSOR);
            } else if (v)
              ask<{ name: string; text: string }>(`sensors/${encodeURIComponent(v)}`).then(
                (s) => (setName(s.name), setText(s.text)),
                (e: Error) => setProblem(e.message),
              );
          }}
        />
        <input
          aria-label="Name of this sensor"
          placeholder="Name of this sensor"
          value={name}
          maxLength={40}
          onChange={(e) => setName(e.target.value)}
        />
      </div>
      <Suspense fallback={<p className="soft">Opening the editor</p>}>
        <Code label="Your sensor in Python" text={text} onChange={setText} />
      </Suspense>
      <Warning>{problem}</Warning>
      <div className="actions">
        <button
          className="main"
          disabled={busy || !name.trim()}
          onClick={() => {
            setBusy(true);
            setNote(null);
            ask<{ problem: Problem | null }>(`sensors/${encodeURIComponent(name.trim())}`, { text }, "PUT")
              .then(
                (a) => {
                  setProblem(a.problem?.message ?? null);
                  if (!a.problem) setNote(`Saved. Look for "${name.trim()}" in the Sense block.`);
                  saved();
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
