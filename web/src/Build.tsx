/** The Build screen: design a brain from nodes or code, let it practise, and make sensors for it. */
import { lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { ask, usePolled, type BrainChoice, type Machine } from "./api";
import { firstCode, FIRST_SENSOR, type Design, type Drawing, type Editor, type Problem } from "./designs";
import { openDialog } from "./dialogs";
import { Practice } from "./Practice";
import { SensorTicks } from "./Sensors";
import { happened, useStatus, watch } from "./store";
import { Button, Choice, IconButton, Menu, MenuItem, More, Notice, say, Section, sure } from "./ui";

const Nodes = lazy(() => import("./Nodes"));
const Code = lazy(() => import("./Code"));

/** A file from this computer, which may hold someone else's code. */
export async function bring(file: File, freeName: (wish: string) => string) {
  const name = freeName(file.name.replace(/\.(json|pt)$/, "").replace(/[^\w -]/g, " ").trim().slice(0, 36) || "Imported");
  const got = await ask<{ id: string; robot: string; code: boolean }>(`import?name=${encodeURIComponent(name)}`, file);
  const run =
    !got.code ||
    (await sure({
      title: "Run someone else's code?",
      body:
        "This brain contains Python code that someone wrote. It can do anything your own programs can do, " +
        "such as reading your files. Only run it if you trust where it came from.",
      action: "Run it",
      danger: true,
    }));
  if (run) watch(got.id);
  say(run ? `Imported ${name}. It is on show now.` : `Imported ${name}. It has not been run.`);
}

export default function Build({ machine }: { machine: Machine }) {
  const editor = usePolled<Editor>(`editor?for=${machine.id}`, 60, () => false);
  const brains = usePolled<BrainChoice[]>(`brains?for=${machine.id}`, 10, () => true);
  const running = useStatus((s) => s.brain?.id ?? null);
  const [tab, setTab] = useState<"brain" | "sensors">("brain");
  const [design, setDesign] = useState<Design | null>(null);
  const [opened, setOpened] = useState(0); // counts openings, so that the canvas starts afresh
  const [problem, setProblem] = useState<Problem | null>(null);
  const [saving, setSaving] = useState(false);
  const timer = useRef(0);
  const past = useRef<{ time: number; drawing: Drawing }[]>([]);
  const future = useRef<Drawing[]>([]);
  const lastRun = useRef("");
  const picker = useRef<HTMLInputElement>(null);
  const mine = (brains.value ?? []).filter((b) => b.made === "blocks" || b.made === "code");
  const names = new Set((brains.value ?? []).map((b) => b.label));

  const open = useCallback((next: Design) => {
    clearTimeout(timer.current);
    setDesign(next);
    setOpened((n) => n + 1);
    past.current = [];
    future.current = [];
    setProblem(null);
    setTab("brain");
  }, []);
  const failed = (e: Error) => setProblem({ message: e.message, node: (e as Error & { node?: string }).node ?? null });
  const freeName = (wish: string) => {
    let name = wish;
    for (let i = 2; names.has(name); i++) name = `${wish} ${i}`;
    return name;
  };
  const openByName = (name: string) => ask<Design>(`designs/${encodeURIComponent(name)}`).then(open, failed);

  // Start with the brain on show when it was built here, and with a working example otherwise
  useEffect(() => {
    if (!editor.value || design) return;
    const starter = () => open({ name: "", robot: machine.id, kind: "blocks", blocks: editor.value!.starter });
    if (running?.startsWith("design:")) ask<Design>(`designs/${encodeURIComponent(running.slice(7))}`).then(open, starter);
    else starter();
  }, [editor.value, design, machine.id, open]);

  const id = design ? `design:${design.name}` : "";
  const isRunning = !!design?.name && running === id;
  const saved = !!design?.name && names.has(design.name);

  const run = async (what: Design) => {
    const name = what.name.trim() || freeName("My brain");
    const named = { ...what, name };
    setSaving(true);
    try {
      const answer = await ask<{ problem: Problem | null }>(`designs/${encodeURIComponent(name)}`, named, "PUT");
      setDesign((now) => (now && (now === what || now.name === name) ? { ...now, name } : now));
      setProblem(answer.problem);
      if (!answer.problem) {
        watch(`design:${name}`);
        const uses = what.kind === "code" ? Object.keys(what.sensors ?? {}).length : JSON.stringify(what.blocks).split('"sensor:').length - 1;
        happened("design ran", { kind: what.kind, sensors: uses });
        if (what.kind === "code") {
          if (lastRun.current && lastRun.current !== what.code) happened("code changed");
          lastRun.current = what.code!;
        }
      }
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
    if (isRunning && next.kind === "blocks")
      timer.current = window.setTimeout(() => {
        const settings = (d: Design) => JSON.stringify(d.blocks!.nodes.map((n) => n.settings));
        if (settings(next) !== settings(design!)) happened("design changed");
        void run(next);
      }, 600);
  };
  const changeNodes = useRef<(d: Drawing) => void>(() => {});
  changeNodes.current = (blocks) => {
    // A drag is hundreds of small changes, but one thing to undo
    const now = performance.now();
    const last = past.current.at(-1);
    if (last && now - last.time < 700) last.time = now;
    else past.current.push({ time: now, drawing: design!.blocks! });
    future.current = [];
    change({ blocks });
  };
  const onNodes = useCallback((d: Drawing) => changeNodes.current(d), []);
  const step = (back: boolean) => {
    const drawing = back ? past.current.pop()?.drawing : future.current.pop();
    if (!drawing) return;
    if (back) future.current.push(design!.blocks!);
    else past.current.push({ time: 0, drawing: design!.blocks! });
    change({ blocks: drawing });
    setOpened((n) => n + 1); // draw the canvas afresh
  };

  const toCode = async () => {
    try {
      const { code } = await ask<{ code: string }>("code", { ...design!, name: design!.name || "x" });
      const used = Object.keys(editor.value!.sensors).filter((s) => code.includes(`senses["${s}"]`));
      const name = freeName(`${design!.name || "My brain"} code`.slice(0, 36));
      open({ name, robot: machine.id, kind: "code", code, sensors: used });
      say("This is a copy in Python. Your nodes are still there, under Open.");
    } catch (e) {
      failed(e as Error);
    }
  };

  const remove = async () => {
    const yes = await sure({ title: `Delete ${design!.name}?`, body: "The file is removed from your computer for good.", action: "Delete", danger: true });
    if (!yes) return;
    if (isRunning) watch(machine.pretrained ? "walker" : "stand");
    ask(`designs/${encodeURIComponent(design!.name)}`, undefined, "DELETE").then(() => {
      brains.refresh();
      setDesign(null);
    }, failed);
  };

  if (!editor.value || !design)
    return (
      <div className="work">
        <Notice kind="bad">{editor.error}</Notice>
      </div>
    );
  const known = editor.value;
  const tabs = <Choice hideName name="What to build" options={[["Brain", "brain"], ["Sensors", "sensors"]] as const} value={tab} onChange={setTab} />;

  return (
    <>
      <div className="work">
        {tab === "brain" && (
          <div className="toolbar">
            {tabs}
            <Menu button={{ icon: "folder_open", label: "Open another brain", text: "Open" }}>
              <MenuItem icon="flowchart" onClick={() => open({ name: "", robot: machine.id, kind: "blocks", blocks: known.starter })}>
                New, from nodes
              </MenuItem>
              <MenuItem icon="code" onClick={() => open({ name: "", robot: machine.id, kind: "code", code: firstCode(known), sensors: [] })}>
                New, from code
              </MenuItem>
              <MenuItem icon="arrow_upload" onClick={() => picker.current!.click()}>
                Import a brain file
              </MenuItem>
              {!!mine.length && <hr />}
              {mine.map((b) => (
                <MenuItem key={b.id} icon={b.made === "code" ? "code" : "flowchart"} onClick={() => void openByName(b.label!)}>
                  {b.label}
                </MenuItem>
              ))}
            </Menu>
            <input
              ref={picker}
              type="file"
              accept=".json,.pt"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = "";
                if (file) bring(file, freeName).then(brains.refresh, failed);
              }}
            />
            <input
              className="input name"
              aria-label="Name of this brain"
              placeholder="Name this brain"
              value={design.name}
              maxLength={40}
              onChange={(e) => setDesign({ ...design, name: e.target.value })}
            />
            <span className="grow" />
            {design.kind === "blocks" && (
              <>
                <IconButton icon="arrow_undo" label="Undo" keys="Ctrl+Z" disabled={!past.current.length} onClick={() => step(true)} />
                <IconButton icon="arrow_redo" label="Redo" keys="Ctrl+Y" disabled={!future.current.length} onClick={() => step(false)} />
                <Button kind="plain" icon="code" tip="Make a copy in Python that you can change" aria-label="To code" onClick={() => void toCode()}>
                  <span className="roomy">To code</span>
                </Button>
              </>
            )}
            {saved && (
              <Menu button={{ icon: "more_horizontal", label: "More for this brain" }}>
                <MenuItem icon="brain_circuit" onClick={() => (location.hash = `train/on:${encodeURIComponent(design.name)}`)}>
                  Train on top of it
                </MenuItem>
                <MenuItem icon="arrow_download" onClick={() => openDialog({ kind: "export", brain: id })}>
                  Export
                </MenuItem>
                <hr />
                <MenuItem icon="delete" danger onClick={() => void remove()}>
                  Delete
                </MenuItem>
              </Menu>
            )}
            <Button className="primary" icon="play" disabled={saving} onClick={() => void run(design)}>
              {saving ? "Checking" : isRunning && design.kind === "blocks" ? "Restart" : "Run"}
            </Button>
          </div>
        )}
        {tab === "sensors" ? (
          <Sensors tabs={tabs} editor={known} saved={editor.refresh} />
        ) : (
          <Suspense fallback={<div className="well" />}>
            {problem && (
              <div className="over">
                <Notice kind="bad">{problem.message}</Notice>
              </div>
            )}
            {design.kind === "blocks" ? (
              <div
                className="fills"
                onKeyDown={(e) => {
                  if (!(e.ctrlKey || e.metaKey) || e.target instanceof HTMLInputElement) return;
                  const key = e.key.toLowerCase();
                  if (key !== "z" && key !== "y") return;
                  e.preventDefault();
                  step(key === "z" && !e.shiftKey);
                }}
              >
                <Nodes key={`${opened} ${known.robot}`} editor={known} drawing={design.blocks!} wrong={problem?.node ?? null} onChange={onNodes} />
              </div>
            ) : (
              <div className="well fills">
                <Code label="Your brain in Python" text={design.code!} onChange={(text) => change({ code: text })} />
              </div>
            )}
          </Suspense>
        )}
      </div>
      <aside className="side extra">
        <div className="panel scrolls">
          {tab === "sensors" ? (
            <SensorHelp />
          ) : design.kind === "blocks" ? (
            <>
              <Practice
                design={design}
                machine={machine}
                use={(blocks) => {
                  past.current.push({ time: 0, drawing: design.blocks! });
                  future.current = [];
                  const next = { ...design, blocks };
                  setDesign(next);
                  setOpened((n) => n + 1); // draw the canvas afresh, with the new numbers
                  void run(next);
                }}
              />
              <More title="How nodes work">
                <div className="reading soft">
                  <p>
                    Signals run from left to right, 50 times a second. Drag from the dot on the right of one node to a dot on the left
                    of another. Select something and press Delete to remove it.
                  </p>
                  <p>While your brain is running, changes reach the robot as you make them.</p>
                </div>
              </More>
            </>
          ) : (
            <>
              <SensorTicks
                all={Object.keys(known.sensors)}
                used={Array.isArray(design.sensors) ? design.sensors : Object.keys(design.sensors ?? {})}
                onChange={(sensors) => change({ sensors })}
              />
              <Section title="How the code works">
                <div className="reading soft">
                  <p>
                    <code>act</code> runs 50 times a second. It gets what the robot feels, and returns one number for each motor.
                  </p>
                  <p>Press Run to check it and try it. If it crashes, the robot goes back to its resting rule and you see the line.</p>
                </div>
              </Section>
            </>
          )}
        </div>
      </aside>
    </>
  );
}

function SensorHelp() {
  return (
    <Section title="What a sensor is">
      <div className="reading soft">
        <p>
          A sensor turns the world around the robot into numbers a brain can feel. Yours works in nodes, in code and in training, where
          it runs for thousands of robots at once.
        </p>
        <p>
          <code>NAMES</code> says what each number means, and <code>read</code> returns them. The first dimension of every table is
          the robot.
        </p>
        <p>After saving, find it in the Sense node, or tick it beside a brain made of code.</p>
      </div>
    </Section>
  );
}

function Sensors({ tabs, editor, saved }: { tabs: ReactNode; editor: Editor; saved: () => void }) {
  const [name, setName] = useState("closest thing");
  const [text, setText] = useState(FIRST_SENSOR);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const all = [...Object.keys(editor.sensors), ...Object.keys(editor.broken_sensors)];
  const open = (n: string) =>
    ask<{ name: string; text: string }>(`sensors/${encodeURIComponent(n)}`).then(
      (s) => (setName(s.name), setText(s.text), setProblem(null)),
      (e: Error) => setProblem(e.message),
    );
  const check = () => {
    setBusy(true);
    ask<{ problem: Problem | null }>(`sensors/${encodeURIComponent(name.trim())}`, { text }, "PUT")
      .then(
        (a) => {
          setProblem(a.problem?.message ?? null);
          if (!a.problem) {
            say(`Saved. Look for ${name.trim()} in the Sense node.`);
            happened("sensor saved");
          }
          saved();
        },
        (e: Error) => setProblem(e.message),
      )
      .finally(() => setBusy(false));
  };
  return (
    <>
      <div className="toolbar">
        {tabs}
        <Menu button={{ icon: "folder_open", label: "Open a sensor", text: "Open" }}>
          <MenuItem icon="add" onClick={() => (setName(""), setText(FIRST_SENSOR), setProblem(null))}>
            New sensor
          </MenuItem>
          {!!all.length && <hr />}
          {all.map((s) => (
            <MenuItem key={s} icon="code" onClick={() => void open(s)}>
              {s}
            </MenuItem>
          ))}
        </Menu>
        <input className="input name" aria-label="Name of this sensor" placeholder="Name this sensor" value={name} maxLength={40} onChange={(e) => setName(e.target.value)} />
        <span className="grow" />
        <Button className="primary" icon="checkmark" disabled={busy || !name.trim()} onClick={check}>
          {busy ? "Checking" : "Check and save"}
        </Button>
      </div>
      <Notice kind="bad">{problem}</Notice>
      <Suspense fallback={<div className="well" />}>
        <div className="well fills">
          <Code label="Your sensor in Python" text={text} onChange={setText} />
        </div>
      </Suspense>
    </>
  );
}
