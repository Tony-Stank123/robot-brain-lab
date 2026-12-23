/** The window: a rail of screens, a bar that says what is on show, the live view, and a panel for the task at hand. */
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { ask, brainOptions, isActive, usePolled, type BrainChoice, type Machine, type RunSummary, type Setup } from "./api";
import { Dialogs, openDialog } from "./dialogs";
import type { FrameBuffer } from "./frames";
import { Icon, Mark } from "./icons";
import { DropAnywhere, Import } from "./Import";
import { Coach } from "./Coach";
import { Learn } from "./Learn";
import { useLearning } from "./learning";
import { connect, isRunning, telemetry, useStatus, watch } from "./store";
import { Strip, useShortcuts } from "./Strip";
import { TestScreen } from "./Test";
import { Train } from "./Train";
import { Button, complain, Hints, IconButton, Questions, Select, Toasts } from "./ui";
import { View } from "./View";
import { Viewer, type Scene } from "./viewer";
import { Watch } from "./Watch";
import { tellWindow } from "./shell";
import { onTheme } from "./theme";
import { WorldScreen } from "./World";

const Build = lazy(() => import("./Build"));
const Lab = lazy(() => import("./Lab"));

const SCREENS = {
  learn: ["Learn", "hat_graduation"],
  watch: ["Watch", "eye"],
  build: ["Build", "flowchart"],
  world: ["World", "cube_multiple"],
  train: ["Train", "brain_circuit"],
  test: ["Test", "shield_checkmark"],
  lab: ["Lab", "beaker"],
} as const;
export type Screen = keyof typeof SCREENS | "machine"; // the last one is reached from the list of machines

/** The address says which screen is open: #watch, #train, #train/<run> and so on. */
function usePlace(): { screen: Screen; item: string | null } {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const update = () => setHash(location.hash);
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  const [screen = "", item] = hash.slice(1).split("/");
  return { screen: screen in SCREENS || screen === "machine" ? (screen as Screen) : "learn", item: item ? decodeURIComponent(item) : null };
}

export function App() {
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<Viewer | null>(null);
  const [buffer, setBuffer] = useState<FrameBuffer | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [setup, setSetup] = useState<Setup | null>(null);
  const [machines, setMachines] = useState<Machine[]>([]);
  const { screen, item } = usePlace();
  const robot = useStatus((s) => s.robot);
  const scene = useStatus((s) => s.scene);
  const machine = machines.find((m) => m.id === robot);
  const learning = useLearning();
  useShortcuts(useCallback(() => viewer.current?.look(), []));

  useEffect(() => {
    const live = connect();
    setBuffer(live.buffer);
    let view: Viewer | null = null;
    try {
      view = new Viewer(host.current!, live.buffer, telemetry);
      viewer.current = view;
    } catch {
      setProblem("This browser can't draw 3D. Turn on hardware acceleration in its settings, then reload.");
    }
    const over = onTheme(() => view?.theme());
    return () => {
      over();
      live.close();
      view?.dispose();
    };
  }, []);
  useEffect(() => viewer.current?.run(screen !== "lab"), [screen]);

  // A new machine, world or rival means new shapes to draw.
  useEffect(() => {
    if (scene === undefined) return;
    ask<Scene>("scene")
      .then((s) => viewer.current?.load(s))
      .catch((e: Error) => setProblem(`${e.message} Reload the page to try again.`));
  }, [scene]);
  // Machines come and go when you bring one in
  useEffect(() => {
    ask<Machine[]>("machines").then(setMachines, (e: Error) => setProblem(e.message));
  }, [robot, scene]);
  useEffect(() => {
    if (robot) ask<Setup>("goals").then(setSetup, (e: Error) => setProblem(e.message));
  }, [robot]);

  const runs = usePolled<RunSummary[]>("runs", 5, () => true);
  const training = runs.value?.find((r) => isActive(r.state));

  return (
    <div className={`app ${screen}`}>
      <Bar machines={machines} machine={machine} training={training} />
      <Rail screen={screen} />
      <div className="centre">
        <View host={host} viewer={viewer} problem={problem} />
        {machine && <Strip machine={machine} buffer={buffer} />}
      </div>
      <Suspense fallback={<div className="work" />}>
        {machine && screen === "build" && <Build key={machine.id} machine={machine} />}
        {machine && screen === "lab" && <Lab machine={machine} item={item} />}
      </Suspense>
      {screen !== "build" && screen !== "lab" && (
        <Side wide={screen === "learn"}>
          {screen === "learn" && <Learn learning={learning} item={item} />}
          {screen === "watch" && machine && <Watch machine={machine} />}
          {screen === "machine" && <Import machine={machine} machines={machines} />}
          {screen === "world" && <WorldScreen viewer={viewer} />}
          {screen === "test" && machine && <TestScreen key={machine.id} machine={machine} item={item} />}
          {screen === "train" && machine && <Train machine={machine} machines={machines} setup={setup} item={item} />}
        </Side>
      )}
      <DropAnywhere />
      <Coach learning={learning} screen={screen} />
      <Dialogs viewer={viewer} />
      <Questions />
      <Toasts />
      <Hints />
    </div>
  );
}

function Rail({ screen }: { screen: Screen }) {
  return (
    <nav className="rail" aria-label="Screens">
      {Object.entries(SCREENS).map(([id, [label, icon]]) => (
        <a key={id} href={`#${id}`} aria-current={screen === id ? "page" : undefined}>
          <Icon name={screen === id ? `${icon}-filled` : icon} size={22} />
          {label}
        </a>
      ))}
      <button type="button" onClick={() => openDialog({ kind: "settings" })}>
        <Icon name="settings" size={22} />
        Settings
      </button>
    </nav>
  );
}

interface BarProps {
  machines: Machine[];
  machine: Machine | undefined;
  training: RunSummary | undefined;
}

/** What is on show, and what you can take with you. */
function Bar({ machines, machine, training }: BarProps) {
  const brain = useStatus((s) => s.brain ?? null);
  const running = useStatus(isRunning);
  const brains = usePolled<BrainChoice[]>(machine ? `brains?for=${machine.id}` : null, 5, () => true);
  const share = training && Math.floor((100 * training.steps_done) / training.steps_total);
  // The window's title and its button on the taskbar say how training is going, also while you do something else
  useEffect(() => {
    document.title = share === undefined ? "Robot Brain Lab" : `Training ${share}% - Robot Brain Lab`;
    tellWindow({ training: share ?? null });
  }, [share]);
  const kinds = { legs: "legs", wheels: "wheels", rotors: "rotors" };
  const fixed = !brain || brain.id === "stand";
  return (
    <header className="bar">
      <a className="brand" href="#learn" aria-label="Robot Brain Lab">
        <Mark />
      </a>
      {machine && (
        <Select
          label="Machine"
          hideLabel
          tip="The machine"
          value={machine.id}
          options={[
            ...machines.map((m) => ({ value: m.id, label: m.name, note: m.problem ? "broken" : kinds[m.kind], disabled: !!m.problem })),
            { value: "/", label: "Bring in a machine…" },
          ]}
          onChange={(id) => (id === "/" ? void (location.hash = "machine") : ask(`machine/${id}`, {}).catch(complain))}
        />
      )}
      {brain && machine && (
        <Select
          label="Brain"
          hideLabel
          tip="The brain that controls it"
          value={brain.id}
          options={brainOptions(brains.value, brain)}
          onChange={watch}
        />
      )}
      {machine && (
        <div className="bar-actions">
          <Button kind="plain" icon="code" disabled={fixed || !running} onClick={() => openDialog({ kind: "code", brain: brain!.id })}>
            Code
          </Button>
          <Button kind="plain" icon="arrow_download" disabled={fixed || !running} onClick={() => openDialog({ kind: "export", brain: brain!.id })}>
            Export
          </Button>
        </div>
      )}
      <span className="grow" />
      {training && (
        <a className="pill" href={`#train/${encodeURIComponent(training.id)}`} data-tip="Watch it learn">
          <span>{training.state === "starting" ? "Getting ready to train" : `Training ${share}%`}</span>
          <progress max={100} value={share} aria-label="Training done" />
        </a>
      )}
      <IconButton icon="question_circle" label="Keys and help" onClick={() => openDialog({ kind: "help" })} />
    </header>
  );
}

const LEAST = 320;
const MOST = 720;

/** The panel on the right. Drag its edge, or use the arrow keys on it, to change its width. */
function Side({ wide, children }: { wide: boolean; children: React.ReactNode }) {
  const key = wide ? "side-learn" : "side";
  const standard = wide ? 440 : 380;
  const [width, setWidth] = useState(() => Number(localStorage.getItem(key)) || standard);
  const box = useRef<HTMLElement>(null);
  useEffect(() => setWidth(Number(localStorage.getItem(key)) || standard), [key]);
  const change = (next: number) => {
    const fitting = Math.round(Math.max(LEAST, Math.min(MOST, innerWidth - 560, next)));
    setWidth(fitting);
    localStorage.setItem(key, String(fitting));
  };
  return (
    <>
      <div
        className="edge"
        role="separator"
        aria-orientation="vertical"
        aria-label="Width of the panel"
        aria-valuenow={width}
        aria-valuemin={LEAST}
        aria-valuemax={MOST}
        tabIndex={0}
        data-own-keys
        onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) change(box.current!.getBoundingClientRect().right - e.clientX - 4);
        }}
        onDoubleClick={() => change(standard)}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") change(width + 20);
          if (e.key === "ArrowRight") change(width - 20);
        }}
      />
      <aside className="side" ref={box} style={{ width: `min(${width}px, calc(100vw - 480px))` }}>
        {children}
      </aside>
    </>
  );
}
