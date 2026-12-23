import { useCallback, useEffect, useRef, useState } from "react";
import { ask, isActive, usePolled, type Machine, type RunSummary, type Setup } from "./api";
import { Live, type Message, type Status } from "./live";
import { Build } from "./Build";
import { Lab } from "./Lab";
import { Missions } from "./Missions";
import { TestScreen } from "./Test";
import { Train } from "./Train";
import { Choice, Pick } from "./ui";
import { Viewer, type Scene } from "./viewer";
import { WorldScreen } from "./World";

const STARTING: Status = { state: "starting", message: "Starting the simulation", paused: false, time: 0 };
const SCREENS = { watch: "Watch", build: "Build", world: "World", train: "Train", test: "Test", lab: "Lab" };
type Screen = keyof typeof SCREENS;

/** The address says which screen is open: #watch, #train, #train/<run> and so on. */
function usePlace(): { screen: Screen; item: string | null } {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const update = () => setHash(location.hash);
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  const [screen = "", item] = hash.slice(1).split("/");
  return { screen: screen in SCREENS ? (screen as Screen) : "watch", item: item ? decodeURIComponent(item) : null };
}

export function App() {
  const host = useRef<HTMLDivElement>(null);
  const live = useRef<Live | null>(null);
  const viewer = useRef<Viewer | null>(null);
  const [status, setStatus] = useState(STARTING);
  const [problem, setProblem] = useState<string | null>(null);
  const [setup, setSetup] = useState<Setup | null>(null);
  const [machines, setMachines] = useState<Machine[]>([]);
  const { screen, item } = usePlace();
  const [shoved, setShoved] = useState(false);
  const send = useCallback((message: Message) => {
    if ("shove" in message) setShoved(true);
    live.current?.send(message);
  }, []);
  const watch = useCallback((brain: string) => send({ brain }), [send]);

  useEffect(() => {
    const connection = new Live(setStatus);
    live.current = connection;
    ask<Machine[]>("machines").then(setMachines, (e: Error) => setProblem(e.message));
    let view: Viewer | null = null;
    try {
      view = new Viewer(host.current!, connection.buffer);
      viewer.current = view;
    } catch {
      setProblem("This browser can't draw 3D. Turn on hardware acceleration in its settings, then reload.");
    }
    return () => {
      connection.close();
      view?.dispose();
    };
  }, []);

  // A new machine, world or rival means new shapes to draw.
  useEffect(() => {
    if (status.scene === undefined) return;
    ask<Scene>("scene")
      .then((scene) => viewer.current?.load(scene))
      .catch((e: Error) => setProblem(`${e.message} Reload the page to try again.`));
  }, [status.scene]);
  useEffect(() => {
    if (status.robot) ask<Setup>("goals").then(setSetup, (e: Error) => setProblem(e.message));
  }, [status.robot]);

  // The window's title says how training is going, also while you do something else.
  const runs = usePolled<RunSummary[]>("runs", 5, () => true);
  const training = runs.value?.find((r) => isActive(r.state));
  const share = training && Math.floor((100 * training.steps_done) / training.steps_total);
  useEffect(() => {
    document.title = share === undefined ? "Robot Brain Lab" : `Training ${share}% - Robot Brain Lab`;
  }, [share]);

  const running = !["starting", "stopped", "lost"].includes(status.state);
  const brain = status.brain;
  const machine = machines.find((m) => m.id === status.robot);
  return (
    <div className={{ watch: "app", build: "app training building", lab: "app training building" }[screen as string] ?? "app training"}>
      <header>
        <h1>Robot Brain Lab</h1>
        <nav>
          {Object.entries(SCREENS).map(([id, label]) => (
            <a key={id} href={`#${id}`} aria-current={screen === id ? "page" : undefined}>
              {label}
            </a>
          ))}
        </nav>
        {machine && (
          // Only hidden, not removed, so that missions done on the Build screen still count
          <div className="help" hidden={screen === "build" || screen === "lab"}>
            <About machine={machine} />
            <Missions status={status} shoved={shoved} />
          </div>
        )}
      </header>
      <div className="view" ref={host} role="img" aria-label="Live 3D view of the robot" />
      <main className={status.paused ? "panel paused" : "panel"}>
        <div>
          <p className="message" role="status">
            {problem ?? (running && status.paused ? "Paused" : status.message)}
          </p>
          <Detail status={status} running={running} />
          {status.problem && <p className="warning">{status.problem}</p>}
          {running && brain && machine && (
            <p className="brain">
              Brain:{" "}
              <dfn
                title={
                  brain.id === "walker"
                    ? (machine.pretrained ?? "")
                    : brain.learned
                      ? "A neural network trained on this computer"
                      : "It hasn't learned anything. It only tries to rest"
                }
              >
                {brain.label}
              </dfn>
              {brain.id !== "walker" && machine.pretrained && (
                <button className="link" onClick={() => watch("walker")}>
                  Use the pre-trained one
                </button>
              )}
              {brain.id === "walker" && (
                <button className="link" onClick={() => watch("stand")}>
                  Swap in one that only rests
                </button>
              )}
            </p>
          )}
        </div>
        {running && machine && <Steering status={status} machine={machine} send={send} />}
        {running && machine?.feet.length === 4 && <FeetMap names={machine.feet} down={status.feet_down ?? []} />}
        <div className="controls">
          {machines.length > 1 && (
            <Pick
              label="Machine"
              value={status.robot ?? ""}
              options={machines.map((m) => [m.id, m.problem ? `${m.name} (broken)` : m.name] as const)}
              onChange={(id) => ask(`machine/${id}`, {}).then(() => setProblem(null), (e: Error) => setProblem(e.message))}
            />
          )}
          <button
            className={screen === "watch" ? "main" : ""}
            disabled={!running}
            onClick={() => send({ command: status.paused ? "resume" : "pause" })}
          >
            {status.paused ? "Resume" : "Pause"}
          </button>
          <button disabled={!running} onClick={() => send({ command: "restart" })}>
            Restart
          </button>
          <button onClick={() => viewer.current?.centre()}>Centre view</button>
        </div>
      </main>
      {screen === "build" && machine && (
        <Build
          key={machine.id}
          machine={machine}
          running={brain?.id ?? null}
          watch={watch}
          hybrid={(design) => (location.hash = `train/on:${encodeURIComponent(design)}`)}
        />
      )}
      {screen === "lab" && machine && (
        <Lab
          machine={machine}
          item={item}
          open={(what) => (location.hash = `lab/${encodeURIComponent(what)}`)}
          openRun={(run) => (location.hash = `train/${encodeURIComponent(run)}`)}
        />
      )}
      {screen === "world" && <WorldScreen />}
      {screen === "test" && machine && <TestScreen key={machine.id} machine={machine} status={status} send={send} />}
      {screen === "train" && machine && (
        <Train
          machine={machine}
          kinds={Object.fromEntries(machines.map((m) => [m.id, m.kind]))}
          setup={setup}
          runId={item}
          open={(id) => (location.hash = id ? `train/${encodeURIComponent(id)}` : "train")}
          watching={brain?.id ?? null}
          watch={watch}
        />
      )}
    </div>
  );
}

function Detail({ status, running }: { status: Status; running: boolean }) {
  if (status.state === "lost")
    return <p className="detail">Check that the Robot Brain Lab window is still open. Trying again every second.</p>;
  if (!running) return <p className="detail">This takes a few seconds.</p>;
  const slow = !status.paused && status.speed !== undefined && status.speed < 0.9;
  return (
    <p className="detail">
      <Reading value={Math.abs(status.walking_speed ?? 0).toFixed(2)} unit=" m/s" />
      <Reading value={((status.height ?? 0) * 100).toFixed(0)} unit=" cm high" />
      <Reading value={(status.tilt_degrees ?? 0).toFixed(0)} unit="° tilt" />
      {slow && <span>Running at {Math.round(status.speed! * 100)}% speed: this computer is busy</span>}
    </p>
  );
}

const Reading = ({ value, unit }: { value: string; unit: string }) => (
  <span>
    <b>{value}</b>
    {unit}
  </span>
);

const SPEEDS = [
  ["Back", -0.5],
  ["Stop", 0],
  ["Go", 0.5],
  ["Fast", 1],
] as const;
const TURNS = [
  ["Left", 0.5],
  ["Straight", 0],
  ["Right", -0.5],
] as const;
const HEIGHTS = [
  ["Low", 0.5],
  ["Middle", 1],
  ["High", 1.8],
] as const;

function Steering({ status, machine, send }: { status: Status; machine: Machine; send: (m: Message) => void }) {
  const [forward, , turn] = status.asked ?? [0, 0, 0];
  if (!status.brain?.steers) return <p className="soft steering">This brain can't be steered.</p>;
  return (
    <div className="steering">
      <Choice name="Speed" options={SPEEDS} value={forward} onChange={(v) => send({ steer: [v, 0, turn] })} />
      <Choice name="Turn" options={TURNS} value={turn} onChange={(v) => send({ steer: [forward, 0, v] })} />
      {machine.kind === "rotors" && (
        <Choice name="Height" options={HEIGHTS} value={status.target_height ?? 1} onChange={(v) => send({ height: v })} />
      )}
    </div>
  );
}

/** The machine from above, facing up. A foot or wheel lights when it touches the ground. */
function FeetMap({ names, down }: { names: string[]; down: boolean[] }) {
  const count = down.filter(Boolean).length;
  return (
    <figure className="feet">
      <svg viewBox="0 0 72 86" role="img" aria-label={`${count} of ${names.length} touching the ground`}>
        <title>What is touching the ground</title>
        <rect x="23" y="12" width="26" height="62" rx="9" className="body" />
        <circle cx="36" cy="8" r="7" className="body" />
        {names.map((name, i) => (
          <circle
            key={name}
            cx={name.includes("right") ? 58 : 14}
            cy={name.includes("front") ? 16 : 70}
            r="9"
            className={down[i] ? "foot down" : "foot"}
          />
        ))}
      </svg>
    </figure>
  );
}

const PARTS = {
  legs: "The yellow dots show which feet touch the ground. When a dog walks, diagonal pairs take turns.",
  wheels: "The wheels can't steer. It turns by spinning one side faster than the other.",
  rotors: "Each rotor only pushes. It tilts to move, and spins some rotors faster to turn. Air drag isn't simulated.",
};

function About({ machine }: { machine: Machine }) {
  return (
    <details>
      <summary>What am I looking at?</summary>
      <p>
        This is a simulated {machine.name}. A physics engine works out gravity, weight and contact 200 times a second,
        and this page draws the result live.
      </p>
      <p>
        Its <dfn title="Engineers call the brain a policy or controller">brain</dfn> senses the body, and sends the{" "}
        {machine.motors} motors new orders 50 times a second. A trained brain was never told how to move. It worked that
        out by practising.
      </p>
      <p>{PARTS[machine.kind]}</p>
      <p>Small squares on the mat are 10 cm wide. Drag to look around and scroll to zoom.</p>
      <p>A simulation is not a real robot, and real ones behave differently.</p>
    </details>
  );
}
