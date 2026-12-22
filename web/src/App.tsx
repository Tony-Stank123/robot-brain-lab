import { useCallback, useEffect, useRef, useState } from "react";
import { ask, type Setup } from "./api";
import { Live, type Message, type Status } from "./live";
import { Train } from "./Train";
import { Viewer, type Scene } from "./viewer";

const STARTING: Status = { state: "starting", message: "Starting the simulation", paused: false, time: 0 };

/** The address says which screen is open: #watch, #train or #train/<run>. */
function usePlace() {
  const read = () => location.hash.slice(1).split("/");
  const [place, setPlace] = useState(read);
  useEffect(() => {
    const update = () => setPlace(read());
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  return { training: place[0] === "train", run: place[1] ? decodeURIComponent(place[1]) : null };
}

export function App() {
  const host = useRef<HTMLDivElement>(null);
  const live = useRef<Live | null>(null);
  const viewer = useRef<Viewer | null>(null);
  const [status, setStatus] = useState(STARTING);
  const [problem, setProblem] = useState<string | null>(null);
  const [setup, setSetup] = useState<Setup | null>(null);
  const { training, run } = usePlace();
  const send = useCallback((message: Message) => live.current?.send(message), []);
  const watch = useCallback((brain: string) => send({ brain }), [send]);

  useEffect(() => {
    const connection = new Live(setStatus);
    live.current = connection;
    ask<Setup>("goals").then(setSetup, (e: Error) => setProblem(e.message));
    let view: Viewer | null = null;
    try {
      view = new Viewer(host.current!, connection.buffer);
      viewer.current = view;
      ask<Scene>("scene")
        .then((scene) => view!.load(scene))
        .catch((e: Error) => setProblem(`${e.message} Reload the page to try again.`));
    } catch {
      setProblem("This browser can't draw 3D. Turn on hardware acceleration in its settings, then reload.");
    }
    return () => {
      connection.close();
      view?.dispose();
    };
  }, []);

  const running = !["starting", "stopped", "lost"].includes(status.state);
  const brain = status.brain;
  return (
    <div className={training ? "app training" : "app"}>
      <header>
        <h1>Robot Brain Lab</h1>
        <nav>
          <a href="#watch" aria-current={training ? undefined : "page"}>
            Watch
          </a>
          <a href="#train" aria-current={training ? "page" : undefined}>
            Train
          </a>
        </nav>
        <About />
      </header>
      <div className="view" ref={host} role="img" aria-label="Live 3D view of the robot" />
      <main className={status.paused ? "panel paused" : "panel"}>
        <div>
          <p className="message" role="status">
            {problem ?? (running && status.paused ? "Paused" : status.message)}
          </p>
          <Detail status={status} running={running} />
          {status.problem && <p className="warning">{status.problem}</p>}
          {running && brain && (
            <p className="brain">
              Brain:{" "}
              <dfn
                title={
                  brain.id === "walker"
                    ? setup?.pretrained
                    : brain.learned
                      ? "A neural network trained on this computer"
                      : "One fixed rule: if a joint sags, push back. It hasn't learned anything"
                }
              >
                {brain.label}
              </dfn>
              {brain.id !== "walker" && (
                <button className="link" onClick={() => watch("walker")}>
                  Use the pre-trained one
                </button>
              )}
              {brain.id === "walker" && (
                <button className="link" onClick={() => watch("stand")}>
                  Swap in one that only stands
                </button>
              )}
            </p>
          )}
        </div>
        {running && <Steering status={status} send={send} />}
        {running && <FeetMap down={status.feet_down ?? []} />}
        <div className="controls">
          <button
            className={training ? "" : "main"}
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
      {training && (
        <Train
          setup={setup}
          runId={run}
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
  ["Walk", 0.5],
  ["Fast", 1],
] as const;
const TURNS = [
  ["Left", 0.5],
  ["Straight", 0],
  ["Right", -0.5],
] as const;

function Steering({ status, send }: { status: Status; send: (m: Message) => void }) {
  const [forward, , turn] = status.asked ?? [0, 0, 0];
  if (!status.brain?.learned) return <p className="soft steering">This brain can't be steered.</p>;
  return (
    <div className="steering">
      <Choice name="Speed" options={SPEEDS} value={forward} onChange={(v) => send({ steer: [v, 0, turn] })} />
      <Choice name="Turn" options={TURNS} value={turn} onChange={(v) => send({ steer: [forward, 0, v] })} />
    </div>
  );
}

interface ChoiceProps {
  name: string;
  options: readonly (readonly [string, number])[];
  value: number;
  onChange: (value: number) => void;
}

function Choice({ name, options, value, onChange }: ChoiceProps) {
  return (
    <fieldset className="choice">
      <legend>{name}</legend>
      {options.map(([label, v]) => (
        <label key={label}>
          <input type="radio" name={name} checked={value === v} onChange={() => onChange(v)} />
          <span>{label}</span>
        </label>
      ))}
    </fieldset>
  );
}

/** The robot from above, facing up. A foot lights when it touches the ground. */
function FeetMap({ down }: { down: boolean[] }) {
  // Order sent by the engine: front right, front left, rear right, rear left
  const feet = [
    { name: "Front right", x: 58, y: 16 },
    { name: "Front left", x: 14, y: 16 },
    { name: "Rear right", x: 58, y: 70 },
    { name: "Rear left", x: 14, y: 70 },
  ];
  const count = down.filter(Boolean).length;
  return (
    <figure className="feet">
      <svg viewBox="0 0 72 86" role="img" aria-label={`${count} of 4 feet on the ground`}>
        <title>Feet touching the ground</title>
        <rect x="23" y="12" width="26" height="62" rx="9" className="body" />
        <circle cx="36" cy="8" r="7" className="body" />
        {feet.map((f, i) => (
          <circle key={f.name} cx={f.x} cy={f.y} r="9" className={down[i] ? "foot down" : "foot"} />
        ))}
      </svg>
    </figure>
  );
}

function About() {
  return (
    <details>
      <summary>What am I looking at?</summary>
      <p>
        This is a simulated Unitree Go1 robot dog. A physics engine works out gravity, weight and contact 200
        times a second, and this page draws the result live.
      </p>
      <p>
        Its <dfn title="Engineers call the brain a policy or controller">brain</dfn> senses the body and the 12
        joints, and sends the motors new targets 50 times a second. Nobody told it how to move its legs. It worked
        that out by practising.
      </p>
      <p>The yellow dots show which feet touch the ground. When it walks, diagonal pairs take turns.</p>
      <p>Small squares on the mat are 10 cm wide. Drag to look around and scroll to zoom.</p>
      <p>A simulation is not a real robot, and real ones behave differently.</p>
    </details>
  );
}
