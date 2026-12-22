import { useEffect, useRef, useState } from "react";
import { Live, type Status } from "./live";
import { Viewer, type Scene } from "./viewer";

const STARTING: Status = { state: "starting", message: "Starting the simulation", paused: false, time: 0 };

export function App() {
  const host = useRef<HTMLDivElement>(null);
  const live = useRef<Live | null>(null);
  const viewer = useRef<Viewer | null>(null);
  const [status, setStatus] = useState(STARTING);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    const connection = new Live(setStatus);
    live.current = connection;
    let view: Viewer | null = null;
    try {
      view = new Viewer(host.current!, connection.buffer);
      viewer.current = view;
      fetch("/api/scene")
        .then((r) => {
          if (!r.ok) throw new Error("The robot's shape did not load");
          return r.json() as Promise<Scene>;
        })
        .then((scene) => view!.load(scene))
        .catch((e: Error) => setProblem(`${e.message}. Reload the page to try again.`));
    } catch {
      setProblem("This browser can't draw 3D. Turn on hardware acceleration in its settings, then reload.");
    }
    return () => {
      connection.close();
      view?.dispose();
    };
  }, []);

  const running = !["starting", "stopped", "lost"].includes(status.state);
  return (
    <>
      <div className="view" ref={host} role="img" aria-label="Live 3D view of the robot" />
      <header>
        <h1>Robot Brain Lab</h1>
        <About />
      </header>
      <main className={status.paused ? "panel paused" : "panel"}>
        <div>
          <p className="message" role="status">
            {problem ?? (running && status.paused ? "Paused" : status.message)}
          </p>
          <Detail status={status} running={running} />
        </div>
        {running && <FeetMap down={status.feet_down ?? []} />}
        <div className="controls">
          <button
            className="main"
            disabled={!running}
            onClick={() => live.current?.send(status.paused ? "resume" : "pause")}
          >
            {status.paused ? "Resume" : "Pause"}
          </button>
          <button disabled={!running} onClick={() => live.current?.send("restart")}>
            Restart
          </button>
          <button onClick={() => viewer.current?.centre()}>Centre view</button>
        </div>
      </main>
    </>
  );
}

function Detail({ status, running }: { status: Status; running: boolean }) {
  if (status.state === "lost")
    return <p className="detail">Check that the Robot Brain Lab window is still open. Trying again every second.</p>;
  if (!running) return <p className="detail">This takes a few seconds.</p>;
  const slow = !status.paused && status.speed !== undefined && status.speed < 0.9;
  return (
    <p className="detail">
      <Reading value={((status.height ?? 0) * 100).toFixed(1)} unit=" cm high" />
      <Reading value={(status.tilt_degrees ?? 0).toFixed(1)} unit="° tilt" />
      <Reading value={status.time.toFixed(1)} unit=" s simulated" />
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
        <rect x="23" y="12" width="26" height="62" rx="9" className="body" />
        <circle cx="36" cy="8" r="7" className="body" />
        {feet.map((f, i) => (
          <circle key={f.name} cx={f.x} cy={f.y} r="9" className={down[i] ? "foot down" : "foot"}>
            <title>{`${f.name}: ${down[i] ? "on the ground" : "in the air"}`}</title>
          </circle>
        ))}
      </svg>
      <figcaption>Feet touching the ground</figcaption>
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
        Its <dfn title="Engineers call the brain a policy or controller">brain</dfn> senses the 12 joints and
        sends the motors new targets 50 times a second. This first brain follows one fixed rule: if a joint
        sags, push back. It hasn't learned anything yet.
      </p>
      <p>Small squares on the mat are 10 cm wide. Drag to look around and scroll to zoom.</p>
      <p>A simulation is not a real robot, and real ones behave differently.</p>
    </details>
  );
}
