/** The live 3D view, with everything that lies over it. */
import { useEffect, useRef, useState, type RefObject } from "react";
import { complain, IconButton, Menu, MenuItem, Notice, say } from "./ui";
import { Icon } from "./icons";
import { drawing } from "./pace";
import { happened, isRunning, send, useStatus } from "./store";
import type { Layers, Viewer } from "./viewer";

const CLIP_SECONDS = 60;

export function save(blob: Blob, name: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}

const stamp = () => new Date().toLocaleString("sv").replace(/[ :]/g, "-").slice(0, 16);

interface Props {
  host: RefObject<HTMLDivElement | null>;
  viewer: RefObject<Viewer | null>;
  problem: string | null;
}

export function View({ host, viewer, problem }: Props) {
  const running = useStatus(isRunning);
  const paused = useStatus((s) => s.paused && isRunning(s));
  const [layers, setLayers] = useState<Layers>({ motion: true, trail: true, grid: true });
  const show = (part: Partial<Layers>) => {
    const next = { ...layers, ...part };
    setLayers(next);
    if (viewer.current) viewer.current.layers = next;
  };
  const picture = () =>
    viewer.current?.picture().then((blob) => {
      if (!blob) return complain("The picture could not be made.");
      save(blob, `robot-${stamp()}.jpg`);
      say("Saved the picture to your downloads.");
      happened("picture");
    }, complain);

  return (
    <div className={paused ? "stage paused" : "stage"}>
      <div className="view" ref={host} role="img" aria-label="Live 3D view of the robot" />
      <Tags viewer={viewer} />
      <State problem={problem} />
      <div className="tools" role="toolbar" aria-label="The view">
        <IconButton
          icon={paused ? "play" : "pause"}
          label={paused ? "Resume" : "Pause"}
          keys="Space"
          disabled={!running}
          onClick={() => send({ command: paused ? "resume" : "pause" })}
        />
        <IconButton
          icon="arrow_reset"
          label="Restart"
          keys="R"
          disabled={!running}
          onClick={() => send({ command: "restart" })}
        />
        <span className="split" />
        <IconButton icon="target" label="Centre the view" keys="F" onClick={() => viewer.current?.look()} />
        <Menu button={{ icon: "layer", label: "Look from and show", className: "extra-tool" }}>
          <MenuItem onClick={() => viewer.current?.look("front")}>From the front</MenuItem>
          <MenuItem onClick={() => viewer.current?.look("side")}>From the side</MenuItem>
          <MenuItem onClick={() => viewer.current?.look("top")}>From above</MenuItem>
          <MenuItem onClick={() => viewer.current?.look("road")}>From behind</MenuItem>
          <hr />
          <Tick label="Asked and actual path" on={layers.motion} set={(motion) => show({ motion })} />
          <Tick label="Where it has been" on={layers.trail} set={(trail) => show({ trail })} />
          <Tick label="Grid, 10 cm squares" on={layers.grid} set={(grid) => show({ grid })} />
        </Menu>
        <span className="split extra-tool" />
        <IconButton icon="camera" label="Save a picture" className="extra-tool" onClick={() => void picture()} />
        <Recorder viewer={viewer} />
      </div>
      <Axes viewer={viewer} />
    </div>
  );
}

const Tick = ({ label, on, set }: { label: string; on: boolean; set: (on: boolean) => void }) => (
  <label>
    <input type="checkbox" className="box" checked={on} onChange={(e) => set(e.target.checked)} />
    {label}
  </label>
);

/** What the robot is doing, in words. */
function State({ problem }: { problem: string | null }) {
  const { state, message, trouble } = useStatus((s) => ({
    state: problem ? "stopped" : s.paused && isRunning(s) ? "paused" : s.state,
    message: problem ?? (s.paused && isRunning(s) ? "Paused" : s.message),
    trouble: s.problem,
  }));
  const slow = useStatus((s) =>
    isRunning(s) && !s.paused && s.speed !== undefined && s.speed < 0.9 ? Math.round(s.speed * 10) * 10 : null,
  );
  return (
    <div className="state">
      <p role="status" className={state}>
        <i />
        {message}
      </p>
      {state === "lost" && <p className="small soft">Check that the Robot Brain Lab window is still open. Trying again every second.</p>}
      <FlagScore />
      {slow !== null && <p className="small soft">Running at {slow}% speed, because this computer is busy.</p>}
      {trouble && <Notice kind="bad">{trouble}</Notice>}
    </div>
  );
}

/** How often it got to the flag, and how fast. */
function FlagScore() {
  const flag = useStatus((s) => (s.flag ? { ...s.flag, distance: Math.round(s.flag.distance * 10) / 10 } : null));
  if (!flag) return null;
  return (
    <p className="small flag-score">
      <span>{flag.distance.toFixed(1)} m to the flag</span>
      {flag.tries > 0 && (
        <span className="soft">
          reached {flag.reached} of {flag.tries}
          {flag.best !== null && `, best ${flag.best.toFixed(1)} s`}
        </span>
      )}
    </p>
  );
}

/** Names over the two robots in the Arena. */
function Tags({ viewer }: { viewer: RefObject<Viewer | null> }) {
  const mine = useStatus((s) => s.brain?.label ?? "");
  const rival = useStatus((s) => s.rival?.brain?.label ?? null);
  const tags = [useRef<HTMLDivElement>(null), useRef<HTMLDivElement>(null)];
  useEffect(() => {
    if (rival === null || !viewer.current) return;
    const view = viewer.current;
    view.onFrame = () =>
      tags.forEach(({ current: tag }, i) => {
        const at = view.tag(i);
        if (!tag) return;
        tag.style.visibility = at ? "visible" : "hidden";
        // Never behind the buttons at the top
        if (at) tag.style.transform = `translate(${at.x.toFixed(1)}px, ${Math.max(76, at.y).toFixed(1)}px) translate(-50%, -100%)`;
      });
    return () => void (view.onFrame = null);
  }, [rival === null]);
  if (rival === null) return null;
  return (
    <>
      <div className="tag a" ref={tags[0]}>
        <b>A</b> {mine}
      </div>
      <div className="tag b" ref={tags[1]}>
        <b>B</b> {rival}
        <IconButton icon="dismiss" label="Take robot B away" onClick={() => send({ rival: null })} />
      </div>
    </>
  );
}

const AXES = [
  ["x", "front"],
  ["y", "side"],
  ["z", "top"],
] as const;

/** Which way is x, y and z. A click looks along that line. */
function Axes({ viewer }: { viewer: RefObject<Viewer | null> }) {
  const box = useRef<SVGSVGElement>(null);
  useEffect(() => {
    let seen = "";
    return drawing(() => {
      const camera = viewer.current?.camera;
      if (!camera || !box.current) return;
      const m = camera.matrixWorldInverse.elements;
      const now = [m[0], m[1], m[4], m[5], m[8], m[9]].map((v) => v!.toFixed(2)).join();
      if (now === seen) return;
      seen = now;
      const groups = [...box.current.children] as SVGGElement[];
      groups.forEach((g) => {
        const i = Number(g.dataset.axis);
        const [x, y] = [m[4 * i]! * 26, -m[4 * i + 1]! * 26];
        const [line, dot] = [g.children[0]!, g.children[1]!];
        line.setAttribute("x2", String(x));
        line.setAttribute("y2", String(y));
        dot.setAttribute("transform", `translate(${x} ${y})`);
      });
    });
  }, []);
  return (
    <svg className="axes" viewBox="-34 -34 68 68" ref={box} aria-hidden="true">
      {AXES.map(([name, side], i) => (
        <g key={name} data-axis={i} onClick={() => viewer.current?.look(side, { yaw: 0 })}>
          <line x1="0" y1="0" />
          <g>
            <circle r="8" />
            <text textAnchor="middle" dy="4">
              {name}
            </text>
          </g>
        </g>
      ))}
    </svg>
  );
}

/** Films the view. The film is made here and goes straight to the downloads. */
function Recorder({ viewer }: { viewer: RefObject<Viewer | null> }) {
  const [since, setSince] = useState<number | null>(null);
  const [passed, setPassed] = useState(0);
  const recorder = useRef<MediaRecorder | null>(null);
  useEffect(() => {
    if (since === null) return;
    const timer = setInterval(() => {
      const now = Math.floor((performance.now() - since) / 1000);
      setPassed(now);
      if (now >= CLIP_SECONDS) recorder.current?.stop();
    }, 250);
    return () => clearInterval(timer);
  }, [since]);
  const start = () => {
    try {
      const type = ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
      const made = new MediaRecorder(viewer.current!.stream(), { mimeType: type, videoBitsPerSecond: 12_000_000 });
      const parts: Blob[] = [];
      made.ondataavailable = (e) => parts.push(e.data);
      made.onstop = () => {
        setSince(null);
        save(new Blob(parts, { type: made.mimeType }), `robot-${stamp()}.${made.mimeType.includes("mp4") ? "mp4" : "webm"}`);
        say("Saved the clip to your downloads.");
        happened("clip");
      };
      made.start();
      recorder.current = made;
      setPassed(0);
      setSince(performance.now());
    } catch (e) {
      complain(e);
    }
  };
  if (since === null) return <IconButton icon="record" label="Record a clip" className="extra-tool" onClick={start} />;
  return (
    <button type="button" className="button recording" onClick={() => recorder.current?.stop()} data-tip="Stop and save the clip">
      <Icon name="stop-filled" size={16} />
      <span>0:{String(passed).padStart(2, "0")}</span>
    </button>
  );
}
