/** The instruments under the 3D view: steer the robot, and see what it does with your orders. */
import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from "react";
import type { Machine } from "./api";
import type { FrameBuffer } from "./frames";
import { seconds } from "./live";
import { drawing } from "./pace";
import { getStatus, isRunning, send, telemetry, useStatus } from "./store";
import { contacts, type Sample } from "./telemetry";
import { Button } from "./ui";

const WINDOW = 10; // seconds shown
const LAG = 0.12; // measurements arrive ten times a second, so draw a moment behind them
const LEFT = 34; // room for the numbers beside a chart

const colour = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function Strip({ machine, buffer }: { machine: Machine; buffer: FrameBuffer | null }) {
  const seeks = useStatus((s) => !!s.flag?.seeks);
  const steers = useStatus((s) => isRunning(s) && !!s.brain?.steers) && !seeks;
  const second = {
    legs: <Steps machine={machine} buffer={buffer} />,
    wheels: <Turning machine={machine} buffer={buffer} />,
    rotors: <Height buffer={buffer} />,
  }[machine.kind];
  return (
    <section className="strip" aria-label="Controls and measurements">
      <div className="strip-row">
        <DrivePad machine={machine} steers={steers} seeks={seeks} />
        <Speed machine={machine} buffer={buffer} seeks={seeks} />
        {machine.kind === "legs" && machine.feet.length !== 4 ? <Turning machine={machine} buffer={buffer} /> : second}
        <Numbers />
      </div>
    </section>
  );
}

/** Steer by dragging, or by holding the arrow keys. */
function DrivePad({ machine, steers, seeks }: { machine: Machine; steers: boolean; seeks: boolean }) {
  const [fast, , sharp] = machine.steer_limits;
  const asked = useStatus((s) => s.asked ?? [0, 0, 0]);
  const wanted = useStatus((s) => s.target_height ?? 1);
  const [held, setHeld] = useState<[number, number] | null>(null);
  const pad = useRef<HTMLDivElement>(null);
  const [forward, turn] = held ?? ([asked[0], asked[2]] as [number, number]);
  const steer = (f: number, t: number) => send({ steer: [Number(f.toFixed(2)), 0, Number(t.toFixed(2))] });
  useKeys(steers, fast, sharp, steer);

  const drag = (e: PointerEvent) => {
    const box = pad.current!.getBoundingClientRect();
    const part = (at: number, from: number, size: number) => {
      const v = Math.max(-1, Math.min(1, (2 * (at - from)) / size - 1)) * 1.12; // the knob stays inside the pad
      return Math.abs(v) < 0.1 ? 0 : Math.max(-1, Math.min(1, v));
    };
    const next: [number, number] = [-part(e.clientY, box.top, box.height) * fast, -part(e.clientX, box.left, box.width) * sharp];
    setHeld(next);
    steer(...next);
  };
  const moving = forward !== 0 || turn !== 0;
  return (
    <div className={steers ? "drive" : "drive off"}>
      <div
        className="pad"
        ref={pad}
        data-tip={
          steers
            ? "Drag to drive, or hold the arrow keys. Shift goes faster"
            : seeks
              ? "It finds its own way to the flag. Move the flag on the World screen"
              : "This brain can't be steered"
        }
        onPointerDown={(e) => {
          if (!steers) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          drag(e);
        }}
        onPointerMove={(e) => held && drag(e)}
        onPointerUp={() => setHeld(null)}
        onPointerCancel={() => setHeld(null)}
        onDoubleClick={() => steers && steer(0, 0)}
      >
        <label className="hidden">
          Speed ahead
          <input type="range" min={-fast} max={fast} step={0.05} value={forward} disabled={!steers} onChange={(e) => steer(Number(e.target.value), turn)} />
        </label>
        <label className="hidden">
          Turning, to the left
          <input type="range" min={-sharp} max={sharp} step={0.05} value={turn} disabled={!steers} onChange={(e) => steer(forward, Number(e.target.value))} />
        </label>
        <span className="knob" style={{ left: `${50 - (turn / sharp) * 40}%`, top: `${50 - (forward / fast) * 40}%` }} />
        {!moving && <span className="pad-note">{steers ? "Drag to drive" : seeks ? "Follows the flag" : "Can't be steered"}</span>}
      </div>
      {machine.kind === "rotors" && (
        <label className="lift" data-tip="How high it flies">
          <span className="hidden">Height in metres</span>
          <input type="range" min={0.4} max={2} step={0.1} value={wanted} disabled={!steers} style={{ "--fill": `${((wanted - 0.4) / 1.6) * 100}%` } as React.CSSProperties} onChange={(e) => send({ height: Number(e.target.value) })} />
        </label>
      )}
      {moving && steers && (
        <Button small onClick={() => steer(0, 0)}>
          Stop
        </Button>
      )}
    </div>
  );
}

const ARROWS: Record<string, [number, number]> = { ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, 1], ArrowRight: [0, -1] };

/** Typing in a field, or moving something with the arrows, is not driving. */
export const isTyping = (e: KeyboardEvent) =>
  e.defaultPrevented ||
  (e.target instanceof Element && !!e.target.closest("input, textarea, select, [contenteditable], [data-own-keys], dialog, .menu"));

function useKeys(on: boolean, fast: number, sharp: number, steer: (f: number, t: number) => void) {
  const latest = useRef(steer);
  latest.current = steer;
  useEffect(() => {
    if (!on) return;
    const down = new Set<string>();
    const drive = (shift: boolean) => {
      const [f, t] = [...down].reduce(([a, b], k) => [a + ARROWS[k]![0], b + ARROWS[k]![1]], [0, 0]);
      latest.current(f! * fast * (shift ? 1 : 0.5), t! * sharp);
    };
    const press = (e: KeyboardEvent) => {
      if (!(e.key in ARROWS) || e.ctrlKey || e.altKey || e.metaKey || isTyping(e)) return;
      e.preventDefault();
      if (e.repeat && down.has(e.key)) return;
      down.add(e.key);
      drive(e.shiftKey);
    };
    const lift = (e: KeyboardEvent) => {
      if (e.key === "Shift" && down.size) drive(false);
      if (down.delete(e.key)) drive(e.shiftKey);
    };
    const away = () => {
      if (!down.size) return;
      down.clear();
      drive(false);
    };
    addEventListener("keydown", press);
    addEventListener("keyup", lift);
    addEventListener("blur", away);
    return () => {
      removeEventListener("keydown", press);
      removeEventListener("keyup", lift);
      removeEventListener("blur", away);
    };
  }, [on, fast, sharp]);
}

type Paint = (c: CanvasRenderingContext2D, width: number, height: number, now: number) => void;

/** One loop draws every chart, and only when something has moved. */
function useDrawn(paint: Paint, buffer: FrameBuffer | null) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const latest = useRef(paint);
  latest.current = paint;
  useEffect(() => {
    if (!buffer) return;
    let seen = "";
    return drawing(() => {
      const el = canvas.current!;
      const { clientWidth: w, clientHeight: h } = el;
      if (!w || !h) return;
      const last = telemetry[0].samples.at(-1)?.time ?? 0;
      const now = Math.min(buffer.clock(seconds()) - LAG, last);
      const key = `${now.toFixed(3)} ${w} ${h} ${last} ${document.documentElement.dataset.theme}`;
      if (key === seen) return;
      seen = key;
      const scale = devicePixelRatio;
      if (el.width !== Math.round(w * scale) || el.height !== Math.round(h * scale)) {
        el.width = Math.round(w * scale);
        el.height = Math.round(h * scale);
      }
      const c = el.getContext("2d")!;
      c.setTransform(scale, 0, 0, scale, 0, 0);
      c.clearRect(0, 0, w, h);
      c.font = `12px "Mona Sans Variable", "Segoe UI", sans-serif`;
      c.textBaseline = "middle";
      latest.current(c, w, h, now);
    });
  }, [buffer]);
  return canvas;
}

/** Faint lines every two seconds, which move along with the measurements. */
function rulings(c: CanvasRenderingContext2D, x: (t: number) => number, now: number, height: number) {
  c.fillStyle = colour("--line");
  for (let t = Math.ceil((now - WINDOW) / 2) * 2; t <= now; t += 2) if (t >= 0) c.fillRect(Math.round(x(t)), 0, 1, height);
}

interface ScopeProps {
  title: ReactNode;
  label: string;
  buffer: FrameBuffer | null;
  read: (s: Sample) => number;
  asked: ((s: Sample) => number) | null; // null when nobody asks for anything
  range: (values: number[]) => [low: number, high: number];
  ticks: number[];
}

function Scope({ title, label, buffer, read, asked, range, ticks }: ScopeProps) {
  const canvas = useDrawn((c, w, h, now) => {
    const [mine, rival] = telemetry.map((t) => t.samples.filter((s) => s.time >= now - WINDOW - 0.1 && s.time <= now + 0.01));
    const [low, high] = range([...mine!.map(read), ...(asked ? mine!.map(asked) : []), ...rival!.map(read)]);
    const x = (t: number) => LEFT + ((t - now + WINDOW) / WINDOW) * (w - LEFT - 4);
    const y = (v: number) => 6 + ((high - v) / (high - low)) * (h - 12);
    rulings(c, x, now, h);
    for (const t of ticks.filter((t) => t >= low && t <= high && (high < 1.8 || Number.isInteger(t)))) {
      c.fillStyle = colour(t === 0 ? "--edge" : "--line");
      c.fillRect(LEFT, Math.round(y(t)), w - LEFT, 1);
      c.fillStyle = colour("--faint");
      c.textAlign = "right";
      c.fillText(String(t), LEFT - 8, y(t));
    }
    const line = (rows: Sample[], value: (s: Sample) => number, stroke: string, width: number, dash: number[] = []) => {
      c.beginPath();
      rows.forEach((s, i) => c[i ? "lineTo" : "moveTo"](x(s.time), y(value(s))));
      c.strokeStyle = stroke;
      c.lineWidth = width;
      c.lineJoin = "round";
      c.setLineDash(dash);
      c.stroke();
      c.setLineDash([]);
    };
    c.save();
    c.beginPath();
    c.rect(LEFT, 0, w - LEFT, h);
    c.clip();
    if (asked) line(mine!, asked, colour("--soft"), 1.5, [5, 4]);
    line(rival!, read, colour("--s1"), 2);
    line(mine!, read, colour("--s0"), 2);
    c.restore();
  }, buffer);
  return (
    <figure className="scope">
      <figcaption>{title}</figcaption>
      <canvas ref={canvas} role="img" aria-label={label} />
    </figure>
  );
}

const Key = ({ of }: { of: "a" | "asked" }) => <i className={`key ${of}`} />;
const Lane = ({ of }: { of: "a" | "b" }) => <b className={`lane small ${of}`}>{of.toUpperCase()}</b>;

function Speed({ machine, buffer, seeks }: { machine: Machine; buffer: FrameBuffer | null; seeks: boolean }) {
  const speed = useStatus((s) => (s.walking_speed ?? 0).toFixed(2));
  const asked = useStatus((s) => (s.asked?.[0] ?? 0).toFixed(2));
  const rival = useStatus((s) => (s.rival ? (s.rival.walking_speed ?? 0).toFixed(2) : null));
  const fast = machine.steer_limits[0];
  return (
    <Scope
      title={
        <>
          <b>Speed</b>
          <span className="number">
            {rival === null ? <Key of="a" /> : <Lane of="a" />}
            {tidy(speed)} m/s
          </span>
          {rival !== null && (
            <span className="number">
              <Lane of="b" />
              {tidy(rival)} m/s
            </span>
          )}
          {!seeks && (
            <span className="asked">
              <Key of="asked" />
              asked {asked}
            </span>
          )}
        </>
      }
      label={`Speed over the last ${WINDOW} seconds${seeks ? "" : ", against what you asked for"}`}
      buffer={buffer}
      read={(s) => s.speed}
      asked={seeks ? null : (s) => s.asked}
      range={(v) => [v.some((x) => x < -0.15) ? -1.1 * fast : -0.12, Math.max(1.12 * fast, 1.08 * Math.max(...v))]}
      ticks={[-1, -0.5, 0, 0.5, 1, 2, 3, 4, 6, 8]}
    />
  );
}

/** Minus zero looks like a mistake. */
const tidy = (text: string) => (Number(text) === 0 ? text.replace("-", "") : text);

function Turning({ machine, buffer }: { machine: Machine; buffer: FrameBuffer | null }) {
  const turning = useStatus((s) => (s.turning ?? 0).toFixed(2));
  const asked = useStatus((s) => (s.asked?.[2] ?? 0).toFixed(2));
  const sharp = machine.steer_limits[2];
  return (
    <Scope
      title={
        <>
          <b>Turning</b>
          <span className="number">
            <Key of="a" />
            {tidy(turning)} rad/s
          </span>
          <span className="asked">
            <Key of="asked" />
            asked {asked}
          </span>
        </>
      }
      label={`Turning over the last ${WINDOW} seconds. Up is to the left`}
      buffer={buffer}
      read={(s) => s.turning}
      asked={(s) => s.turn}
      range={() => [-1.25 * sharp, 1.25 * sharp]}
      ticks={sharp > 0.7 ? [-1, 0, 1] : [-0.5, 0, 0.5]}
    />
  );
}

function Height({ buffer }: { buffer: FrameBuffer | null }) {
  const height = useStatus((s) => (s.height ?? 0).toFixed(2));
  const asked = useStatus((s) => (s.target_height ?? 0).toFixed(2));
  return (
    <Scope
      title={
        <>
          <b>Height</b>
          <span className="number">
            <Key of="a" />
            {height} m
          </span>
          <span className="asked">
            <Key of="asked" />
            asked {asked}
          </span>
        </>
      }
      label={`Height over the last ${WINDOW} seconds, against what you asked for`}
      buffer={buffer}
      read={(s) => s.height}
      asked={(s) => s.wanted}
      range={() => [-0.1, 2.3]}
      ticks={[0, 1, 2]}
    />
  );
}

/** When each foot is on the ground. Walking is a pattern in time, and this is how engineers draw it. */
function Steps({ machine, buffer }: { machine: Machine; buffer: FrameBuffer | null }) {
  const down = useStatus((s) => s.feet_down?.filter(Boolean).length ?? 0);
  const order = machine.feet
    .map((name, i) => ({ i, name: name[0]!.toUpperCase() + name.slice(1) }))
    .sort((a, b) => Number(b.name.startsWith("Front")) - Number(a.name.startsWith("Front")) || a.name.localeCompare(b.name));
  const canvas = useDrawn((c, w, h, now) => {
    const left = 72;
    const x = (t: number) => left + ((t - now + WINDOW) / WINDOW) * (w - left - 4);
    const row = h / order.length;
    rulings(c, x, now, h);
    const samples = telemetry[0].samples;
    order.forEach(({ i, name }, n) => {
      const middle = row * (n + 0.5);
      c.fillStyle = colour("--faint");
      c.textAlign = "left";
      c.fillText(name, 0, middle);
      c.fillStyle = colour("--line");
      c.fillRect(left, Math.round(middle), w - left, 1);
      c.fillStyle = colour("--s0");
      for (const [from, to] of contacts(samples, i)) {
        const [a, b] = [Math.max(left, x(from)), Math.min(w, x(to))];
        if (b <= a) continue;
        c.beginPath();
        c.roundRect(a, middle - 5, Math.max(1.5, b - a - 1), 10, 2);
        c.fill();
      }
    });
  }, buffer);
  return (
    <figure className="scope steps">
      <figcaption>
        <b>Steps</b>
        <span>
          <Key of="a" />
          foot on the ground, {down} now
        </span>
      </figcaption>
      <canvas ref={canvas} role="img" aria-label={`When each foot touched the ground in the last ${WINDOW} seconds`} />
    </figure>
  );
}

function Numbers() {
  const { height, tilt, time } = useStatus((s) => ({
    height: `${((s.height ?? 0) * 100).toFixed(0)} cm`,
    tilt: `${(s.tilt_degrees ?? 0).toFixed(0)}°`,
    time: `${Math.floor(s.time / 60)}:${String(Math.floor(s.time % 60)).padStart(2, "0")}`,
  }));
  return (
    <dl className="numbers">
      <div>
        <dt>Height</dt>
        <dd>{height}</dd>
      </div>
      <div>
        <dt>Tilt</dt>
        <dd>{tilt}</dd>
      </div>
      <div>
        <dt>Time</dt>
        <dd>{time}</dd>
      </div>
    </dl>
  );
}

/** Space, R and F work everywhere except while typing. */
export function useShortcuts(centre: () => void) {
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.altKey || e.metaKey || e.repeat || isTyping(e)) return;
      const status = getStatus();
      if (e.key === " " && !(e.target instanceof Element && e.target.closest("button, a, summary, [role=button]"))) {
        e.preventDefault();
        if (isRunning(status)) send({ command: status.paused ? "resume" : "pause" });
      } else if (e.key.toLowerCase() === "r") send({ command: "restart" });
      else if (e.key.toLowerCase() === "f") centre();
    };
    addEventListener("keydown", press);
    return () => removeEventListener("keydown", press);
  }, [centre]);
}
