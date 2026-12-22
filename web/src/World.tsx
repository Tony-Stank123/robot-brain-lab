/** The World screen: put objects on a map seen from above. */
import { useCallback, useEffect, useRef, useState } from "react";
import { ask } from "./api";
import { NumberBox, Pick, Warning } from "./ui";

interface Thing {
  kind: string;
  x: number;
  y: number;
  size: number[];
  turn: number;
  movable: boolean;
  mass: number;
}
interface World {
  objects: Thing[];
  grip: number;
  name: string;
}
interface Kind {
  label: string;
  sizes: string[];
  default: number[];
  movable: boolean;
  steps: number;
}
interface Worlds {
  kinds: Record<string, Kind>;
  presets: Record<string, World>;
  saved: Record<string, World>;
  now: World;
}

const LEFT = -2; // metres shown: x from LEFT to LEFT + WIDTH, y from -TALL/2 to TALL/2
const WIDTH = 9;
const TALL = 5;

/** The outline seen from above, before turning: x and y range. */
function outline(t: Thing, kind: Kind): [number, number, number, number] {
  const [a = 0, b = 0] = t.size;
  if (t.kind === "stairs") return [0, -b / 2, a * kind.steps, b];
  if (t.kind === "gate") return [-0.03, -a / 2 - 0.06, 0.06, a + 0.12];
  return [-a / 2, -b / 2, a, b];
}

export function WorldScreen() {
  const [worlds, setWorlds] = useState<Worlds | null>(null);
  const [world, setWorld] = useState<World | null>(null);
  const [picked, setPicked] = useState<number | null>(null);
  const [name, setName] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const timer = useRef(0);

  const load = useCallback(
    () =>
      ask<Worlds>("worlds").then(
        (w) => (setWorlds(w), setWorld((old) => old ?? w.now)),
        (e: Error) => setProblem(e.message),
      ),
    [],
  );
  useEffect(() => void load(), [load]);

  /** Show it straight away on the map, and in the simulation once you stop changing it. */
  const change = (next: World) => {
    setWorld(next);
    setNote(null);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      ask("world", next).then(
        () => setProblem(null),
        (e: Error) => setProblem(e.message),
      );
    }, 350);
  };
  if (!worlds || !world)
    return (
      <aside className="side" aria-label="World">
        <h2>Build a world</h2>
        <Warning>{problem}</Warning>
      </aside>
    );

  const edit = (i: number, part: Partial<Thing>) =>
    change({ ...world, objects: world.objects.map((o, n) => (n === i ? { ...o, ...part } : o)) });
  const add = (kind: string) => {
    const k = worlds.kinds[kind]!;
    const x = Math.min(6, 1.5 + 0.8 * world.objects.length);
    const thing = { kind, x, y: 0, size: [...k.default], turn: 0, movable: false, mass: 1 };
    change({ ...world, objects: [...world.objects, thing] });
    setPicked(world.objects.length);
  };
  const thing = picked === null ? undefined : world.objects[picked];
  const kind = thing && worlds.kinds[thing.kind];
  const all = { ...worlds.presets, ...worlds.saved };

  return (
    <aside className="side" aria-label="World">
      <h2>Build a world</h2>
      <p className="soft">Add things, then drag them on the map. The robot starts at the yellow arrow and faces right.</p>
      <Pick
        label="Start from"
        value=""
        options={[["", "Choose a world"], ...Object.entries(all).map(([k, w]) => [k, w.name || k] as const)]}
        onChange={(k) => {
          if (!all[k]) return;
          change(structuredClone(all[k]));
          setPicked(null);
        }}
      />
      <Map world={world} kinds={worlds.kinds} picked={picked} pick={setPicked} edit={edit} />
      <div className="chips">
        {Object.entries(worlds.kinds).map(([k, v]) => (
          <button key={k} onClick={() => add(k)}>
            Add {v.label.toLowerCase()}
          </button>
        ))}
      </div>
      {thing && kind && (
        <section className="fields" aria-label={`${kind.label} settings`}>
          <h3>{kind.label}</h3>
          <NumberBox label="Ahead (m)" value={thing.x} onChange={(x) => edit(picked!, { x })} />
          <NumberBox label="To the left (m)" value={thing.y} onChange={(y) => edit(picked!, { y })} />
          {kind.sizes.map((s, i) => (
            <NumberBox
              key={s}
              label={`${s[0]!.toUpperCase()}${s.slice(1)} (m)`}
              value={thing.size[i]!}
              min={0.01}
              onChange={(v) => edit(picked!, { size: thing.size.map((old, n) => (n === i ? v : old)) })}
            />
          ))}
          <NumberBox label="Turned (degrees)" step={5} value={thing.turn} onChange={(turn) => edit(picked!, { turn })} />
          {kind.movable && (
            <label className="tick">
              <input
                type="checkbox"
                checked={thing.movable}
                onChange={(e) => edit(picked!, { movable: e.target.checked })}
              />
              Can be pushed
            </label>
          )}
          {thing.movable && (
            <NumberBox label="Weight (kg)" value={thing.mass} min={0.01} onChange={(mass) => edit(picked!, { mass })} />
          )}
          <button
            onClick={() => {
              change({ ...world, objects: world.objects.filter((_, n) => n !== picked) });
              setPicked(null);
            }}
          >
            Remove {kind.label.toLowerCase()}
          </button>
        </section>
      )}
      <Warning>{problem}</Warning>
      <h3>Keep it</h3>
      <p className="soft">A saved world can be used for training too.</p>
      <form
        className="actions"
        onSubmit={(e) => {
          e.preventDefault();
          ask(`worlds/${encodeURIComponent(name.trim())}`, world).then(
            () => {
              setProblem(null);
              setNote(`Saved as ${name.trim()}.`);
              void load();
            },
            (error: Error) => setProblem(error.message),
          );
        }}
      >
        <input aria-label="Name of this world" placeholder="Name of this world" value={name} onChange={(e) => setName(e.target.value)} />
        <button disabled={!name.trim()}>Save</button>
      </form>
      {note && <p role="status">{note}</p>}
    </aside>
  );
}

interface MapProps {
  world: World;
  kinds: Record<string, Kind>;
  picked: number | null;
  pick: (i: number | null) => void;
  edit: (i: number, part: Partial<Thing>) => void;
}

function Map({ world, kinds, picked, pick, edit }: MapProps) {
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{ i: number; dx: number; dy: number } | null>(null);
  const at = (e: React.PointerEvent) => {
    const box = svg.current!.getBoundingClientRect();
    return {
      x: LEFT + ((e.clientX - box.left) / box.width) * WIDTH,
      y: TALL / 2 - ((e.clientY - box.top) / box.height) * TALL,
    };
  };
  const snap = (v: number) => Math.round(v * 20) / 20;
  return (
    <svg
      ref={svg}
      className="map"
      viewBox={`${LEFT} ${-TALL / 2} ${WIDTH} ${TALL}`}
      role="group"
      aria-label="Map from above"
      onPointerDown={() => pick(null)}
      onPointerMove={(e) => {
        if (!drag.current) return;
        const p = at(e);
        edit(drag.current.i, { x: snap(p.x + drag.current.dx), y: snap(p.y + drag.current.dy) });
      }}
      onPointerUp={() => (drag.current = null)}
    >
      {Array.from({ length: WIDTH + 1 }, (_, i) => (
        <line key={`x${i}`} x1={LEFT + i} x2={LEFT + i} y1={-TALL / 2} y2={TALL / 2} />
      ))}
      {Array.from({ length: TALL }, (_, i) => (
        <line key={`y${i}`} y1={i - 2} y2={i - 2} x1={LEFT} x2={LEFT + WIDTH} />
      ))}
      <path className="start" d="M 0.2 0 L -0.12 0.13 L -0.12 -0.13 Z" />
      {world.objects.map((o, i) => {
        const [x, y, w, h] = outline(o, kinds[o.kind]!);
        const round = o.kind === "ball" || o.kind === "pillar";
        return (
          <g
            key={i}
            className={`thing ${o.kind}${picked === i ? " picked" : ""}`}
            transform={`translate(${o.x} ${-o.y}) rotate(${-o.turn})`}
            tabIndex={0}
            role="button"
            aria-label={`${kinds[o.kind]!.label}, ${o.x} metres ahead`}
            onFocus={() => pick(i)}
            onKeyDown={(e) => {
              const move = { ArrowRight: [0.1, 0], ArrowLeft: [-0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
              if (!move) return;
              e.preventDefault();
              edit(i, { x: snap(o.x + move[0]!), y: snap(o.y + move[1]!) });
            }}
            onPointerDown={(e) => {
              e.stopPropagation();
              svg.current!.setPointerCapture(e.pointerId);
              const p = at(e);
              drag.current = { i, dx: o.x - p.x, dy: o.y - p.y };
              pick(i);
            }}
          >
            {round ? <circle r={Math.max(0.09, o.size[0]!)} /> : <rect x={x} y={y} width={w} height={h} />}
          </g>
        );
      })}
    </svg>
  );
}
