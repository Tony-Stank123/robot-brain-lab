/** The World screen: put objects on a map seen from above. */
import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { ask, type Way } from "./api";
import { Button, Menu, MenuItem, Notice, NumberField, say, Section, Switch } from "./ui";
import { useStatus, watch } from "./store";
import { FLAG, type Hands, type Viewer } from "./viewer";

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
  flag: [number, number] | null;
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

const RUNNER = "example-flag/15040512"; // learned it already, and comes with the app
const LEFT = -1.5; // metres shown: x from LEFT to LEFT + WIDTH, y from -TALL/2 to TALL/2
const WIDTH = 8;
const TALL = 5;

const ROUND = new Set(["ball", "pillar"]); // look the same from all sides

/** The outline seen from above, before turning: x and y range. */
function outline(t: Thing, kind: Kind): [number, number, number, number] {
  const [a = 0, b = 0] = t.size;
  if (t.kind === "stairs") return [0, -b / 2, a * kind.steps, b];
  if (t.kind === "gate") return [-0.03, -a / 2 - 0.06, 0.06, a + 0.12];
  return [-a / 2, -b / 2, a, b];
}

/** Every 5 cm, so that things line up. */
const snap = (v: number) => Math.round(v * 20) / 20;
const capital = (s: string) => s[0]!.toUpperCase() + s.slice(1);

export function WorldScreen({ viewer }: { viewer: RefObject<Viewer | null> }) {
  const [worlds, setWorlds] = useState<Worlds | null>(null);
  const [world, setWorld] = useState<World | null>(null);
  const [picked, setPicked] = useState<number | null>(null);
  const [name, setName] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const robot = useStatus((s) => s.robot);
  const seeks = useStatus((s) => s.flag?.seeks ?? false);
  const [way, setWay] = useState<Way | null>(null);
  const timer = useRef(0);
  const move = useRef<Hands["move"]>(() => {});

  const look = useCallback(() => void ask<Way>("way").then(setWay, () => setWay(null)), []);
  useEffect(look, [look]);
  const load = useCallback(
    () =>
      ask<Worlds>("worlds").then(
        (w) => (setWorlds(w), setWorld((old) => old ?? w.now)),
        (e: Error) => setProblem(e.message),
      ),
    [],
  );
  useEffect(() => void load(), [load]);
  useEffect(() => {
    viewer.current?.pick(picked);
    return () => viewer.current?.pick(null);
  }, [picked]);

  useEffect(() => {
    const view = viewer.current;
    if (!view) return;
    view.hands = { pick: setPicked, move: (i, to) => move.current(i, to) };
    view.settle("road");
    return () => {
      view.hands = null;
      view.settle("corner");
    };
  }, [!worlds]); // once they are here the view exists, also when the app opens on this screen

  /** Show it straight away on the map, and in the simulation once you stop changing it. */
  const change = (next: World) => {
    setWorld(next);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      ask("world", next).then(
        () => (setProblem(null), look()),
        (e: Error) => setProblem(e.message),
      );
    }, 350);
  };
  if (!worlds || !world)
    return (
      <div className="panel">
        <h2>Build a world</h2>
        <Notice kind="bad">{problem}</Notice>
      </div>
    );

  const edit = (i: number, part: Partial<Thing>) => {
    const next = { ...world.objects[i]!, ...part };
    if ("x" in part || "y" in part) viewer.current?.shift(i, [next.x, next.y]);
    change({ ...world, objects: world.objects.map((o, n) => (n === i ? next : o)) });
  };
  const plant = (x: number, y: number) => {
    viewer.current?.shift(FLAG, [x, y]);
    change({ ...world, flag: [x, y] });
  };
  const uproot = () => {
    change({ ...world, flag: null });
    setPicked(null);
  };
  const addFlag = () => {
    if (!world.flag) change({ ...world, flag: [Math.min(6, 2 + Math.max(2, ...world.objects.map((o) => o.x))), 0] });
    setPicked(FLAG);
  };
  move.current = (i, [x, y]) => {
    if (i === FLAG) return plant(snap(x), snap(y));
    if (world.objects[i]) edit(i, { x: snap(x), y: snap(y) });
  };
  const add = (kind: string) => {
    const k = worlds.kinds[kind]!;
    const x = Math.min(6, 1.5 + 0.8 * world.objects.length);
    const thing = { kind, x, y: 0, size: [...k.default], turn: 0, movable: false, mass: 1 };
    change({ ...world, objects: [...world.objects, thing] });
    setPicked(world.objects.length);
  };
  const remove = (i: number) => {
    change({ ...world, objects: world.objects.filter((_, n) => n !== i) });
    setPicked(null);
  };
  const thing = picked === null || picked === FLAG ? undefined : world.objects[picked];
  const kind = thing && worlds.kinds[thing.kind];
  const start = (w: World) => {
    change(structuredClone(w));
    setPicked(null);
  };

  return (
    <div className="panel scrolls">
      <header>
        <div className="split-row">
          <h2>Build a world</h2>
          <Menu button={{ icon: "folder_open", label: "Open a world", text: "Open" }}>
            {Object.entries(worlds.presets).map(([k, w]) => (
              <MenuItem key={k} onClick={() => start(w)}>
                {w.name || k}
              </MenuItem>
            ))}
            {!!Object.keys(worlds.saved).length && <hr />}
            {Object.entries(worlds.saved).map(([k, w]) => (
              <MenuItem key={k} icon="cube_multiple" onClick={() => (start(w), setName(k))}>
                {w.name || k}
              </MenuItem>
            ))}
          </Menu>
        </div>
        <p className="soft">Add things, then drag them in the view or on the map. The robot starts at the arrow and faces right.</p>
      </header>
      <Map world={world} kinds={worlds.kinds} picked={picked} pick={setPicked} edit={edit} remove={remove} plant={plant} uproot={uproot} />
      <div className="things">
        <button type="button" className="flag" onClick={addFlag}>
          <Picture kind="flag" />
          Flag
        </button>
        {Object.entries(worlds.kinds).map(([k, v]) => (
          <button key={k} type="button" onClick={() => add(k)}>
            <Picture kind={k} />
            {v.label}
          </button>
        ))}
      </div>
      {thing && kind && (
        <Section
          title={kind.label}
          side={
            <Button small kind="danger" icon="delete" onClick={() => remove(picked!)}>
              Remove
            </Button>
          }
        >
          <NumberField label="Ahead" unit="m" value={thing.x} onChange={(x) => edit(picked!, { x })} />
          <NumberField label="To the left" unit="m" value={thing.y} onChange={(y) => edit(picked!, { y })} />
          {kind.sizes.map((s, i) => (
            <NumberField
              key={s}
              label={capital(s)}
              unit="m"
              value={thing.size[i]!}
              min={0.01}
              onChange={(v) => edit(picked!, { size: thing.size.map((old, n) => (n === i ? v : old)) })}
            />
          ))}
          {!ROUND.has(thing.kind) && (
            <NumberField label="Turned" unit="°" step={5} value={thing.turn} onChange={(turn) => edit(picked!, { turn })} />
          )}
          {kind.movable && <Switch label="Can be pushed" checked={thing.movable} onChange={(movable) => edit(picked!, { movable })} />}
          {thing.movable && <NumberField label="Weight" unit="kg" value={thing.mass} min={0.01} onChange={(mass) => edit(picked!, { mass })} />}
        </Section>
      )}
      <Notice kind="bad">{problem}</Notice>
      {world.flag && (
        <Section
          title="The flag"
          side={
            <Button small kind="danger" icon="delete" onClick={uproot}>
              Remove
            </Button>
          }
        >
          {picked === FLAG && (
            <>
              <NumberField label="Ahead" unit="m" value={world.flag[0]} onChange={(x) => plant(x, world.flag![1])} />
              <NumberField label="To the left" unit="m" value={world.flag[1]} onChange={(y) => plant(world.flag![0], y)} />
            </>
          )}
          {way?.flag && way.reachable && (
            <p className="soft">
              The shortest way there is {way.length.toFixed(1)} m. In training it earns points for getting closer that way, and a bonus
              for arriving. Each try may take {way.seconds.toFixed(0)} seconds.
            </p>
          )}
          {way?.flag && !way.reachable && (
            <Notice kind="warn">This machine can&apos;t get there without climbing over something too high for it. Leave a gap, or move the flag.</Notice>
          )}
          <div className="actions">
            <a className="button primary" href="#train/flag">
              Train it to reach the flag
            </a>
            {robot === "unitree_go1" && !seeks && <Button onClick={() => watch(RUNNER)}>Watch one that can</Button>}
          </div>
        </Section>
      )}
      <Section title="Save this world">
        <form
          className="save-row"
          onSubmit={(e) => {
            e.preventDefault();
            ask(`worlds/${encodeURIComponent(name.trim())}`, world).then(
              () => {
                setProblem(null);
                say(`Saved ${name.trim()}. You can train in it too.`);
                void load();
              },
              (error: Error) => setProblem(error.message),
            );
          }}
        >
          <input className="input" aria-label="Name of this world" placeholder="Name this world" value={name} onChange={(e) => setName(e.target.value)} />
          <button className="button" disabled={!name.trim()}>
            Save
          </button>
        </form>
      </Section>
    </div>
  );
}

/** What each thing looks like from the side. */
function Picture({ kind }: { kind: string }) {
  const shapes: Record<string, React.ReactNode> = {
    box: <rect x="8" y="8" width="16" height="14" rx="1.5" />,
    wall: <rect x="4" y="5" width="24" height="17" rx="1" />,
    ramp: <path d="M3 22 29 8v14z" />,
    stairs: <path d="M4 22v-4h6v-4h6v-4h6V6h6v16z" />,
    ball: <circle cx="16" cy="15" r="7" />,
    pillar: <rect x="12" y="3" width="8" height="19" rx="2" />,
    ice: <path className="thin" d="M3 19h26l-4 3H7z" />,
    gate: <path className="line" d="M6 22V6h20v16" />,
    flag: (
      <>
        <path className="line" d="M10 23V3" />
        <path d="M11 4h15l-4 4.5 4 4.5H11z" />
      </>
    ),
    bump: <path d="M4 22a12 9 0 0 1 24 0z" />,
  };
  return (
    <svg viewBox="0 0 32 26" aria-hidden="true">
      <path className="line ground" d="M2 23h28" />
      {shapes[kind] ?? shapes.box}
    </svg>
  );
}

interface MapProps {
  world: World;
  kinds: Record<string, Kind>;
  picked: number | null;
  pick: (i: number | null) => void;
  edit: (i: number, part: Partial<Thing>) => void;
  remove: (i: number) => void;
  plant: (x: number, y: number) => void;
  uproot: () => void;
}

function Map({ world, kinds, picked, pick, edit, remove, plant, uproot }: MapProps) {
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{ i: number; dx: number; dy: number } | null>(null);
  const at = (e: React.PointerEvent) => {
    const box = svg.current!.getBoundingClientRect();
    return {
      x: LEFT + ((e.clientX - box.left) / box.width) * WIDTH,
      y: TALL / 2 - ((e.clientY - box.top) / box.height) * TALL,
    };
  };
  const hold = (i: number, x: number, y: number) => (e: React.PointerEvent) => {
    e.stopPropagation();
    svg.current!.setPointerCapture(e.pointerId);
    const p = at(e);
    drag.current = { i, dx: x - p.x, dy: y - p.y };
    pick(i);
  };
  const byKey = (x: number, y: number, to: (x: number, y: number) => void, gone: () => void) => (e: React.KeyboardEvent) => {
    if (e.key === "Delete" || e.key === "Backspace") return gone();
    const move = { ArrowRight: [0.1, 0], ArrowLeft: [-0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
    if (!move) return;
    e.preventDefault();
    to(snap(x + move[0]!), snap(y + move[1]!));
  };
  return (
    <svg
      ref={svg}
      className="map"
      viewBox={`${LEFT} ${-TALL / 2} ${WIDTH} ${TALL}`}
      role="group"
      aria-label="Map from above"
      data-own-keys
      onPointerDown={() => pick(null)}
      onPointerMove={(e) => {
        if (!drag.current) return;
        const p = at(e);
        const [x, y] = [snap(p.x + drag.current.dx), snap(p.y + drag.current.dy)];
        if (drag.current.i === FLAG) plant(x, y);
        else edit(drag.current.i, { x, y });
      }}
      onPointerUp={() => (drag.current = null)}
    >
      {Array.from({ length: Math.ceil(WIDTH) }, (_, i) => Math.ceil(LEFT) + i).map((x) => (
        <line key={`x${x}`} x1={x} x2={x} y1={-TALL / 2} y2={TALL / 2} />
      ))}
      {Array.from({ length: TALL }, (_, i) => i - 2).map((y) => (
        <line key={`y${y}`} y1={y} y2={y} x1={LEFT} x2={LEFT + WIDTH} />
      ))}
      {[2, 4, 6].map((x) => (
        <text key={x} x={x - 0.08} y={TALL / 2 - 0.1} textAnchor="end">
          {x} m
        </text>
      ))}
      <path className="start" d="M0.24 0-0.14 0.15-0.06 0-0.14-0.15Z" />
      {world.objects.map((o, i) => {
        const [x, y, w, h] = outline(o, kinds[o.kind]!);
        const round = ROUND.has(o.kind);
        return (
          <g
            key={i}
            className={`thing ${o.kind}${o.movable ? " movable" : ""}${picked === i ? " picked" : ""}`}
            transform={`translate(${o.x} ${-o.y}) rotate(${-o.turn})`}
            tabIndex={0}
            role="button"
            aria-label={`${kinds[o.kind]!.label}, ${o.x} metres ahead. Arrow keys move it, Delete removes it`}
            onFocus={() => pick(i)}
            onKeyDown={byKey(o.x, o.y, (x, y) => edit(i, { x, y }), () => remove(i))}
            onPointerDown={hold(i, o.x, o.y)}
          >
            {round ? <circle r={Math.max(0.09, o.size[0]!)} /> : <rect x={x} y={y} width={w} height={h} rx={0.03} />}
          </g>
        );
      })}
      {world.flag && (
        <g
          className={`thing flag${picked === FLAG ? " picked" : ""}`}
          transform={`translate(${world.flag[0]} ${-world.flag[1]})`}
          tabIndex={0}
          role="button"
          aria-label={`The flag, ${world.flag[0]} metres ahead. Arrow keys move it, Delete removes it`}
          onFocus={() => pick(FLAG)}
          onKeyDown={byKey(...world.flag, plant, uproot)}
          onPointerDown={hold(FLAG, ...world.flag)}
        >
          <circle r="0.4" />
          <path d="M0 0.06V-0.52L0.4-0.38 0-0.22" />
        </g>
      )}
    </svg>
  );
}
