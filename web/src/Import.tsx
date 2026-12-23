/** Bringing in a machine made for other programs, and what the app made of it. */
import { useEffect, useRef, useState, type InputHTMLAttributes } from "react";
import { ask, type ImportSettings, type Machine } from "./api";
import { Icon } from "./icons";
import { Button, Choice, complain, More, Notice, say, Section, Select, Slider, sure } from "./ui";

type Files = [path: string, file: File][];

const WANTED = /\.(urdf|xml|mjcf|stl|obj|msh|dae|png|hf|zip|xacro|sdf|usd[acz]?|step|stp|iges|igs|f3d|sldprt|sldasm|fbx|blend|gltf|glb)$|(^|\/)(licen[cs]e|copying)(\.\w+)?$/i;
const MOST = 400_000_000;

/** A list of names and sizes, then the files one after the other. */
function parcel(files: Files): Blob {
  const names = new TextEncoder().encode(JSON.stringify(files.map(([path, f]) => [path, f.size])));
  const size = new DataView(new ArrayBuffer(4));
  size.setUint32(0, names.length, true);
  return new Blob([size.buffer, names, ...files.map(([, f]) => f)]);
}

async function bringIn(all: Files): Promise<void> {
  const files = all.filter(([path]) => WANTED.test(path));
  if (!files.length) throw new Error("There is no robot in this. Bring in a URDF or a MuJoCo file, together with the shapes that belong to it.");
  if (files.reduce((sum, [, f]) => sum + f.size, 0) > MOST) throw new Error("This is too big. Leave out what doesn't belong to the machine.");
  const found = await ask<{ id: string; name: string }>("machines", parcel(files));
  say(`${found.name} is here.`);
  location.hash = "machine";
}

/** Everything that was dropped, with what is inside its folders. */
async function dropped(data: DataTransfer): Promise<Files> {
  const out: Files = [];
  const open = async (entry: FileSystemEntry): Promise<void> => {
    if (entry.isFile) {
      const file = await new Promise<File>((done, fail) => (entry as FileSystemFileEntry).file(done, fail));
      out.push([entry.fullPath.slice(1), file]);
      return;
    }
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    for (;;) {
      const some = await new Promise<FileSystemEntry[]>((done, fail) => reader.readEntries(done, fail)); // 100 at a time
      if (!some.length) return;
      for (const e of some) await open(e);
    }
  };
  const entries = [...data.items].map((i) => i.webkitGetAsEntry()).filter((e) => e !== null);
  if (!entries.length) return [...data.files].map((f) => [f.name, f]);
  for (const entry of entries) await open(entry);
  return out;
}

const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes("Files");

/** You can drop a machine anywhere in the window. */
export function DropAnywhere() {
  const [state, setState] = useState<"" | "over" | "busy">("");
  useEffect(() => {
    const over = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setState((s) => s || "over");
    };
    const leave = (e: DragEvent) => !e.relatedTarget && setState((s) => (s === "over" ? "" : s));
    const drop = async (e: DragEvent) => {
      if (!hasFiles(e) || e.defaultPrevented) return setState("");
      e.preventDefault();
      setState("busy");
      await dropped(e.dataTransfer!).then(bringIn).catch(complain);
      setState("");
    };
    addEventListener("dragover", over);
    addEventListener("dragleave", leave);
    addEventListener("drop", drop);
    return () => {
      removeEventListener("dragover", over);
      removeEventListener("dragleave", leave);
      removeEventListener("drop", drop);
    };
  }, []);
  if (!state) return null;
  return (
    <div className="drop-anywhere" role="status">
      <p>
        <Icon name="folder_open" size={28} />
        <b>{state === "busy" ? "Reading the machine" : "Drop it to bring it in"}</b>
        <span className="soft">A folder, a zip, or a URDF or MuJoCo file with its shapes</span>
      </p>
    </div>
  );
}

const folder = { webkitdirectory: "" } as InputHTMLAttributes<HTMLInputElement>; // React has no type for it

export function Import({ machine, machines }: { machine: Machine | undefined; machines: Machine[] }) {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [one, many] = [useRef<HTMLInputElement>(null), useRef<HTMLInputElement>(null)];
  const take = (input: HTMLInputElement) => {
    const files: Files = [...input.files!].map((f) => [f.webkitRelativePath || f.name, f]);
    input.value = ""; // so that the same choice counts again
    if (!files.length) return;
    setBusy(true);
    setProblem(null);
    bringIn(files)
      .catch((e: Error) => setProblem(e.message))
      .finally(() => setBusy(false));
  };
  const yours = machines.filter((m) => m.imported && m.id !== machine?.id);
  return (
    <div className="panel scrolls">
      <header>
        <h2>Bring in a machine</h2>
        <p className="soft">
          Robots, rovers, drones, or something you designed yourself. The app reads URDF and MuJoCo files. Most robot makers offer one, and most CAD
          programs can export one.
        </p>
      </header>
      <div className="drop">
        <Icon name="folder_open" size={28} />
        <p>
          <b>{busy ? "Reading the machine" : "Drop a folder, a zip or files here"}</b>
        </p>
        <div className="actions">
          <Button kind="primary" disabled={busy} onClick={() => one.current!.click()}>
            Choose a folder
          </Button>
          <Button disabled={busy} onClick={() => many.current!.click()}>
            Choose files
          </Button>
        </div>
        <input ref={one} type="file" hidden {...folder} onChange={(e) => take(e.target)} aria-label="A folder with a machine" />
        <input ref={many} type="file" hidden multiple onChange={(e) => take(e.target)} aria-label="The files of a machine" />
      </div>
      <Notice kind="bad">{problem}</Notice>
      {machine?.imported && <Found key={machine.id} machine={machine} />}
      {!!yours.length && (
        <Section title="Your other machines">
          <div className="rows">
            {yours.map((m) => (
              <button key={m.id} type="button" disabled={!!m.problem} onClick={() => void ask(`machine/${m.id}`, {}).catch(complain)}>
                <span className="main">
                  <b>{m.name}</b>
                  <small>{m.problem ?? `${m.motors} motors`}</small>
                </span>
              </button>
            ))}
          </div>
        </Section>
      )}
      <More title="Where do I find one?">
        <ul className="links">
          <li>
            <a href="https://github.com/google-deepmind/mujoco_menagerie" target="_blank" rel="noreferrer">
              MuJoCo Menagerie
            </a>
            <span className="soft">Dozens of real robots, well made. Every robot has its own folder and licence.</span>
          </li>
          <li>
            <a href="https://github.com/robot-descriptions/awesome-robot-descriptions" target="_blank" rel="noreferrer">
              Awesome Robot Descriptions
            </a>
            <span className="soft">A long list of URDF and MuJoCo files on the web.</span>
          </li>
          <li>
            <a href="https://github.com/Rhoban/onshape-to-robot" target="_blank" rel="noreferrer">
              onshape-to-robot
            </a>
            <span className="soft">Turns your own design in Onshape into a URDF.</span>
          </li>
        </ul>
        <p className="soft">On GitHub, choose Code, then Download ZIP. Drop the folder of one robot here.</p>
      </More>
      <More title="What doesn't work?">
        <p className="soft">
          Boats and planes, because water and lift aren&apos;t simulated. Soft bodies and ball joints. Tank tracks. A robot arm comes in, but it lies loose on
          the floor, because the app trains machines that move around.
        </p>
        <p className="soft">
          Drawings alone, such as STEP or Blender files, don&apos;t say where the joints are. Export a URDF from the program that made them.
        </p>
      </More>
    </div>
  );
}

const DOES = { legs: "walk", wheels: "drive", rotors: "fly" } as const;
const MARKS = { good: "checkmark_circle-filled", note: "info", warn: "warning" } as const;

/** What the app made of the machine on show. */
function Found({ machine }: { machine: Machine }) {
  const remove = async () => {
    const yes = await sure({
      title: `Remove ${machine.name}?`,
      body: "This deletes the app's copy of it. Your own files stay where they are. Brains you trained for it stay too, but have no machine to run on.",
      action: "Remove",
      danger: true,
    });
    if (yes) await ask(`machine/${machine.id}`, undefined, "DELETE").then(() => say(`${machine.name} is removed.`), complain);
  };
  return (
    <>
      <Section
        title={machine.name}
        side={
          <Button small kind="danger" icon="delete" onClick={() => void remove()}>
            Remove
          </Button>
        }
      >
        <ul className="found">
          {machine.notes.map((n) => (
            <li key={n.text} className={n.level}>
              <Icon name={MARKS[n.level]} />
              {n.text}
            </li>
          ))}
        </ul>
        <div className="actions">
          <a className="button primary" href="#train">
            Train it to {DOES[machine.kind]}
          </a>
          <a className="button" href="#world">
            Place a flag
          </a>
        </div>
      </Section>
      {machine.settings ? <Settings machine={machine} settings={machine.settings} /> : <p className="small soft">To change how it was brought in, bring in its files again.</p>}
    </>
  );
}

function Settings({ machine, settings }: { machine: Machine; settings: ImportSettings }) {
  const [now, setNow] = useState(settings);
  const [busy, setBusy] = useState(false);
  const change = (part: Partial<ImportSettings>) => setNow({ ...now, ...part });
  const { models = [], ...rest } = now;
  const changed = JSON.stringify(now) !== JSON.stringify(settings);
  const apply = () => {
    setBusy(true);
    ask(`machines/${machine.id}`, { ...rest, name: rest.name.trim() })
      .catch(complain)
      .finally(() => setBusy(false));
  };
  useEffect(() => setNow(settings), [settings]);
  return (
    <Section title="Not quite right?">
      {models.length > 1 && (
        <Select label="Which file describes it" value={now.model} options={models.map((m) => ({ value: m, label: m }))} onChange={(model) => change({ model })} />
      )}
      <label className="field">
        <span>Name</span>
        <input className="input" value={now.name} placeholder={machine.name} maxLength={60} onChange={(e) => change({ name: e.target.value })} />
      </label>
      <Choice
        name="It moves on"
        options={[["Legs", "legs"], ["Wheels", "wheels"], ["Rotors", "rotors"]] as const}
        value={now.kind || machine.kind}
        onChange={(kind) => change({ kind })}
      />
      <Choice
        name="In its file, the front points"
        options={[["Ahead", 0], ["Left", 90], ["Behind", 180], ["Right", 270]] as const}
        value={now.front as 0 | 90 | 180 | 270}
        onChange={(front) => change({ front })}
      />
      <Slider
        plain="Strength of its motors"
        help="Try more if it sinks down or can't get going. A real machine only has the motors it has."
        min={0.25}
        max={4}
        step={0.25}
        default={1}
        unit="x"
        value={now.strength}
        onChange={(strength) => change({ strength })}
      />
      {changed && (
        <>
          <p className="small soft">Brains you already trained for it may not fit it any more.</p>
          <div className="actions">
            <Button kind="primary" disabled={busy} onClick={apply}>
              Change it
            </Button>
            <Button onClick={() => setNow(settings)}>Undo</Button>
          </div>
        </>
      )}
    </Section>
  );
}
