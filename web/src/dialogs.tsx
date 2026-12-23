/** The windows that any screen can open: the code, exporting, settings and help. */
import { lazy, Suspense, useEffect, useState, type RefObject } from "react";
import { ask, fetchFile, idPath } from "./api";
import { Icon } from "./icons";
import { getStatus, happened } from "./store";
import { shell } from "./shell";
import { getTheme, setTheme, type Theme } from "./theme";
import { Button, Choice, complain, Dialog, Notice, Switch } from "./ui";
import { save } from "./View";
import type { Viewer } from "./viewer";

const Code = lazy(() => import("./Code"));

type Open = { kind: "code" | "export"; brain: string } | { kind: "settings" | "help" | "licences" };
let show: (open: Open | null) => void = () => {};
export const openDialog = (open: Open) => show(open);

export function Dialogs({ viewer }: { viewer: RefObject<Viewer | null> }) {
  const [open, setOpen] = useState<Open | null>(null);
  show = setOpen;
  const close = () => setOpen(null);
  if (!open) return null;
  if (open.kind === "code") return <Program brain={open.brain} close={close} />;
  if (open.kind === "export") return <Export brain={open.brain} viewer={viewer} close={close} />;
  if (open.kind === "licences") return <Licences close={() => openDialog({ kind: "settings" })} />;
  return open.kind === "help" ? <Help close={close} /> : <Settings close={close} />;
}

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [done, setDone] = useState(false);
  return (
    <Button
      small
      icon={done ? "checkmark" : "copy"}
      onClick={() =>
        navigator.clipboard.writeText(text).then(() => {
          setDone(true);
          setTimeout(() => setDone(false), 1800);
        }, complain)
      }
    >
      {done ? "Copied" : label}
    </Button>
  );
}

interface File {
  name: string;
  about: string;
  text: string;
}

/** Any brain as code to read, copy and run elsewhere. */
function Program({ brain, close }: { brain: string; close: () => void }) {
  const [files, setFiles] = useState<File[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [at, setAt] = useState(0);
  useEffect(() => {
    ask<{ files: File[] }>(`program/${idPath(brain)}`).then(
      (r) => {
        setFiles(r.files);
        // Start with what decides: your own rules, or the network
        const first = brain.startsWith("design:") ? "instinct.py" : "brain.py";
        setAt(Math.max(0, r.files.findIndex((f) => f.name === first)));
        happened("code", brain);
      },
      (e: Error) => setProblem(e.message),
    );
  }, [brain]);
  const file = files?.[at];
  return (
    <Dialog title="The code behind this brain" wide={1180} className="program" onClose={close}>
      <Notice kind="bad">{problem}</Notice>
      {!files && !problem && <p className="soft">Writing the code</p>}
      {file && (
        <div className="files">
          <div className="file-list">
            <div className="rows">
              {files!.map((f, i) => (
                <button key={f.name} type="button" aria-current={i === at} onClick={() => setAt(i)}>
                  <span className="main">
                    <b>{f.name}</b>
                    <small>{f.about}</small>
                  </span>
                </button>
              ))}
            </div>
            <p className="small soft">
              It is ordinary Python that runs without this app. An export has these files plus the learned numbers and the robot.
            </p>
            <Button icon="arrow_download" wide onClick={() => openDialog({ kind: "export", brain })}>
              Export it
            </Button>
          </div>
          <div className="reader">
            <header>
              <b>{file.name}</b>
              <CopyButton key={file.name} text={file.text} />
            </header>
            <Suspense>
              <div className="well">
                <Code key={file.name} label={file.name} text={file.text} />
              </div>
            </Suspense>
          </div>
        </div>
      )}
    </Dialog>
  );
}

const WAYS = {
  project: {
    title: "A project to show others",
    about: "A folder with a README, readable code, the learned numbers, test results and charts. Ready for GitHub or a portfolio.",
    icon: "folder_open",
  },
  robot: {
    title: "A pack for a real robot",
    about: "The brain with a list of every input and motor, limits, and a loop to connect your robot's sensors to.",
    icon: "bot",
  },
  file: {
    title: "Only the brain file",
    about: "One small file. Someone else can open it with Import on the Build screen.",
    icon: "document",
  },
} as const;

function Export({ brain, viewer, close }: { brain: string; viewer: RefObject<Viewer | null>; close: () => void }) {
  const [way, setWay] = useState<keyof typeof WAYS>("project");
  const [title, setTitle] = useState(() => {
    const now = getStatus().brain;
    return now?.id === brain && brain.startsWith("design:") ? now.label : "My robot brain";
  });
  const [withPicture, setWithPicture] = useState(true);
  const [picture, setPicture] = useState<{ blob: Blob; url: string } | null>(null);
  const [state, setState] = useState<"" | "busy" | "done">("");
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    let url = "";
    void viewer.current?.picture().then((blob) => {
      if (blob) setPicture({ blob, url: (url = URL.createObjectURL(blob)) });
    });
    return () => URL.revokeObjectURL(url);
  }, []);
  const make = async () => {
    setState("busy");
    setProblem(null);
    try {
      const { blob, name } =
        way === "project"
          ? await fetchFile(`project/${idPath(brain)}?title=${encodeURIComponent(title)}`, (withPicture && picture?.blob) || new Blob())
          : await fetchFile(`${way === "robot" ? "deploy" : "export"}/${idPath(brain)}`);
      save(blob, name);
      happened(way, brain);
      setState("done");
    } catch (e) {
      setProblem((e as Error).message);
      setState("");
    }
  };
  if (state === "done") return <Exported way={way} close={close} />;
  return (
    <Dialog
      title="Export this brain"
      wide={560}
      onClose={close}
      footer={
        <Button className="primary" disabled={state === "busy" || (way === "project" && !title.trim())} onClick={() => void make()}>
          {state === "busy" ? "Packing it and trying it out" : "Save to downloads"}
        </Button>
      }
    >
      <fieldset className="ways">
        <legend className="hidden">What to export</legend>
        {Object.entries(WAYS).map(([id, w]) => (
          <label key={id}>
            <input type="radio" name="way" checked={way === id} onChange={() => setWay(id as keyof typeof WAYS)} />
            <Icon name={w.icon} />
            <span>
              <b>{w.title}</b>
              <small>{w.about}</small>
            </span>
          </label>
        ))}
      </fieldset>
      {way === "project" && (
        <div className="with-picture">
          <div>
            <label className="field">
              <span>Title of the project</span>
              <input className="input" value={title} maxLength={80} onChange={(e) => setTitle(e.target.value)} />
            </label>
            <Switch label="Use this picture in the README" checked={withPicture && !!picture} disabled={!picture} onChange={setWithPicture} />
          </div>
          {picture && <img src={picture.url} alt="The view as it is now" className={withPicture ? "" : "off"} />}
        </div>
      )}
      {way === "robot" && (
        <Notice kind="warn">
          This brain has only been tried in a simulator. Real robots can hurt people and break things, so read the pack's README
          before you connect one.
        </Notice>
      )}
      <Notice kind="bad">{problem}</Notice>
      {state === "busy" && way !== "file" && <progress aria-label="Packing" />}
    </Dialog>
  );
}

const PUBLISH = `git init
git add .
git commit -m "A robot brain, trained in simulation"
git branch -M main
git remote add origin https://github.com/YOUR-NAME/YOUR-PROJECT.git
git push -u origin main`;

function Exported({ way, close }: { way: keyof typeof WAYS; close: () => void }) {
  return (
    <Dialog title="Saved to your downloads" wide={560} onClose={close} footer={<Button className="primary" onClick={close}>Done</Button>}>
      {way === "project" && (
        <>
          <p className="soft">Unzip it, then run it without this app. You need Python 3.12.</p>
          <Commands text={"pip install -r requirements.txt\npython watch.py"} />
          <p className="soft">
            To put it on GitHub, make an empty repository there first. Then run these in the folder, with your own address.
          </p>
          <Commands text={PUBLISH} />
        </>
      )}
      {way === "robot" && <p className="soft">Unzip it and start with the README. It explains how to connect a robot, one careful step at a time.</p>}
      {way === "file" && <p className="soft">Anyone with this app can open it with Import on the Build screen.</p>}
    </Dialog>
  );
}

const Commands = ({ text }: { text: string }) => (
  <div className="commands">
    <pre className="scrolls">{text}</pre>
    <CopyButton text={text} />
  </div>
);

interface About {
  version: string;
  windows_app: boolean;
  system: string;
  python: string;
  graphics_card: string | null;
  packages: Record<string, string>;
}

function Settings({ close }: { close: () => void }) {
  const [theme, choose] = useState<Theme>(getTheme);
  const [about, setAbout] = useState<About | null>(null);
  useEffect(() => void ask<About>("about").then(setAbout, complain), []);
  const report =
    about &&
    [
      `Robot Brain Lab ${about.version}${about.windows_app ? " (Windows app)" : ""}`,
      about.system,
      `Graphics card: ${about.graphics_card ?? "no NVIDIA card found"}`,
      `Python ${about.python}, ${Object.entries(about.packages).map(([k, v]) => `${k} ${v}`).join(", ")}`,
    ].join("\n");
  return (
    <Dialog title="Settings" wide={500} onClose={close}>
      <Choice
        name="Colours"
        options={[["Match Windows", "auto"], ["Dark", "dark"], ["Light", "light"]] as const}
        value={theme}
        onChange={(t) => {
          choose(t);
          setTheme(t);
        }}
      />
      <div className="setting">
        <div>
          <h3>Your work</h3>
          <p className="soft small">Brains, worlds, sensors and training runs are ordinary files in one folder.</p>
        </div>
        <Button icon="folder_open" onClick={() => ask("folder", {}).catch(complain)}>
          Open the folder
        </Button>
      </div>
      <div className="setting">
        <div>
          <h3>Privacy</h3>
          <p className="soft small">
            Everything runs on this computer. Nothing you make or do is sent anywhere, and there is no account.
          </p>
        </div>
      </div>
      <div className="setting">
        <div>
          <h3>Version {about?.version}</h3>
          <p className="soft small">
            Built with MuJoCo, PyTorch, mjlab and three.js. The robot dog is Unitree's Go1 from MuJoCo Menagerie.{" "}
            <button type="button" className="link" onClick={() => openDialog({ kind: "licences" })}>
              Licences
            </button>
          </p>
        </div>
        {report && <CopyButton text={report} label="Copy details" />}
      </div>
    </Dialog>
  );
}

/** The free software in the app, with the terms it came under. */
function Licences({ close }: { close: () => void }) {
  const [text, setText] = useState("");
  useEffect(() => {
    const read = (r: Response) => (r.ok ? r.text() : Promise.reject(new Error("This version came without its list of licences.")));
    fetch("/NOTICES.txt").then(read).then(setText, complain);
  }, []);
  return (
    <Dialog title="Licences" wide={760} onClose={close}>
      <p className="soft">
        These belong to the screens you see.{shell && " Python, MuJoCo, PyTorch and the rest keep theirs in the app's folder, under engine."}
      </p>
      <pre className="notices scrolls" tabIndex={0}>
        {text}
      </pre>
    </Dialog>
  );
}

const KEYS: [string[], string][] = [
  [["↑", "↓", "←", "→"], "Drive while you hold them. Shift goes faster"],
  [["Space"], "Pause and resume"],
  [["R"], "Restart the robot"],
  [["F"], "Centre the view"],
  [["Ctrl", "Z"], "Undo in the brain editor"],
  [["Ctrl", "Y"], "Redo in the brain editor"],
  [["Delete"], "Remove the selected node or object"],
];

function Help({ close }: { close: () => void }) {
  return (
    <Dialog title="Keys and help" wide={520} onClose={close}>
      <dl className="keys">
        {KEYS.map(([keys, does]) => (
          <div key={does}>
            <dt>
              {keys.map((k) => (
                <kbd key={k}>{k}</kbd>
              ))}
            </dt>
            <dd>{does}</dd>
          </div>
        ))}
      </dl>
      <p className="soft">In the 3D view, drag to look around, scroll to zoom, and drag with the right button to move the picture.</p>
      <p className="soft">
        Words with a dotted line have an explanation. Point at them, or reach them with Tab. The lessons on the Learn screen go
        through the whole app, from steering a robot to exporting your own project.
      </p>
      <div className="actions">
        <a className="button" href="#learn" onClick={close}>
          <Icon name="hat_graduation" />
          Open the lessons
        </a>
        <Button icon="settings" kind="plain" onClick={() => (close(), openDialog({ kind: "settings" }))}>
          Version and folders
        </Button>
      </div>
    </Dialog>
  );
}

