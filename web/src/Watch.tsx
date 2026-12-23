/** The Watch screen: what is controlling the robot, and what it is made of. */
import { useEffect, useState } from "react";
import { ask, idPath, type Machine } from "./api";
import { Body, STRENGTHS } from "./Body";
import { openDialog } from "./dialogs";
import { Icon } from "./icons";
import { useStatus, watch } from "./store";
import { Button, Choice, More, Notice, Section, Term } from "./ui";

interface Facts {
  id: string;
  kind: "network" | "hybrid" | "blocks" | "code" | "rest";
  origin: "app" | "example" | "here" | "file"; // where it was made
  instinct?: string;
  layers?: number[];
  numbers?: number;
  steps?: number | null;
  senses?: [string, number][];
  blocks?: number;
  links?: number;
  sensors?: string[];
}

export function Watch({ machine }: { machine: Machine }) {
  const brain = useStatus((s) => s.brain ?? null);
  const [facts, setFacts] = useState<(Facts & { machine: string }) | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [strength, setStrength] = useState(1.5);
  const id = brain?.id;
  useEffect(() => {
    if (!id) return;
    let over = false;
    setProblem(null);
    ask<Facts>(`brain/${idPath(id)}`).then(
      (f) => over || setFacts({ ...f, machine: machine.id }),
      (e: Error) => over || setProblem(e.message),
    );
    return () => void (over = true);
  }, [id, machine.id]);
  if (!brain) return null;
  const known = facts?.id === id && facts?.machine === machine.id ? facts : null; // every machine has its own "walker"
  return (
    <div className="panel scrolls">
      <header>
        <h2>{id === "walker" ? "Pre-trained brain" : id === "stand" ? "Resting rule" : brain.label}</h2>
        <p className="soft">{known && story(known, machine, id!)}</p>
      </header>
      <Notice kind="bad">{problem}</Notice>
      {known?.layers && <Network layers={known.layers} />}
      {known && (
        <div className="actions">
          {known.kind !== "rest" && (
            <>
              <Button icon="code" onClick={() => openDialog({ kind: "code", brain: id! })}>
                Show the code
              </Button>
              <Button icon="arrow_download" onClick={() => openDialog({ kind: "export", brain: id! })}>
                Export
              </Button>
            </>
          )}
          {id !== "walker" && machine.pretrained && <Button onClick={() => watch("walker")}>Use the pre-trained brain</Button>}
          {id === "walker" && <Button onClick={() => watch("stand")}>Take its brain away</Button>}
        </div>
      )}
      {!!known?.senses?.length && (
        <More title={`What it feels, ${known.layers![0]} numbers`}>
          <table className="tight">
            <tbody>
              {known.senses.map(([name, size]) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td>{size}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </More>
      )}
      <Section title="Give it a push">
        <Choice name="How hard" hideName options={STRENGTHS} value={strength} onChange={setStrength} />
        <Body machine={machine} strength={strength} />
      </Section>
      <About machine={machine} />
    </div>
  );
}

function story(f: Facts, machine: Machine, id: string): string {
  if (f.kind === "rest") return "It hasn't learned anything. It only tries to hold the robot still, so a shove is enough to topple it.";
  if (f.kind === "blocks") return `Built by hand from ${f.blocks} nodes. Nothing was trained.`;
  if (f.kind === "code") return "Written by hand in Python. Nothing was trained.";
  if (id === "walker" && machine.pretrained) return machine.pretrained;
  const what = f.kind === "hybrid" ? `A network that corrects the instinct ${f.instinct}` : "A neural network";
  const steps = f.steps ? `${(f.steps / 1e6).toFixed(1)} million steps of practice` : "an unknown amount of practice";
  if (f.origin === "example") return `${what} from the example run, which came with the app. It had ${steps}.`;
  if (f.origin === "file") return `${what} from a file. The file says it had ${steps}.`;
  return `${what}, trained on this computer with ${steps}.`;
}

/** The layers of a network, as tall as they are wide in numbers (by square root, or the ends would vanish). */
function Network({ layers }: { layers: number[] }) {
  const [width, tall] = [340, 92];
  const top = Math.sqrt(Math.max(...layers));
  const high = layers.map((n) => 12 + (Math.sqrt(n) / top) * (tall - 12));
  const x = layers.map((_, i) => 16 + (i * (width - 32)) / (layers.length - 1));
  const numbers = layers.slice(1).reduce((sum, n, i) => sum + n * (layers[i]! + 1), 0);
  return (
    <figure className="network">
      <svg viewBox={`0 0 ${width} ${tall + 22}`} role="img" aria-label={`A network with layers of ${layers.join(", ")} numbers`}>
        {layers.slice(1).map((_, i) => {
          const [a, b] = [high[i]! / 2, high[i + 1]! / 2];
          const m = tall / 2;
          return <path key={i} className="weights" d={`M${x[i]! + 5} ${m - a}L${x[i + 1]! - 5} ${m - b}V${m + b}L${x[i]! + 5} ${m + a}Z`} />;
        })}
        {layers.map((n, i) => (
          <g key={i}>
            <rect
              className={i === 0 || i === layers.length - 1 ? "end" : undefined}
              x={x[i]! - 4}
              y={(tall - high[i]!) / 2}
              width={8}
              height={high[i]}
              rx={3}
            />
            <text x={x[i]} y={tall + 16} textAnchor="middle">
              {n}
            </text>
          </g>
        ))}
      </svg>
      <figcaption className="soft">
        {layers[0]} numbers in, {layers.at(-1)} motor orders out, 50 times a second. What it learned is in the{" "}
        <Term means="Weights and biases: how strongly each number in one layer counts for each number in the next">
          {numbers.toLocaleString("en")} numbers
        </Term>{" "}
        in between.
      </figcaption>
    </figure>
  );
}

const PARTS = {
  legs: "The Steps chart shows which feet are on the ground. When a dog trots, diagonal pairs take turns.",
  wheels: "The wheels can't steer. It turns by spinning one side faster than the other.",
  rotors: "Each rotor only pushes. It tilts to move, and spins some rotors faster to turn. Air drag isn't simulated.",
};

const About = ({ machine }: { machine: Machine }) => (
  <More title="What am I looking at?">
    <div className="reading soft">
      <p>
        This is a simulated {machine.name}. A physics engine works out gravity, weight and contact 200 times a second, and this
        window draws the result live.
      </p>
      <p>
        Its <Term means="Engineers call the brain a policy or controller">brain</Term> feels the body, and sends the{" "}
        {machine.motors} motors new orders 50 times a second. A trained brain was never told how to move. It worked that out by
        practising.
      </p>
      <p>{PARTS[machine.kind]}</p>
      <p>
        <Icon name="info" size={16} /> A simulation is not a real robot, and real ones behave differently.
      </p>
    </div>
  </More>
);
