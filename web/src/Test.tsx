/** The Test screen: poke the machine yourself, race two brains, or run the fixed torture test. */
import { useState } from "react";
import { ask, brainName, usePolled, type BrainChoice, type Machine } from "./api";
import type { Message, Status } from "./live";
import { Choice, Pick, Warning } from "./ui";

interface Result {
  label: string;
  trials: number;
  survived: number;
  kept_going: number;
  recovery: number | null;
}
interface Report {
  score?: number;
  groups?: { name: string; score: number; results: Result[] }[];
  error?: string;
}
interface Torture {
  running: { id: string; progress: number } | null;
  waiting: string[];
  results: Record<string, Report>;
}

interface Props {
  machine: Machine;
  status: Status;
  send: (m: Message) => void;
}

const GRIPS = [
  ["Normal", 1],
  ["Wet", 0.3],
  ["Ice", 0.1],
  ["Oil", 0.04],
] as const;
const SLOPES = [
  ["Down", -10],
  ["Flat", 0],
  ["Up", 10],
  ["Steep", 18],
] as const;
const MOTORS = [
  ["Normal", 1],
  ["Tired", 0.6],
  ["Weak", 0.35],
] as const;
const STRENGTHS = [
  ["Gentle", 0.8],
  ["Hard", 1.5],
  ["Brutal", 2.5],
] as const;

export function TestScreen({ machine, status, send }: Props) {
  const brains = usePolled<BrainChoice[]>(`brains?for=${machine.id}`, 5, () => true);
  const torture = usePolled<Torture>("torture", 1, () => true);
  const [strength, setStrength] = useState<number>(1.5);
  const [problem, setProblem] = useState<string | null>(null);
  const choices = (brains.value ?? []).map((b) => [b.id, brainName(b)] as const);
  const mine = status.brain?.id ?? "stand";
  const rival = status.rival?.brain?.id ?? null;
  const loads = machine.kind === "legs" ? [0, 3, 6, 10] : [0, 0.2, 0.5, 1];
  const strengths = machine.limbs.map((l) => status.weak?.[l] ?? 1).filter((s) => s > 0);
  const power = Math.min(1, ...strengths);
  const shown = [mine, ...(rival && rival !== mine ? [rival] : [])];
  const key = (id: string) => `${machine.id}:${id}`;
  const busy = shown.some((id) => torture.value?.running?.id === key(id) || torture.value?.waiting.includes(key(id)));

  return (
    <aside className="side" aria-label="Test">
      <h2>Try to knock it down</h2>
      <p className="soft">Give it a shove, spill something, or switch off some motors, and see how it copes.</p>
      <Choice name="Shove" options={STRENGTHS} value={strength} onChange={setStrength} />
      <div className="chips">
        <button onClick={() => send({ shove: [strength, 0] })}>From the right</button>
        <button onClick={() => send({ shove: [-strength, 0] })}>From the left</button>
        <button onClick={() => send({ shove: [0, strength] })}>From behind</button>
        <button onClick={() => send({ shove: [0, -strength] })}>Head on</button>
      </div>
      {machine.kind !== "rotors" && (
        <Choice name="Floor" options={GRIPS} value={status.grip ?? 1} onChange={(grip) => send({ grip })} />
      )}
      {machine.kind !== "rotors" && (
        <>
          <Choice name="Hill" options={SLOPES} value={status.slope ?? 0} onChange={(slope) => send({ slope })} />
          {!!status.slope && (
            <p className="soft">
              The machine feels a {Math.abs(status.slope)} degree hill, uphill to the right on the map. The picture still
              looks flat.
            </p>
          )}
        </>
      )}
      <Choice
        name="Extra weight"
        options={loads.map((kg) => [kg ? `${kg} kg` : "None", kg] as const)}
        value={status.load ?? 0}
        onChange={(load) => send({ load })}
      />
      {!!machine.limbs.length && (
        <Choice
          name="Motors"
          options={MOTORS}
          value={power}
          onChange={(s) => machine.limbs.forEach((limb) => send({ limb: [limb, s] }))}
        />
      )}
      {!!machine.limbs.length && (
        <>
          <h3>Break something</h3>
          <p className="soft">
            A broken part goes{" "}
            <dfn title="Its motors give no force at all, but the joints still move freely">limp</dfn>.
          </p>
          <div className="chips">
            {machine.limbs.map((limb) => {
              const broken = status.weak?.[limb] === 0;
              return (
                <button key={limb} aria-pressed={broken} onClick={() => send({ limb: [limb, broken ? 1 : 0] })}>
                  {limb[0]!.toUpperCase() + limb.slice(1)}
                </button>
              );
            })}
          </div>
        </>
      )}
      <button onClick={() => send({ command: "heal" })}>Repair everything</button>

      <h3>Arena</h3>
      <p className="soft">Put a second brain beside the first. Both get the same orders and the same shoves.</p>
      <Pick label="Yellow" value={mine} options={choices} onChange={(brain) => send({ brain })} />
      <Pick
        label="Blue"
        value={rival ?? ""}
        options={[["", "Nobody"], ...choices]}
        onChange={(id) => send({ rival: id || null })}
      />

      <h3>Torture test</h3>
      <p className="soft">
        The same shoves, floors, breakages and obstacles for every brain, 3 tries each. A try counts only if it stays up{" "}
        <em>and</em> still follows orders.
      </p>
      <button
        className="main"
        disabled={busy}
        onClick={() =>
          ask("torture", { brains: shown }).then(
            () => {
              setProblem(null);
              torture.refresh();
            },
            (e: Error) => setProblem(e.message),
          )
        }
      >
        {busy ? "Testing" : shown.length > 1 ? "Test both brains" : "Run the torture test"}
      </button>
      {busy && <progress value={torture.value?.running?.progress ?? 0} aria-label="Test progress" />}
      <Warning>{problem}</Warning>
      <Scores
        reports={shown
          .map((id, i) => ({
            side: i ? "Blue" : "Yellow",
            report: torture.value?.results[key(id)],
          }))
          .filter((r): r is { side: string; report: Report } => !!r.report)}
      />
    </aside>
  );
}

function Scores({ reports }: { reports: { side: string; report: Report }[] }) {
  const good = reports.filter((r) => r.report.groups);
  const failed = reports.find((r) => r.report.error);
  if (failed) return <Warning>The test of {failed.side.toLowerCase()} didn't finish. {failed.report.error}</Warning>;
  if (!good.length) return null;
  const both = good.length > 1;
  return (
    <table className="scores">
      <thead>
        <tr>
          <th scope="col">Out of 100</th>
          {good.map((r) => (
            <th scope="col" key={r.side}>
              {both ? r.side : "Score"}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        <tr className="total">
          <th scope="row">Overall</th>
          {good.map((r) => (
            <td key={r.side}>{r.report.score}</td>
          ))}
        </tr>
        {good[0]!.report.groups!.map((g, i) => [
          <tr key={g.name} className="group">
            <th scope="row">{g.name}</th>
            {good.map((r) => (
              <td key={r.side}>{r.report.groups![i]?.score}</td>
            ))}
          </tr>,
          ...g.results.map((row, n) => (
            <tr key={`${g.name} ${row.label}`}>
              <th scope="row">{row.label}</th>
              {good.map((r) => {
                const x = r.report.groups![i]!.results[n]!;
                const back = x.recovery !== null ? `. Back on course after ${x.recovery.toFixed(1)} s` : "";
                return (
                  <td key={r.side} title={`Stayed up ${x.survived} of ${x.trials}${back}`}>
                    {x.kept_going} of {x.trials}
                  </td>
                );
              })}
            </tr>
          )),
        ])}
      </tbody>
    </table>
  );
}
