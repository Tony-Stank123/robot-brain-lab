/** The Test screen: poke the robot yourself, race two brains, or run the fixed torture test. */
import { useEffect, useState } from "react";
import { ask, brainOptions, usePolled, type BrainChoice, type Machine } from "./api";
import { Body, STRENGTHS } from "./Body";
import { happened, send, useStatus, watch } from "./store";
import { Button, Choice, complain, Notice, Section, Select, Term } from "./ui";

interface Result {
  label: string;
  trials: number;
  survived: number;
  kept_going: number;
  recovery: number | null;
}
interface Report {
  score?: number;
  changed?: boolean; // the brain is no longer the one that was tested
  groups?: { name: string; score: number; results: Result[] }[];
  error?: string;
}
interface Torture {
  running: { id: string; progress: number } | null;
  waiting: string[];
  results: Record<string, Report>;
}

const GRIPS = [["Normal", 1], ["Wet", 0.3], ["Ice", 0.1], ["Oil", 0.04]] as const;
const SLOPES = [["Down", -10], ["Flat", 0], ["Up", 10], ["Steep", 18]] as const;
const MOTORS = [["Normal", 1], ["Tired", 0.6], ["Weak", 0.35]] as const;

export function TestScreen({ machine, item }: { machine: Machine; item: string | null }) {
  const brains = usePolled<BrainChoice[]>(`brains?for=${machine.id}`, 5, () => true);
  const mine = useStatus((s) => s.brain ?? null);
  const rival = useStatus((s) => s.rival?.brain ?? null);
  return (
    <div className="panel scrolls">
      <header>
        <h2>How much can it take?</h2>
      </header>
      <div className="lanes">
        <b className="lane a">A</b>
        <Select label="Robot A" hideLabel value={mine?.id ?? ""} options={brainOptions(brains.value, mine)} onChange={watch} />
        <b className={rival ? "lane b" : "lane"}>B</b>
        <Select
          label="Robot B"
          hideLabel
          value={rival?.id ?? ""}
          options={[{ value: "", label: "Nobody beside it" }, ...brainOptions(brains.value, rival)]}
          onChange={(id) => send({ rival: id || null })}
        />
      </div>
      <Choice
        hideName
        name="How to test"
        options={[["By hand", "hand"], ["Torture test", "torture"]] as const}
        value={item === "torture" ? "torture" : "hand"}
        onChange={(way) => (location.hash = way === "torture" ? "test/torture" : "test")}
      />
      {item === "torture" ? (
        <TortureTest machine={machine} mine={mine?.id ?? "stand"} rival={rival?.id ?? null} />
      ) : (
        <ByHand machine={machine} both={!!rival} />
      )}
    </div>
  );
}

function ByHand({ machine, both }: { machine: Machine; both: boolean }) {
  const [strength, setStrength] = useState(1.5);
  const now = useStatus((s) => ({ weak: s.weak ?? {}, grip: s.grip ?? 1, load: s.load ?? 0, slope: s.slope ?? 0 }));
  const loads = machine.kind === "legs" ? [0, 3, 6, 10] : [0, 0.2, 0.5, 1];
  const working = machine.limbs.map((l) => now.weak[l] ?? 1).filter((s) => s > 0);
  const whole = !Object.keys(now.weak).length && now.grip === 1 && !now.load && !now.slope;
  return (
    <>
      <Section title={both ? "Push both" : "Push it"}>
        <Choice name="How hard" hideName options={STRENGTHS} value={strength} onChange={setStrength} />
        <Body machine={machine} strength={strength} breakable />
        {!!machine.limbs.length && (
          <p className="small soft">
            The arrows push. Click a round {machine.kind === "legs" ? "leg" : machine.kind === "wheels" ? "wheel" : "rotor"} to make it{" "}
            <Term means="Its motors give no force at all, but the joints still move freely">limp</Term>, and again to repair it.
          </p>
        )}
      </Section>
      <Section title="Make it harder">
        {machine.kind !== "rotors" && (
          <>
            <Choice name="Floor" options={GRIPS} value={now.grip} onChange={(grip) => send({ grip })} />
            <Choice name="Hill" options={SLOPES} value={now.slope} onChange={(slope) => send({ slope })} />
            {!!now.slope && (
              <p className="small soft">It feels a {Math.abs(now.slope)} degree hill, although the floor in the picture still looks flat.</p>
            )}
          </>
        )}
        <Choice
          name="Extra weight"
          options={loads.map((kg) => [kg ? `${kg} kg` : "None", kg] as const)}
          value={now.load}
          onChange={(load) => send({ load })}
        />
        {!!machine.limbs.length && (
          <Choice
            name="Motors"
            options={MOTORS}
            value={Math.min(1, ...working)}
            onChange={(s) => machine.limbs.forEach((limb) => send({ limb: [limb, s] }))}
          />
        )}
      </Section>
      <Button icon="wrench" wide disabled={whole} onClick={() => send({ command: "heal" })}>
        Repair everything
      </Button>
    </>
  );
}

function TortureTest({ machine, mine, rival }: { machine: Machine; mine: string; rival: string | null }) {
  const torture = usePolled<Torture>("torture", 1, () => true);
  const shown = [mine, ...(rival && rival !== mine ? [rival] : [])];
  const key = (id: string) => `${machine.id}:${id}`;
  const state = torture.value;
  const running = shown.findIndex((id) => state?.running?.id === key(id));
  const busy = running >= 0 || shown.some((id) => state?.waiting.includes(key(id)));
  const reports = shown.map((id) => state?.results[key(id)]);
  const finished = !busy && reports.every((r) => r?.groups && !r.changed);
  const old = reports.flatMap((r, i) => (r?.changed ? ["AB"[i]!] : []));

  // Said again with every look at the results, so that it also counts for a goal you reach later
  useEffect(() => {
    if (finished) happened("tortured", shown.length);
  }, [state, finished]);

  const start = () => ask("torture", { brains: shown }).then(torture.refresh, complain);
  const failed = reports.findIndex((r) => r?.error);
  return (
    <>
      <p className="soft">
        Every brain gets the same shoves, floors, breakages and obstacles, 3 tries each. A try counts only if the robot stays up and
        still follows orders.
      </p>
      {busy ? (
        <div className="working">
          <p role="status">
            {running < 0 ? "Waiting for another test" : `Testing ${shown.length > 1 ? "AB"[running] : "it"}`}
            <span className="soft">{running < 0 ? "" : ` ${Math.round(state!.running!.progress * 100)}%`}</span>
          </p>
          <progress value={state?.running?.progress ?? 0} aria-label="Test progress" />
        </div>
      ) : (
        <Button className={finished ? "" : "primary"} icon="play" onClick={() => void start()}>
          {finished ? "Test again" : shown.length > 1 ? "Test both brains" : "Run the torture test"}
        </Button>
      )}
      {failed >= 0 && <Notice kind="bad">{`The test of ${"AB"[failed]} didn't finish. ${reports[failed]!.error}`}</Notice>}
      {!busy && !!old.length && (
        <Notice kind="warn">
          {shown.length > 1 ? `${old.join(" and ")} changed` : "This brain changed"} after the test, so this score is an old one. Test
          again for a new one.
        </Notice>
      )}
      <Scores both={shown.length > 1} reports={reports.map((report, i) => ({ side: "AB"[i]!, report })).filter((r) => r.report?.groups)} />
    </>
  );
}

function Scores({ both, reports }: { both: boolean; reports: { side: string; report: Report | undefined }[] }) {
  const first = reports[0]?.report;
  if (!first) return null;
  return (
    <table className="scores">
      <thead>
        <tr>
          <th scope="col">Score out of 100</th>
          {reports.map((r) => (
            <th scope="col" key={r.side}>
              {both ? <b className={`lane ${r.side.toLowerCase()}`}>{r.side}</b> : <span className="hidden">Score</span>}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        <tr className="total">
          <th scope="row">Overall</th>
          {reports.map((r) => (
            <td key={r.side}>{r.report!.score}</td>
          ))}
        </tr>
      </tbody>
      {first.groups!.map((g, i) => (
        <tbody key={g.name}>
          <tr className="group">
            <th scope="row">{g.name}</th>
            {reports.map((r) => (
              <td key={r.side}>{r.report!.groups![i]?.score}</td>
            ))}
          </tr>
          {g.results.map((row, n) => (
            <tr key={row.label}>
              <th scope="row">{row.label[0]!.toUpperCase() + row.label.slice(1)}</th>
              {reports.map((r) => (
                <td key={r.side}>
                  <Tries result={r.report!.groups![i]!.results[n]!} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      ))}
    </table>
  );
}

/** One dot for each try. A filled one stayed up and followed orders. */
function Tries({ result: r }: { result: Result }) {
  const back = r.recovery !== null ? `. Back on course after ${r.recovery.toFixed(1)} s` : "";
  return (
    <span
      className="tries"
      role="img"
      aria-label={`${r.kept_going} of ${r.trials}`}
      data-tip={`Kept going in ${r.kept_going} of ${r.trials}, stayed up in ${r.survived}${back}`}
    >
      {Array.from({ length: r.trials }, (_, i) => (
        <i key={i} className={i < r.kept_going ? "full" : undefined} />
      ))}
    </span>
  );
}
