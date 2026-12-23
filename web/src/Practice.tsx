/** Learning by trial and error: the computer changes the numbers of a brain made of nodes, and keeps what works better. */
import { useEffect, useRef, useState } from "react";
import { ask, usePolled, type Machine } from "./api";
import { Dots } from "./Chart";
import { sameSettings, type Design, type Drawing } from "./designs";
import { happened } from "./store";
import { Button, Choice, complain, Notice, Section, Term } from "./ui";

interface Tuning {
  state: "idle" | "running" | "done" | "failed";
  name?: string;
  robot?: string;
  tries: { score: number; kept: boolean }[];
  wanted: number;
  blocks?: Drawing | null;
  problem?: string;
}

interface Props {
  design: Design;
  machine: Machine;
  use: (blocks: Drawing) => void;
}

let searches = 0; // so that a second search tries other changes than the first

export function Practice({ design, machine, use }: Props) {
  const tuning = usePolled<Tuning>("tune", 0.7, (t) => t.state === "running");
  const [tries, setTries] = useState(40);
  const [starting, setStarting] = useState(false);
  const now = tuning.value;
  const mine = now && now.robot === machine.id && now.state !== "idle" ? now : null;
  const busy = mine?.state === "running" || starting;
  const first = mine?.tries[0]?.score; // your own numbers, which every try has to beat
  const done = Math.max(0, (mine?.tries.length ?? 0) - 1);
  const kept = mine?.tries.filter((t) => t.kept) ?? [];
  const best = kept.at(-1)?.score;
  const better = best !== undefined && first !== undefined && best > first;
  const inUse = better && !!mine?.blocks && sameSettings(mine.blocks, design.blocks!);

  const said = useRef(false);
  useEffect(() => {
    if (!better) said.current = false;
    else if (!said.current) {
      said.current = true;
      happened("practice better");
    }
  }, [better]);

  const start = async () => {
    setStarting(true);
    try {
      await ask(`tune?tries=${tries}&seed=${searches++}`, { ...design, name: design.name || "My brain" });
      happened("practice started");
      tuning.refresh();
    } catch (e) {
      complain(e);
    }
    setStarting(false);
  };
  const stop = () => ask("tune", undefined, "DELETE").then(tuning.refresh, complain);
  const amount = <Choice name="How many tries" options={[["20", 20], ["40", 40], ["100", 100]] as const} value={tries} onChange={setTries} />;

  return (
    <Section title="Let it practise">
      {!mine && (
        <p className="soft">
          The computer changes the numbers in your nodes a little, tries the result, and keeps what works better. It needs no graphics
          card. Engineers call this <Term means="A (1+1) evolution strategy: one parent, one changed copy, and the better one stays">evolution</Term>.
        </p>
      )}
      {mine && (
        <>
          <p role="status">
            {mine.state === "running" ? `Try ${Math.min(done + 1, mine.wanted)} of ${mine.wanted}. ` : `${done} tries done. `}
            {best !== undefined && first !== undefined && (
              <span className="soft">{better ? `Best score ${best.toFixed(0)}, up from ${first.toFixed(0)}.` : `It began at ${first.toFixed(0)}.`}</span>
            )}
          </p>
          <Dots tries={mine.tries} wanted={mine.wanted} />
        </>
      )}
      {mine?.state === "failed" && <Notice kind="bad">{mine.problem}</Notice>}
      {!mine && amount}
      <div className="actions">
        {better && mine?.blocks && !inUse && (
          <Button
            className={busy ? "" : "primary"}
            onClick={() => {
              use(mine.blocks!);
              happened("practice used");
            }}
          >
            Use the best one
          </Button>
        )}
        {busy ? (
          <Button icon="stop" onClick={() => void stop()}>
            Stop
          </Button>
        ) : (
          <Button className={better && !inUse ? "" : "primary"} icon="arrow_sync" onClick={() => void start()}>
            {mine ? "Practise again" : "Practise"}
          </Button>
        )}
      </div>
      {inUse && <p className="small soft">Your nodes have the best numbers now.</p>}
      {mine?.state === "done" && !better && <p className="small soft">Nothing beat your own numbers this time. Every new search tries other changes.</p>}
      {mine && (
        <p className="small soft">
          100 is following two orders perfectly: straight on, and round a bend. Falling or drifting costs points. Filled dots beat
          everything before them.
        </p>
      )}
      {mine && !busy && amount}
    </Section>
  );
}
