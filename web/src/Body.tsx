/** The robot from above, facing up: push it from any side, and switch off a leg, wheel or rotor. */
import type { Machine } from "./api";
import { Icon } from "./icons";
import { send, useStatus } from "./store";
import { Button, IconButton } from "./ui";

export const STRENGTHS = [
  ["Gentle", 0.8],
  ["Hard", 1.5],
  ["Brutal", 2.5],
] as const;

const SIDES = [
  { name: "Push it head on", at: "top", icon: "arrow_down", way: [0, -1] },
  { name: "Push it from the left", at: "left", icon: "arrow_right", way: [-1, 0] },
  { name: "Push it from the right", at: "right", icon: "arrow_left", way: [1, 0] },
  { name: "Push it from behind", at: "bottom", icon: "arrow_up", way: [0, 1] },
] as const;

const SHARE = 0.63; // one unit of the drawing, in % of the square around it

const capital = (s: string) => s[0]!.toUpperCase() + s.slice(1);

interface Props {
  machine: Machine;
  strength: number;
  breakable?: boolean;
}

export function Body({ machine, strength, breakable }: Props) {
  const weak = useStatus((s) => s.weak ?? {});
  const on = useStatus((s) => s.state !== "starting" && s.state !== "stopped" && s.state !== "lost");
  const four = machine.limbs.length === 4 && machine.limbs.every((l) => /front|rear/.test(l) && /left|right/.test(l));
  const [X, Y] = machine.kind === "rotors" ? [34, 30] : [36, 27];
  const flip = (limb: string) => send({ limb: [limb, weak[limb] === 0 ? 1 : 0] });
  return (
    <div className="body-map">
      <div className={`from-above ${machine.kind}`}>
        <svg viewBox="-50 -60 100 120" aria-hidden="true">
          {machine.kind === "rotors" ? (
            <path className="limb" d={`M${-X}${-Y} ${X} ${Y}M${X}${-Y} ${-X} ${Y}`} />
          ) : (
            <path className="limb" d={`M${-X}${-Y}H${X}M${-X} ${Y}H${X}`} />
          )}
          <rect x="-15" y="-36" width="30" height="72" rx="9" />
          <path className="nose" d="M-6-28 0-33 6-28" />
          {!(breakable && four) &&
            [-1, 1].flatMap((x) => [-1, 1].map((y) => <circle key={`${x}${y}`} cx={x * X} cy={y * Y} r="8" />))}
        </svg>
        {SIDES.map((s) => (
          <IconButton
            key={s.at}
            icon={s.icon}
            label={s.name}
            kind="raised"
            className={`push ${s.at}`}
            disabled={!on}
            onClick={() => send({ shove: [s.way[0] * strength, s.way[1] * strength] })}
          />
        ))}
        {breakable &&
          four &&
          machine.limbs.map((limb) => {
            const broken = weak[limb] === 0;
            const [x, y] = [/left/.test(limb) ? -1 : 1, /front/.test(limb) ? -1 : 1];
            return (
              <button
                key={limb}
                type="button"
                className={broken ? "limb-button broken" : "limb-button"}
                style={{ left: `${50 + x * X * SHARE}%`, top: `${50 + y * Y * SHARE}%` }}
                aria-pressed={broken}
                aria-label={`${capital(limb)}, ${broken ? "limp" : "working"}`}
                data-tip={broken ? `${capital(limb)} is limp. Click to repair it` : `${capital(limb)}. Click to make it limp`}
                disabled={!on}
                onClick={() => flip(limb)}
              >
                {broken && <Icon name="dismiss" size={16} />}
              </button>
            );
          })}
      </div>
      {breakable && !four && !!machine.limbs.length && (
        <div className="actions">
          {machine.limbs.map((limb) => (
            <Button key={limb} small className={weak[limb] === 0 ? "on" : ""} aria-pressed={weak[limb] === 0} onClick={() => flip(limb)}>
              {capital(limb)}
            </Button>
          ))}
        </div>
      )}
    </div>
  );
}
