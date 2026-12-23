/** Every chart that isn't live: tries, saved brains, scores, and runs side by side. */
import { useEffect, useRef, useState, type ReactNode } from "react";
import { nearest, ticks } from "./chart-maths";

const RIGHT = 10;
const TOP = 10;
const BOTTOM = 24;

function useWidth() {
  const box = useRef<HTMLElement>(null);
  const [width, setWidth] = useState(340);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(200, entry!.contentRect.width)));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);
  return [box, width] as const;
}

interface AxesProps {
  width: number;
  height: number;
  left: number;
  px: (x: number) => number;
  py: (y: number) => number;
  xs: [at: number, label: string][];
  ys: [at: number, label: string][];
}

const Axes = ({ width, height, left, px, py, xs, ys }: AxesProps) => (
  <>
    {ys.map(([t, label]) => (
      <g key={t}>
        <line className={t === 0 ? "grid zero" : "grid"} x1={left} x2={width - RIGHT} y1={py(t)} y2={py(t)} />
        <text x={left - 8} y={py(t) + 4} textAnchor="end">
          {label}
        </text>
      </g>
    ))}
    {xs.map(([t, label]) => {
      const edge = px(t) > width - 20; // the last one would stick out
      return (
        <text key={t} x={edge ? width - 1 : px(t)} y={height - 6} textAnchor={edge ? "end" : "middle"}>
          {label}
        </text>
      );
    })}
  </>
);

/** Follows the pointer along the chart. */
function Tip({ x, width, children }: { x: number; width: number; children: ReactNode }) {
  return (
    <div className="tip" style={x > width / 2 ? { right: width - x + 12 } : { left: x + 12 }}>
      {children}
    </div>
  );
}

const plain = (values: number[]): [number, string][] => values.map((v) => [v, String(v)]);
const inMillions = (values: number[]): [number, string][] => values.map((v) => [v, `${v / 1e6}${v ? "M" : ""}`]);

export interface Point {
  x: number;
  y: number;
  good?: boolean; // dots only: filled when true
  small?: boolean; // dots only: there is nothing to open behind it
  value: string; // tooltip, first line
  note: string; // tooltip, second line
}

interface Props {
  label: string; // for screen readers
  points: Point[];
  dots?: boolean;
  xMax: number;
  yMin: number;
  yMax: number;
  height: number;
  unit: string; // what the height means
  band?: { from: number; to: number; label: string };
  selected?: number; // x of the highlighted dot
  onPick?: (x: number) => void;
}

/** One series against steps of practice. */
export function Chart({ points, dots, xMax, yMin, yMax, height, unit, band, onPick, label, selected }: Props) {
  const [box, width] = useWidth();
  const [hover, setHover] = useState(-1);
  const left = 34;
  const px = (x: number) => left + (x / xMax) * (width - left - RIGHT);
  const py = (y: number) => height - BOTTOM - ((y - yMin) / (yMax - yMin)) * (height - TOP - BOTTOM);
  const find = (e: { clientX: number }) =>
    nearest(points, ((e.clientX - box.current!.getBoundingClientRect().left - left) / (width - left - RIGHT)) * xMax);
  const shown = points[hover];
  return (
    <figure className="chart" ref={box}>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={label}
        className={onPick && shown ? "pick" : undefined}
        onPointerDown={(e) => setHover(find(e))}
        onPointerMove={(e) => setHover(find(e))}
        onPointerLeave={() => setHover(-1)}
        onClick={(e) => {
          const picked = points[find(e)]; // a finger taps without moving there first
          if (picked) onPick?.(picked.x);
        }}
      >
        {band && (
          <>
            <rect className="band" x={left} width={width - left - RIGHT} y={py(band.to)} height={py(band.from) - py(band.to)} />
            <text x={left + 7} y={py(band.to) + 15}>
              {band.label}
            </text>
          </>
        )}
        <Axes {...{ width, height, left, px, py }} ys={plain(ticks(yMin, yMax, 3))} xs={inMillions(ticks(0, xMax, 4))} />
        {!dots && <polyline className="line" points={points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")} />}
        {shown && <line className="cross" x1={px(shown.x)} x2={px(shown.x)} y1={TOP} y2={height - BOTTOM} />}
        {(dots ? points : shown ? [shown] : points.slice(-1)).map((p) => (
          <circle
            key={p.x}
            className={`dot${p.good === false ? " hollow" : ""}${p.x === selected ? " selected" : ""}`}
            cx={px(p.x)}
            cy={py(p.y)}
            r={p.x === selected ? 7 : p.small ? 3 : 5}
          />
        ))}
      </svg>
      <figcaption>{unit}, against steps of practice</figcaption>
      {shown && (
        <Tip x={px(shown.x)} width={width}>
          <b>{shown.value}</b>
          <span>{shown.note}</span>
        </Tip>
      )}
    </figure>
  );
}

/** Your own numbers at 0, one dot for every try, and a line for the best so far. */
export function Dots({ tries, wanted }: { tries: { score: number; kept: boolean }[]; wanted: number }) {
  const [box, width] = useWidth();
  const [hover, setHover] = useState(-1);
  const [left, height] = [34, 150];
  const low = Math.max(-100, Math.min(0, ...tries.map((t) => t.score)));
  const px = (i: number) => left + 6 + (i / Math.max(1, wanted)) * (width - left - RIGHT - 8);
  const py = (v: number) => height - BOTTOM - ((Math.max(low, v) - low) / (100 - low)) * (height - TOP - BOTTOM);
  let top = -Infinity;
  const path = tries.map((t, i) => {
    const before = top;
    top = Math.max(top, t.score);
    return `${i ? `L${px(i)} ${py(before)}` : `M${px(0)} ${py(top)}`}L${px(i)} ${py(top)}`;
  });
  const shown = tries[hover];
  return (
    <figure className="chart" ref={box}>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={`Scores of ${tries.length - 1} tries. The best is ${top.toFixed(0)}`}
        onPointerMove={(e) => {
          const x = e.clientX - box.current!.getBoundingClientRect().left;
          setHover(nearest(tries.map((_, i) => ({ x: px(i) })), x));
        }}
        onPointerLeave={() => setHover(-1)}
      >
        <Axes {...{ width, height, left, px, py }} ys={plain(ticks(low, 100, 3))} xs={plain(ticks(0, wanted, 4))} />
        <path className="best" d={path.join("")} />
        {tries.map((t, i) => (
          <circle key={i} className={t.kept ? "dot" : "dot hollow"} cx={px(i)} cy={py(t.score)} r={i === hover ? 5.5 : t.kept ? 4.5 : 3} />
        ))}
      </svg>
      {shown && (
        <Tip x={px(hover)} width={width}>
          <b>Score {shown.score.toFixed(0)}</b>
          <span>{hover ? `Try ${hover}, ${shown.kept ? "kept" : "dropped"}` : "Your own numbers"}</span>
        </Tip>
      )}
    </figure>
  );
}

export interface Series {
  id: string;
  name: string;
  slot: number; // which colour. It belongs to the run, so it stays when others are hidden
  points: { x: number; y: number }[];
}

const short = (v: number) =>
  Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(1) : Number(v.toPrecision(4)).toString();

interface LinesProps {
  series: Series[];
  label: string;
  height: number;
  at: number | null; // steps under the pointer. Charts beside each other share it
  onAt: (at: number | null) => void;
}

/** Up to four runs in one chart, with a shared readout. */
export function Lines({ series, label, height, at, onAt }: LinesProps) {
  const [box, width] = useWidth();
  const [own, setOwn] = useState(false); // only the chart under the pointer shows its values in a box
  const left = 52;
  const all = series.flatMap((s) => s.points);
  const xMax = Math.max(1, ...all.map((p) => p.x));
  let yMin = Math.min(...all.map((p) => p.y));
  let yMax = Math.max(...all.map((p) => p.y));
  if (!all.length) [yMin, yMax] = [0, 1];
  if (yMin > 0 && yMin < yMax * 0.5) yMin = 0;
  if (yMax === yMin) [yMin, yMax] = [yMin - 0.5, yMax + 0.5];
  const px = (x: number) => left + (x / xMax) * (width - left - RIGHT);
  const py = (y: number) => height - BOTTOM - ((y - yMin) / (yMax - yMin)) * (height - TOP - BOTTOM);
  const here = at === null || at > xMax ? null : at;
  const shown = here === null ? [] : series.map((s) => ({ s, p: s.points[nearest(s.points, here)] })).filter((r) => r.p);
  return (
    <figure className="chart" ref={box}>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={`${label} for ${series.map((s) => s.name).join(", ")}`}
        onPointerMove={(e) => {
          const x = e.clientX - box.current!.getBoundingClientRect().left - left;
          setOwn(true);
          onAt(Math.min(1, Math.max(0, x / (width - left - RIGHT))) * xMax);
        }}
        onPointerLeave={() => (setOwn(false), onAt(null))}
      >
        <Axes
          {...{ width, height, left, px, py }}
          ys={ticks(yMin, yMax, 4).map((t) => [t, short(t)])}
          xs={inMillions(ticks(0, xMax, 5))}
        />
        {shown[0] && <line className="cross" x1={px(here!)} x2={px(here!)} y1={TOP} y2={height - BOTTOM} />}
        {series.map((s) => (
          <polyline key={s.id} className={`line slot${s.slot}`} points={s.points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")} />
        ))}
        {shown.map(({ s, p }) => (
          <circle key={s.id} className={`dot slot${s.slot}`} cx={px(p!.x)} cy={py(p!.y)} r={4.5} />
        ))}
      </svg>
      {!all.length && <p className="empty soft">None of these runs measured this.</p>}
      {shown[0] && own && (
        <Tip x={px(here!)} width={width}>
          <b>{(here! / 1e6).toFixed(1)} million steps</b>
          {shown.map(({ s, p }) => (
            <span key={s.id}>
              <i className={`swatch slot${s.slot}`} />
              <b>{short(p!.y)}</b> {s.name}
            </span>
          ))}
        </Tip>
      )}
    </figure>
  );
}

interface Bar {
  label: string;
  value: number;
  note: string;
  kind: "mine" | "wrong" | "other";
}

/** Values beside each other, from a common zero line. */
export function Bars({ rows, label }: { rows: Bar[]; label: string }) {
  const low = Math.min(0, ...rows.map((r) => r.value));
  const high = Math.max(1e-9, ...rows.map((r) => r.value));
  const at = (v: number) => ((v - low) / (high - low)) * 100;
  return (
    <table className="bars" aria-label={label}>
      <tbody>
        {rows.map((r) => (
          <tr key={r.label} className={r.kind}>
            <th scope="row">
              {r.label}
              <small>{r.note}</small>
            </th>
            <td className="range">
              <span className="track">
                <i style={{ left: `${at(Math.min(0, r.value))}%`, width: `${Math.max(0.6, at(Math.max(0, r.value)) - at(Math.min(0, r.value)))}%` }} />
              </span>
            </td>
            <td>{r.value.toFixed(high < 10 ? 2 : 1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** A mean with its range, on a scale from `low` to `high`. */
export function Interval({ mean, from, to, low, high }: { mean: number; from?: number | null; to?: number | null; low: number; high: number }) {
  const at = (v: number) => `${2 + (96 * (Math.max(low, v) - low)) / (high - low)}%`;
  return (
    <svg className="interval" width="100%" height="22" aria-hidden="true">
      <line className="grid" x1="2%" x2="98%" y1="11" y2="11" />
      {from != null && to != null && <line className="span" x1={at(from)} x2={at(to)} y1="11" y2="11" />}
      <circle className="dot" cx={at(mean)} cy="11" r="4.5" />
    </svg>
  );
}
