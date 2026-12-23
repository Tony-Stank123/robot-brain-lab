/** Up to four runs in one chart, with a legend, a shared readout and a table view. */
import { useEffect, useRef, useState } from "react";
import { nearest, ticks } from "./chart-maths";

export interface Series {
  id: string;
  name: string;
  slot: number; // which colour. It belongs to the run, so it stays when others are hidden
  points: { x: number; y: number }[];
}

const [LEFT, RIGHT, TOP, BOTTOM] = [52, 12, 10, 24];
const short = (v: number) => (Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(1) : Number(v.toPrecision(4)).toString());

export function Lines({ series, label, height = 260 }: { series: Series[]; label: string; height?: number }) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  const [at, setAt] = useState<number | null>(null);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry!.contentRect.width));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);
  const all = series.flatMap((s) => s.points);
  const xMax = Math.max(1, ...all.map((p) => p.x));
  let yMin = Math.min(...all.map((p) => p.y));
  let yMax = Math.max(...all.map((p) => p.y));
  if (!all.length) [yMin, yMax] = [0, 1];
  if (yMin > 0 && yMin < yMax * 0.5) yMin = 0;
  if (yMax === yMin) [yMin, yMax] = [yMin - 0.5, yMax + 0.5];
  const px = (x: number) => LEFT + (x / xMax) * (width - LEFT - RIGHT);
  const py = (y: number) => height - BOTTOM - ((y - yMin) / (yMax - yMin)) * (height - TOP - BOTTOM);
  const shown =
    at === null ? [] : series.map((s) => ({ s, p: s.points[nearest(s.points, at)] })).filter((r) => r.p);

  return (
    <div className="chart" ref={box}>
      <div className="legend">
        {series.map((s) => (
          <span key={s.id}>
            <i className={`slot${s.slot}`} />
            {s.name}
          </span>
        ))}
      </div>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={`${label} for ${series.map((s) => s.name).join(", ")}. The table below has the last values.`}
        onPointerMove={(e) => {
          const x = e.clientX - box.current!.getBoundingClientRect().left - LEFT;
          setAt(Math.min(1, Math.max(0, x / (width - LEFT - RIGHT))) * xMax);
        }}
        onPointerLeave={() => setAt(null)}
      >
        {ticks(yMin, yMax, 4).map((t) => (
          <g key={t}>
            <line className="grid" x1={LEFT} x2={width - RIGHT} y1={py(t)} y2={py(t)} />
            <text x={LEFT - 6} y={py(t) + 4} textAnchor="end">
              {short(t)}
            </text>
          </g>
        ))}
        {ticks(0, xMax, 5).map((t) => (
          <text key={t} x={px(t)} y={height - 6} textAnchor="middle">
            {t / 1e6}
          </text>
        ))}
        {shown[0] && <line className="cross" x1={px(at!)} x2={px(at!)} y1={TOP} y2={height - BOTTOM} />}
        {series.map((s) => (
          <polyline
            key={s.id}
            className={`line slot${s.slot}`}
            points={s.points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")}
          />
        ))}
        {shown.map(({ s, p }) => (
          <circle key={s.id} className={`dot slot${s.slot}`} cx={px(p!.x)} cy={py(p!.y)} r={4.5} />
        ))}
      </svg>
      {shown[0] && (
        <div className="tip" style={{ left: Math.min(Math.max(px(at!), 110), width - 110), top: 0 }}>
          <b>{(at! / 1e6).toFixed(1)} million steps</b>
          {shown.map(({ s, p }) => (
            <span key={s.id}>
              <i className={`slot${s.slot}`} />
              {short(p!.y)} {s.name}
            </span>
          ))}
        </div>
      )}
      <p className="axis">Million steps of practice, across.</p>
    </div>
  );
}
