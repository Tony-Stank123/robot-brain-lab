import { useEffect, useRef, useState, type PointerEvent } from "react";
import { nearest, ticks } from "./chart-maths";

export interface Point {
  x: number;
  y: number;
  good?: boolean; // dots only: filled when true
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
  band?: { from: number; to: number; label: string };
  selected?: number; // x of the highlighted dot
  onPick?: (x: number) => void;
}

const LEFT = 34;
const RIGHT = 10;
const TOP = 8;
const BOTTOM = 22;

export function Chart(props: Props) {
  const { points, dots, xMax, yMin, yMax, height, band, onPick } = props;
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(360);
  const [hover, setHover] = useState(-1);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry!.contentRect.width));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);

  const px = (x: number) => LEFT + (x / xMax) * (width - LEFT - RIGHT);
  const py = (y: number) => height - BOTTOM - ((y - yMin) / (yMax - yMin)) * (height - TOP - BOTTOM);
  const find = (e: PointerEvent) =>
    nearest(points, ((e.clientX - box.current!.getBoundingClientRect().left - LEFT) / (width - LEFT - RIGHT)) * xMax);
  const shown = points[hover];

  return (
    <div className="chart" ref={box}>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={props.label}
        className={onPick && shown ? "pick" : undefined}
        onPointerMove={(e) => setHover(find(e))}
        onPointerLeave={() => setHover(-1)}
        onClick={() => shown && onPick?.(shown.x)}
      >
        {band && (
          <>
            <rect
              className="band"
              x={LEFT}
              width={width - LEFT - RIGHT}
              y={py(band.to)}
              height={py(band.from) - py(band.to)}
            />
            <text className="band-label" x={LEFT + 6} y={py(band.to) + 14}>
              {band.label}
            </text>
          </>
        )}
        {ticks(yMin, yMax, 3).map((t) => (
          <g key={t}>
            <line className="grid" x1={LEFT} x2={width - RIGHT} y1={py(t)} y2={py(t)} />
            <text className="tick" x={LEFT - 6} y={py(t) + 4} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {ticks(0, xMax, 4).map((t) => (
          <text key={t} className="tick" x={px(t)} y={height - 6} textAnchor="middle">
            {t / 1e6}
          </text>
        ))}
        {!dots && <polyline className="line" points={points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")} />}
        {shown && <line className="cross" x1={px(shown.x)} x2={px(shown.x)} y1={TOP} y2={height - BOTTOM} />}
        {(dots ? points : shown ? [shown] : points.slice(-1)).map((p) => (
          <circle
            key={p.x}
            className={`dot ${p.good === false ? "hollow" : ""} ${p.x === props.selected ? "selected" : ""}`}
            cx={px(p.x)}
            cy={py(p.y)}
            r={p.x === props.selected ? 7 : 4.5}
          />
        ))}
      </svg>
      {shown && (
        <div
          className="tip"
          style={{ left: Math.min(Math.max(px(shown.x), 80), width - 80), top: py(shown.y) > 70 ? 0 : height - 74 }}
        >
          <b>{shown.value}</b>
          <span>{shown.note}</span>
        </div>
      )}
    </div>
  );
}
