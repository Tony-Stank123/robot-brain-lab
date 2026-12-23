/** Small pieces shared by all screens. */
import { useState, type ReactNode } from "react";

export const Warning = ({ children }: { children: ReactNode }) =>
  children ? (
    <p className="warning" role="alert">
      {children}
    </p>
  ) : null;

/** Makes the pack for a real robot. That takes up to a minute, so it says what is going on. */
export function RealRobot({ brain }: { brain: string }) {
  const [state, setState] = useState<"" | "busy" | "done">("");
  const [problem, setProblem] = useState<string | null>(null);
  const get = async () => {
    setState("busy");
    setProblem(null);
    try {
      const answer = await fetch(`/api/deploy/${brain.split("/").map(encodeURIComponent).join("/")}`);
      if (!answer.ok) throw new Error((await answer.json()).detail);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(await answer.blob());
      link.download = /filename="(.+)"/.exec(answer.headers.get("Content-Disposition") ?? "")?.[1] ?? "robot.zip";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
      setState("done");
    } catch (e) {
      setProblem((e as Error).message);
      setState("");
    }
  };
  return (
    <>
      <button disabled={state === "busy"} onClick={() => void get()}>
        {state === "busy" ? "Packing and testing it" : "Export for a real robot"}
      </button>
      {state === "done" && (
        <p className="soft" role="status">
          Saved to your downloads. Read its README first: it has only been tried in a simulator, and real robots can hurt
          people.
        </p>
      )}
      <Warning>{problem}</Warning>
    </>
  );
}

interface ChoiceProps<T> {
  name: string;
  options: readonly (readonly [string, T])[];
  value: T;
  onChange: (value: T) => void;
}

export function Choice<T extends string | number>({ name, options, value, onChange }: ChoiceProps<T>) {
  return (
    <fieldset className="choice">
      <legend>{name}</legend>
      {options.map(([label, v]) => (
        <label key={label}>
          <input type="radio" name={name} checked={value === v} onChange={() => onChange(v)} />
          <span>{label}</span>
        </label>
      ))}
    </fieldset>
  );
}

interface PickProps {
  label: string;
  value: string;
  options: readonly (readonly [value: string, label: string])[];
  onChange: (value: string) => void;
}

export const Pick = ({ label, value, options, onChange }: PickProps) => (
  <label className="pick">
    <span>{label}</span>
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {options.map(([v, text]) => (
        <option key={v} value={v}>
          {text}
        </option>
      ))}
    </select>
  </label>
);

interface NumberProps {
  label: string;
  value: number;
  step?: number;
  min?: number;
  max?: number;
  onChange: (value: number) => void;
}

export const NumberBox = ({ label, value, onChange, step = 0.05, min, max }: NumberProps) => (
  <label className="pick">
    <span>{label}</span>
    <input
      type="number"
      value={Number(value.toFixed(3))}
      step={step}
      min={min}
      max={max}
      onChange={(e) => Number.isFinite(e.target.valueAsNumber) && onChange(e.target.valueAsNumber)}
    />
  </label>
);

interface SliderProps {
  plain: string;
  help: string;
  technical: string;
  min: number;
  max: number;
  step: number;
  default: number;
  unit: string;
  value: number;
  onChange: (value: number) => void;
}

export function Slider({ plain, help, technical, min, max, step, unit, value, onChange }: SliderProps) {
  return (
    <label className="slider">
      <span>
        <dfn title={technical}>{plain}</dfn>
        <output>
          {value}
          {unit}
        </output>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ "--fill": `${((value - min) / (max - min)) * 100}%` } as React.CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <small>{help}</small>
    </label>
  );
}
