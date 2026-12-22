/** Small pieces shared by all screens. */
import type { ReactNode } from "react";

export const Warning = ({ children }: { children: ReactNode }) =>
  children ? (
    <p className="warning" role="alert">
      {children}
    </p>
  ) : null;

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
