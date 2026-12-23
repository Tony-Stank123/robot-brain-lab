/** Small pieces shared by all screens. */
import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ButtonHTMLAttributes,
  type ReactNode,
  type RefObject,
} from "react";
import { Icon } from "./icons";
import { tellWindow } from "./shell";

const join = (...names: (string | false | null | undefined)[]) => names.filter(Boolean).join(" ");

/** Puts a floating thing next to what it belongs to, and keeps it inside the window. */
function place(floating: HTMLElement, anchor: Element, middle = false) {
  const a = anchor.getBoundingClientRect();
  const { offsetWidth: w, offsetHeight: h } = floating;
  const left = middle ? a.left + a.width / 2 - w / 2 : a.left + w > innerWidth - 8 ? a.right - w : a.left;
  const below = a.bottom + h + 12 < innerHeight || a.top < h + 12;
  floating.style.left = `${Math.max(8, Math.min(left, innerWidth - w - 8))}px`;
  floating.style.top = `${below ? a.bottom + (middle ? 7 : 0) : a.top - h - (middle ? 7 : 10)}px`;
}

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  icon?: string;
  tip?: string;
  kind?: "primary" | "plain" | "raised" | "danger" | "on";
  small?: boolean;
  wide?: boolean;
  "data-first"?: boolean; // where a dialog puts the focus
  ref?: RefObject<HTMLButtonElement | null>;
}

export function Button({ icon, tip, kind, small, wide, className, children, ...rest }: ButtonProps) {
  return (
    <button
      type="button"
      className={join("button", kind, small && "small", wide && "wide", className)}
      data-tip={tip}
      {...rest}
    >
      {icon && <Icon name={icon} size={small ? 16 : undefined} />}
      {children}
    </button>
  );
}

/** A button with only a picture. Its name appears as a hint. */
export function IconButton({ icon, label, keys, kind = "plain", className, ...rest }: ButtonProps & { label: string; keys?: string }) {
  return (
    <button
      type="button"
      className={join("button square", kind, className)}
      aria-label={label}
      data-tip={keys ? `${label} (${keys})` : label}
      {...rest}
    >
      <Icon name={icon!} />
    </button>
  );
}

/** Text in which `words between backticks` are code. */
export const Prose = ({ text }: { text: string }) => text.split("`").map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part));

/** A word with an explanation behind it. */
export const Term = ({ children, means }: { children: ReactNode; means: string }) => (
  <dfn tabIndex={0} data-tip={means} aria-description={means}>
    {children}
  </dfn>
);

/** The one hint of the page. It shows the `data-tip` of whatever the pointer or the keyboard is on. */
export function Hints() {
  const tip = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let timer = 0;
    let on: HTMLElement | null = null;
    // What it says can change under the pointer, such as "Pause" to "Resume".
    const words = new MutationObserver(() => {
      if (on?.dataset.tip) tip.current!.textContent = on.dataset.tip;
      else hide();
    });
    const hide = () => {
      clearTimeout(timer);
      words.disconnect();
      on = null;
      if (tip.current?.matches(":popover-open")) tip.current.hidePopover();
    };
    const show = (e: Event, wait: number) => {
      const target = e.target instanceof Element ? e.target.closest<HTMLElement>("[data-tip]") : null;
      if (target === on) return;
      hide();
      if (!target) return;
      on = target;
      timer = window.setTimeout(() => {
        if (!target.isConnected || !target.dataset.tip) return;
        tip.current!.textContent = target.dataset.tip;
        tip.current!.showPopover();
        place(tip.current!, target, true);
        words.observe(target, { attributeFilter: ["data-tip"] });
      }, wait);
    };
    const over = (e: Event) => show(e, 450);
    const focus = (e: Event) => (e.target as Element).matches(":focus-visible") && show(e, 200);
    const key = (e: KeyboardEvent) => e.key === "Escape" && hide();
    const options = { capture: true };
    addEventListener("pointerover", over);
    addEventListener("focusin", focus);
    addEventListener("focusout", hide);
    addEventListener("pointerdown", hide, options);
    addEventListener("scroll", hide, options);
    addEventListener("keydown", key);
    return () => {
      hide();
      removeEventListener("pointerover", over);
      removeEventListener("focusin", focus);
      removeEventListener("focusout", hide);
      removeEventListener("pointerdown", hide, options);
      removeEventListener("scroll", hide, options);
      removeEventListener("keydown", key);
    };
  }, []);
  return <div id="hint" role="tooltip" popover="manual" ref={tip} />;
}

/** Things to do, behind one button. */
export function Menu({ button, children }: { button: Omit<ButtonProps, "children"> & { label: string; text?: ReactNode }; children: ReactNode }) {
  const id = useId();
  const menu = useRef<HTMLDivElement>(null);
  const anchor = useRef<HTMLButtonElement>(null);
  const { label, text, ...rest } = button;
  return (
    <>
      {text ? (
        <Button ref={anchor} popoverTarget={id} aria-label={label} {...rest}>
          {text}
        </Button>
      ) : (
        <IconButton ref={anchor} popoverTarget={id} label={label} {...rest} />
      )}
      <div
        id={id}
        ref={menu}
        popover="auto"
        className="menu"
        onToggle={(e) => {
          if (e.newState !== "open") return;
          place(menu.current!, anchor.current!);
          menu.current!.querySelector<HTMLElement>("button:enabled, a")?.focus({ preventScroll: true });
        }}
        onClick={(e) => (e.target as Element).closest("button, a") && menu.current!.hidePopover()}
        onKeyDown={(e) => {
          const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
          if (!step) return;
          e.preventDefault();
          const items = [...menu.current!.querySelectorAll<HTMLElement>("button:enabled, a, input")];
          const at = items.indexOf(document.activeElement as HTMLElement);
          items[(at + step + items.length) % items.length]?.focus();
        }}
      >
        {children}
      </div>
    </>
  );
}

export const MenuItem = ({ icon, danger, children, ...rest }: ButtonProps & { danger?: boolean }) => (
  <button type="button" className={danger ? "danger" : undefined} {...rest}>
    {icon && <Icon name={icon} />}
    {children}
  </button>
);

/** Good to know, a warning, or a problem. */
export const Notice = ({ kind, children }: { kind?: "bad" | "warn"; children: ReactNode }) =>
  children ? (
    <div className={join("notice", kind)} role={kind === "bad" ? "alert" : undefined}>
      <Icon name={kind ? "warning" : "info"} />
      <div>{children}</div>
    </div>
  ) : null;

export const Section = ({ title, side, children }: { title?: ReactNode; side?: ReactNode; children: ReactNode }) => (
  <section className="section">
    {title && (
      <header>
        <h3>{title}</h3>
        {side}
      </header>
    )}
    {children}
  </section>
);

export const More = ({ title, open, children }: { title: string; open?: boolean; children: ReactNode }) => (
  <details className="more" open={open}>
    <summary>
      <Icon name="chevron_right" size={16} />
      {title}
    </summary>
    <div>{children}</div>
  </details>
);

interface ChoiceProps<T> {
  name: string;
  options: readonly (readonly [string, T])[];
  value: T;
  onChange: (value: T) => void;
  hideName?: boolean;
}

/** One out of a few, all in sight. */
export function Choice<T extends string | number>({ name, options, value, onChange, hideName }: ChoiceProps<T>) {
  const id = useId();
  return (
    <fieldset className="segments">
      <legend className={hideName ? "hidden" : undefined}>{name}</legend>
      <div>
        {options.map(([label, v]) => (
          <label key={label}>
            <input type="radio" name={id} checked={value === v} onChange={() => onChange(v)} />
            <span>{label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export interface Option {
  value: string;
  label: string;
  note?: string;
  group?: string;
  disabled?: boolean;
}
interface SelectProps {
  label: string;
  value: string;
  options: Option[];
  onChange: (value: string) => void;
  hideLabel?: boolean;
  empty?: string; // shown while nothing is chosen
  tip?: string;
}

/** One out of many. */
export function Select({ label, value, options, onChange, hideLabel, empty, tip }: SelectProps) {
  const groups = [...new Set(options.map((o) => o.group ?? ""))];
  const current = options.find((o) => o.value === value);
  const row = (o: Option) => (
    <option key={o.value} value={o.value} disabled={o.disabled}>
      {o.label}
      {o.note && <small> {o.note}</small>}
    </option>
  );
  const list = (
    <select
      className="input"
      value={value}
      aria-label={hideLabel ? label : undefined}
      data-tip={tip}
      onChange={(e) => onChange(e.target.value)}
    >
      <button type="button">
        <span className="selected">{current?.label ?? empty ?? ""}</span>
      </button>
      {!current && (
        <option value={value} hidden>
          {empty}
        </option>
      )}
      {groups.map((g) =>
        g ? (
          <optgroup key={g} label={g}>
            <legend>{g}</legend>
            {options.filter((o) => o.group === g).map(row)}
          </optgroup>
        ) : (
          options.filter((o) => !o.group).map(row)
        ),
      )}
    </select>
  );
  if (hideLabel) return list;
  return (
    <label className="field">
      <span>{label}</span>
      {list}
    </label>
  );
}

interface NumberProps {
  label: string;
  value: number;
  unit?: string;
  step?: number;
  min?: number;
  max?: number;
  onChange: (value: number) => void;
}

/** Type a number. What you type is kept as it is until you leave the field. */
export function NumberField({ label, value, unit, onChange, step = 0.05, min, max }: NumberProps) {
  const [typed, setTyped] = useState<string | null>(null);
  return (
    <label className="field inline">
      <span>{label}</span>
      <span className="with-unit">
        <input
          className="input"
          type="number"
          value={typed ?? String(Number(value.toFixed(3)))}
          step={step}
          min={min}
          max={max}
          onChange={(e) => {
            setTyped(e.target.value);
            const n = e.target.valueAsNumber;
            if (Number.isFinite(n) && n >= (min ?? -Infinity) && n <= (max ?? Infinity)) onChange(n);
          }}
          onBlur={() => setTyped(null)}
        />
        {unit && <i>{unit}</i>}
      </span>
    </label>
  );
}

interface SliderProps {
  plain: string;
  help?: string;
  technical?: string;
  min: number;
  max: number;
  step: number;
  default: number;
  unit: string;
  value: number;
  onChange: (value: number) => void;
}

export function Slider({ plain, help, technical, min, max, step, unit, value, onChange, ...rest }: SliderProps) {
  const id = useId();
  const changed = value !== rest.default;
  return (
    <div className={join("slider", changed && "changed")}>
      <div className="slider-head">
        <label htmlFor={id}>{technical ? <Term means={technical}>{plain}</Term> : plain}</label>
        <output htmlFor={id}>
          {value}
          {unit}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        data-tip={changed ? `Double-click for the standard, ${rest.default}${unit}` : undefined}
        style={{ "--fill": `${((value - min) / (max - min)) * 100}%` } as React.CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
        onDoubleClick={() => onChange(rest.default)}
      />
      {help && <small>{help}</small>}
    </div>
  );
}

interface SwitchProps {
  label: string;
  help?: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (on: boolean) => void;
}

export const Switch = ({ label, help, checked, disabled, onChange }: SwitchProps) => (
  <label className="switch">
    <input type="checkbox" role="switch" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
    <span>
      {label}
      {help && <small>{help}</small>}
    </span>
  </label>
);

interface DialogProps {
  title: string;
  wide?: number;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
  className?: string;
}

/** A window inside the page. Escape and a click beside it close it. */
export function Dialog({ title, wide, onClose, children, footer, className }: DialogProps) {
  const box = useRef<HTMLDialogElement>(null);
  const id = useId();
  useLayoutEffect(() => {
    const dialog = box.current!;
    dialog.showModal();
    tellWindow({ dim: true });
    // Browsers would start on the Close button
    (dialog.querySelector<HTMLElement>("[data-first]") ?? dialog).focus();
    return () => {
      dialog.close(); // this also puts the focus back where it was
      tellWindow({ dim: document.querySelector("dialog:modal") !== null });
    };
  }, []);
  return (
    <dialog
      ref={box}
      tabIndex={-1}
      className={className}
      aria-labelledby={id}
      onClose={(e) => e.target === box.current && onClose()}
      onPointerDown={(e) => {
        const r = box.current!.getBoundingClientRect();
        const outside = e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        if (e.target === box.current && outside) box.current!.close();
      }}
      style={wide ? ({ "--wide": `${wide}px` } as React.CSSProperties) : undefined}
    >
      <header>
        <h2 id={id}>{title}</h2>
        <IconButton icon="dismiss" label="Close" onClick={() => box.current!.close()} />
      </header>
      <div className="body scrolls">{children}</div>
      {footer && <footer>{footer}</footer>}
    </dialog>
  );
}

/** A value that lives outside React, for things any part of the page may show. */
function shared<T>(value: T) {
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set: (next: T) => {
      value = next;
      listeners.forEach((f) => f());
    },
    use: () =>
      useSyncExternalStore(
        (f) => (listeners.add(f), () => listeners.delete(f)),
        () => value,
      ),
  };
}

interface Question {
  title: string;
  body: string;
  action: string; // what the button says
  danger?: boolean;
}
const question = shared<(Question & { answer: (yes: boolean) => void }) | null>(null);

/** Ask before something that can't be undone. */
export const sure = (q: Question) => new Promise<boolean>((answer) => question.set({ ...q, answer }));

export function Questions() {
  const now = question.use();
  if (!now) return null;
  const finish = (yes: boolean) => {
    now.answer(yes);
    question.set(null);
  };
  return (
    <Dialog
      key={now.title}
      title={now.title}
      wide={420}
      onClose={() => finish(false)}
      footer={
        <>
          <Button onClick={() => finish(false)} data-first={now.danger || undefined}>
            Cancel
          </Button>
          <Button className={now.danger ? "primary danger" : "primary"} onClick={() => finish(true)} data-first={!now.danger || undefined}>
            {now.action}
          </Button>
        </>
      }
    >
      <p className="soft">{now.body}</p>
    </Dialog>
  );
}

interface Toast {
  id: number;
  text: string;
  bad?: boolean;
  action?: { label: string; do: () => void };
}
const toasts = shared<Toast[]>([]);
let count = 0;

/** A short message at the bottom of the window. Problems stay until they are closed. */
export function say(text: string, more: Omit<Toast, "id" | "text"> = {}) {
  const id = ++count;
  toasts.set([...toasts.get().filter((t) => t.text !== text).slice(-2), { id, text, ...more }]);
  if (!more.bad) setTimeout(() => toasts.set(toasts.get().filter((t) => t.id !== id)), more.action ? 9000 : 5000);
}
export const complain = (e: unknown) => say(e instanceof Error ? e.message : String(e), { bad: true });

export function Toasts() {
  const now = toasts.use();
  const box = useRef<HTMLDivElement>(null);
  const close = (id: number) => toasts.set(toasts.get().filter((t) => t.id !== id));
  useEffect(() => {
    // Shown again each time, so that it lands on top of an open dialog
    if (box.current!.matches(":popover-open")) box.current!.hidePopover();
    if (now.length) box.current!.showPopover();
  }, [now]);
  return (
    <div className="toasts" popover="manual" ref={box} role="status">
      {now.map((t) => (
        <div key={t.id} className={t.bad ? "toast bad" : "toast"}>
          {t.bad && <Icon name="warning" />}
          <span>{t.text}</span>
          {t.action && (
            <Button small onClick={() => (t.action!.do(), close(t.id))}>
              {t.action.label}
            </Button>
          )}
          <IconButton icon="dismiss" label="Close this message" onClick={() => close(t.id)} />
        </div>
      ))}
    </div>
  );
}
