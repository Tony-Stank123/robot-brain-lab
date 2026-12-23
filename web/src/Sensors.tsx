/** Extra sensors to switch on, for a brain made of code and for training. */
import { Section, Switch } from "./ui";

interface Props {
  all: string[];
  used: string[];
  onChange: (used: string[]) => void;
}

export function SensorTicks({ all, used, onChange }: Props) {
  if (!all.length) return null;
  return (
    <Section title="Extra sensors it can feel">
      {all.map((s) => (
        <Switch key={s} label={s} checked={used.includes(s)} onChange={(on) => onChange(on ? [...used, s] : used.filter((u) => u !== s))} />
      ))}
    </Section>
  );
}
