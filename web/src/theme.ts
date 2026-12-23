/** Dark, light, or whatever Windows uses. */
import { tellWindow } from "./shell";

export type Theme = "auto" | "dark" | "light";
const KEY = "theme";
const listeners = new Set<() => void>();
const system = matchMedia("(prefers-color-scheme: light)");

export const getTheme = (): Theme => (localStorage.getItem(KEY) as Theme | null) ?? "dark";

function apply() {
  const wish = getTheme();
  const theme = wish === "auto" ? (system.matches ? "light" : "dark") : wish;
  document.documentElement.dataset.theme = theme;
  tellWindow({ theme });
  listeners.forEach((f) => f());
}

export function setTheme(theme: Theme) {
  localStorage.setItem(KEY, theme);
  apply();
}

export function onTheme(f: () => void) {
  listeners.add(f);
  return () => void listeners.delete(f);
}

export function startTheme() {
  system.addEventListener("change", apply);
  apply();
}
