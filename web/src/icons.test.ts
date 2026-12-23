import { expect, it } from "vitest";

const files = Object.keys(import.meta.glob("./icons/*.svg")).map((f) => f.slice("./icons/".length, -".svg".length));
const code = Object.values(import.meta.glob<string>("./*.{ts,tsx}", { query: "?raw", import: "default", eager: true })).join("\n");

it("has a drawing for every icon the page asks for", () => {
  const asked = [...code.matchAll(/(?:<Icon name=|icon=|icon: )"([a-z_-]+)"/g)].map((m) => m[1]);
  expect(asked.length).toBeGreaterThan(40);
  expect([...new Set(asked)].filter((name) => !files.includes(name!))).toEqual([]);
});

it("ships no icon that nothing asks for", () => {
  const known = (name: string) => code.includes(`"${name}"`) || (name.endsWith("-filled") && code.includes(`"${name.replace("-filled", "")}"`));
  expect(files.filter((name) => !known(name))).toEqual([]);
});

it("has the same logo in the app, in the tab and on the taskbar", () => {
  const read = (glob: Record<string, string>) => Object.values(glob)[0]!;
  const icon = read(import.meta.glob<string>("./icon.svg", { query: "?raw", import: "default", eager: true }));
  const mark = read(import.meta.glob<string>("./icons.tsx", { query: "?raw", import: "default", eager: true })).split("export const Mark")[1]!;
  const paths = (text: string) => [...text.matchAll(/ d="([^"]+)"/g)].map((m) => m[1]);
  expect(paths(icon)).toHaveLength(2);
  expect(paths(mark)).toEqual(paths(icon));
});
