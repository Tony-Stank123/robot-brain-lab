/** Writes NOTICES.txt beside the page: the licence of every package that is part of it. */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { Plugin } from "vite";

const ICONS = readFileSync(join(import.meta.dirname, "src/icons/LICENSE.txt"), "utf8").trim(); // Microsoft's, also MIT
const MIT = ICONS.slice(ICONS.indexOf("Permission is hereby granted"));
const LINE = "\n\n" + "-".repeat(78) + "\n\n";

/** "C:/x/node_modules/@scope/name/file.js" gives "C:/x/node_modules/@scope/name". */
function folderOf(id: string): string | null {
  return /^\0?(.*\/node_modules\/(?:@[^/]+\/)?[^/]+)\//.exec(id.replaceAll("\\", "/"))?.[1] ?? null;
}

function notice(folder: string): string {
  const { name, version, license, author } = JSON.parse(readFileSync(join(folder, "package.json"), "utf8"));
  const file = readdirSync(folder).find((f) => /^(licen[cs]e|copying)/i.test(f));
  if (file) return `${name} ${version}\n\n${readFileSync(join(folder, file), "utf8").trim()}`;
  if (license !== "MIT") throw new Error(`${name} has the licence ${license} but no text for it. Add it by hand.`);
  const by = String(author?.name ?? author ?? `the authors of ${name}`).replace(/ <.*/, "");
  return `${name} ${version}\n\nMIT License\n\nCopyright (c) ${by}\n\n${MIT}`;
}

export function notices(): Plugin {
  return {
    name: "notices",
    apply: "build",
    generateBundle() {
      const folders = new Set([...this.getModuleIds()].map(folderOf));
      folders.delete(null);
      const parts = [...(folders as Set<string>)].filter((f) => existsSync(join(f, "package.json"))).sort().map(notice);
      this.emitFile({
        type: "asset",
        fileName: "NOTICES.txt",
        source: ["The screens of Robot Brain Lab are made with the free software below.", `Fluent UI System Icons\n\n${ICONS}`, ...parts].join(LINE) + "\n",
      });
    },
  };
}
