import { describe, expect, it } from "vitest";
import { sameSettings, type Drawing } from "./designs";

const trot = (settings: Record<string, number>, x = 0): Drawing => ({
  nodes: [
    { id: "b1", kind: "sense", settings: { sense: "command.0" }, x, y: 0 },
    { id: "move", kind: "trot", settings, x: 380, y: 90 },
  ],
  links: [{ from: "b1", to: "move", port: "forward" }],
});

describe("comparing drawings", () => {
  it("sees that the numbers are the same, in any order and wherever the nodes stand", () => {
    expect(sameSettings(trot({ lift: 1, speed: 3 }), trot({ speed: 3, lift: 1 }, 200))).toBe(true);
  });
  it("sees a changed number and a missing node", () => {
    expect(sameSettings(trot({ lift: 1, speed: 3 }), trot({ lift: 1.2, speed: 3 }))).toBe(false);
    expect(sameSettings(trot({ lift: 1 }), { nodes: [], links: [] })).toBe(false);
  });
});
