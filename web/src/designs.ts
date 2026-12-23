/** Brains you design yourself, as the engine describes them. */

export interface Drawing {
  nodes: { id: string; kind: string; settings?: Record<string, number | string>; x?: number; y?: number }[];
  links: { from: string; to: string; port: string }[];
}

/** Do both have the same values in the same nodes? Where the nodes stand doesn't matter. */
export function sameSettings(a: Drawing, b: Drawing): boolean {
  const values = (d: Drawing) => new Map(d.nodes.map((n) => [n.id, JSON.stringify(Object.entries(n.settings ?? {}).sort())]));
  const [left, right] = [values(a), values(b)];
  return left.size === right.size && [...left].every(([id, v]) => right.get(id) === v);
}

export interface Design {
  name: string;
  robot: string;
  kind: "blocks" | "code";
  blocks?: Drawing;
  code?: string;
  sensors?: Record<string, string> | string[];
}

export interface Problem {
  message: string;
  node: string | null;
}

interface Setting {
  name: string;
  label: string;
  default: number | string;
  low: number;
  high: number;
  choices: "" | "senses" | "motors";
}

export interface Editor {
  robot: string;
  blocks: Record<
    string,
    { label: string; help: string; ports: [string, string][]; settings: Setting[]; output: boolean }
  >;
  senses: Record<string, { label: string; sense: string }>;
  motors: string[];
  motor_names: string[];
  sizes: Record<string, number>;
  sensors: Record<string, string[]>;
  broken_sensors: Record<string, string>;
  starter: Drawing;
}

/** What a new code brain starts as: it works straight away, and explains itself. */
export function firstCode(editor: Editor): string {
  const senses = Object.entries(editor.sizes)
    .map(([name, size]) => `#   senses["${name}"]: ${size} number${size > 1 ? "s" : ""}`)
    .join("\n");
  const motors = editor.motor_names.map((m, i) => `#   ${i}: ${m}`).join("\n");
  return `# This runs 50 times a second. It must return one number for each motor.
# 0 means rest, and 1 is a big movement.
#
# What you can feel:
${senses}
#
# The motors, in order:
${motors}

import math


def act(senses, memory):
    memory["time"] = memory.get("time", 0) + 0.02  # memory is yours, and is emptied on a restart
    wave = math.sin(2 * math.pi * memory["time"])  # one swing a second

    action = [0.0] * ${editor.motor_names.length}
    action[0] = 0.3 * wave
    return action
`;
}

export const FIRST_SENSOR = `# A sensor measures something about the world around the machine.
# NAMES says what each number means. read() gives them for every robot at once.
#
# In world you'll find: body_position, body_velocity, body_rotation, gravity,
# joint_positions, joint_speeds, feet_down and distances (16 beams all around).

import torch

NAMES = ["closest thing"]


def read(world):
    return world.distances.amin(dim=1, keepdim=True) / 4
`;
