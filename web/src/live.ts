/** The connection to the simulation. Reconnects by itself. */
import { FrameBuffer, parseFrame } from "./frames";
import type { Row } from "./telemetry";

export interface Status {
  state: "starting" | "standing" | "walking" | "moving" | "arrived" | "late" | "fallen" | "stopped" | "lost";
  message: string;
  robot?: string;
  paused: boolean;
  time: number;
  height?: number;
  tilt_degrees?: number;
  feet_down?: boolean[];
  speed?: number;
  brain?: Brain | null;
  asked?: [number, number, number]; // forward m/s, sideways m/s, turning rad/s
  walking_speed?: number;
  turning?: number;
  samples?: Row[]; // every step since the last status
  problem?: string | null;
  weak?: Record<string, number>; // strength of each damaged limb, 0 to 1
  grip?: number;
  load?: number; // extra kilograms
  slope?: number; // degrees, uphill
  target_height?: number;
  flag?: FlagNews | null;
  rival?: Status | null; // the second machine in the Arena
  scene?: number;
}

/** How it is doing with the flag of this world. */
export interface FlagNews {
  distance: number; // metres, in a straight line
  seeks: boolean; // it finds its own way, so nobody steers it
  allowed: number | null; // seconds for one try
  tries: number;
  reached: number;
  last: number | null; // seconds
  best: number | null;
}

export interface Brain {
  id: string;
  label: string;
  learned: boolean;
  steers: boolean;
}

export type Message =
  | { command: "pause" | "resume" | "restart" | "heal" }
  | { steer: [forward: number, sideways: number, turn: number] }
  | { brain: string }
  | { rival: string | null }
  | { shove: [sideways: number, forward: number] }
  | { grip: number }
  | { load: number }
  | { slope: number }
  | { limb: [name: string, strength: number] }
  | { height: number };

export const seconds = () => performance.now() / 1000;

export class Live {
  readonly buffer = new FrameBuffer();
  private socket: WebSocket | null = null;
  private retry = 0;
  private closed = false;

  constructor(private readonly onStatus: (s: Status) => void) {
    this.connect();
  }

  private connect() {
    const socket = new WebSocket(`ws://${location.host}/ws/view`);
    socket.binaryType = "arraybuffer";
    socket.onmessage = ({ data }) => {
      if (typeof data === "string") this.onStatus(JSON.parse(data) as Status);
      else this.buffer.add(parseFrame(data as ArrayBuffer), seconds());
    };
    socket.onclose = () => {
      if (this.closed) return;
      this.onStatus({
        state: "lost",
        message: "Can't reach the simulation",
        paused: true,
        time: 0,
      });
      this.retry = window.setTimeout(() => void this.reconnect(), 1000);
    };
    this.socket = socket;
  }

  private async reconnect() {
    // A restarted app has a new secret cookie. Loading the page address collects it.
    await fetch("/", { cache: "no-store" }).catch(() => undefined);
    if (!this.closed) this.connect();
  }

  send(message: Message) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(message));
  }

  close() {
    this.closed = true;
    clearTimeout(this.retry);
    this.socket?.close();
  }
}
