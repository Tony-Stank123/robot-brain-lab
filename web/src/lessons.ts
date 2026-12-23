/** The learning path. Every goal is something the app can see for itself, or a question with one right answer. */
import type { Message, Status } from "./live";

interface Base {
  text: string; // the goal, as an order
}
/** Reached when the robot does something for a while. */
interface Seen extends Base {
  how: string;
  go: string; // the screen where it happens
  when: (s: Status) => boolean;
  hold?: number; // simulated seconds
}
/** Reached when you do something. */
interface Done extends Base {
  how: string;
  go: string;
  event: string;
  if?: (detail: unknown) => boolean;
}
export interface Quiz extends Base {
  options: string[];
  right: number;
  why: string;
}
export type Goal = Seen | Done | Quiz;

export interface Lesson {
  id: string;
  title: string;
  idea: string; // what it is about, in two or three sentences
  begin?: Message; // sent when the lesson starts
  goals: Goal[];
  words: [word: string, means: string][]; // what professionals call it
}

const speed = (s: Status) => Math.abs(s.walking_speed ?? 0);
const made = (s: Status) => !!s.brain?.id.startsWith("design:");
const fromRun = (s: Status) => (/^(\d{4}-|example-walk).*\/(\d+)$/.exec(s.brain?.id ?? "") ? Number(s.brain!.id.split("/")[1]) : null);
const whole = (s: Status) => (s.grip ?? 1) >= 0.8 && !s.load && !s.slope && !Object.keys(s.weak ?? {}).length;

export const LESSONS: Lesson[] = [
  {
    id: "drive",
    title: "Take the controls",
    idea:
      "A robot runs in a loop: it feels, it decides, it moves. This one does that 50 times a second. " +
      "You only say where to go, and its brain works out what every motor must do.",
    begin: { steer: [0, 0, 0] }, // it walks when the app opens, and moving it is your first goal
    goals: [
      {
        text: "Make it move ahead",
        how: "Drag the round pad under the view upwards, or hold the up arrow key.",
        go: "watch",
        when: (s) => (s.asked?.[0] ?? 0) > 0.15 && (s.walking_speed ?? 0) > 0.2,
        hold: 1.5,
      },
      {
        text: "Turn while it moves",
        how: "Drag the pad towards a corner. The dashed line on the floor is what you ask, the solid one what it does.",
        go: "watch",
        when: (s) => Math.abs(s.asked?.[2] ?? 0) > 0.1 && Math.abs(s.turning ?? 0) > 0.12 && speed(s) > 0.12,
        hold: 1,
      },
      {
        text: "Bring it to a stop",
        how: "Press Stop under the pad, and watch the speed chart fall to zero.",
        go: "watch",
        when: (s) => !s.asked?.some(Boolean) && speed(s) < 0.08 && s.state !== "fallen",
        hold: 1,
      },
      {
        text: "What did you control just now?",
        options: ["The angle of every joint", "Only where it should go", "The strength of each motor"],
        right: 1,
        why: "You gave a speed and a direction. The brain turned that into orders for every motor, 50 times a second.",
      },
    ],
    words: [
      ["Policy", "The brain: a rule that turns what the robot feels into what it does."],
      ["Command", "What you ask for, such as 0.5 metres a second ahead."],
      ["Control loop", "Feel, decide, move, and start again."],
    ],
  },
  {
    id: "push",
    title: "Push it over",
    idea:
      "Walking on a clean floor proves little. Engineers judge a robot by what it survives: shoves, slippery floors, broken parts. " +
      "Finding out how it fails is part of the job.",
    goals: [
      {
        text: "Shove it",
        how: "Choose a strength, then press one of the four arrows around the robot.",
        go: "test",
        event: "shove",
      },
      {
        text: "Find something that makes it fall",
        how: "Get it walking with the pad, then click a leg to make it limp. Or try Brutal shoves on an oily floor.",
        go: "test",
        when: (s) => s.state === "fallen",
      },
      {
        text: "Repair it and get it back up",
        how: "Press Repair everything. A robot that has fallen starts again by itself.",
        go: "test",
        when: (s) => whole(s) && s.state !== "fallen" && s.state !== "starting",
        hold: 2,
      },
    ],
    words: [
      ["Disturbance", "Anything that pushes the robot off its plan."],
      ["Robustness", "How much of that it can take and still do its job."],
    ],
  },
  {
    id: "build",
    title: "Build a brain by hand",
    idea:
      "Before learning was cheap, engineers wrote movement by hand, and many still do. A simple walk is a steady beat: " +
      "each leg swings to it, and the diagonal legs swing together.",
    goals: [
      {
        text: "Run a brain made of nodes",
        how: "The starting drawing already works. Press Run.",
        go: "build",
        when: made,
      },
      {
        text: "Change a number while it runs",
        how: "Change a number on any node. The robot follows a moment later, without restarting by hand.",
        go: "build",
        event: "design changed",
      },
      {
        text: "Get your own brain moving",
        how: "Ask it to go ahead with the pad. If it falls, try smaller numbers.",
        go: "build",
        when: (s) => made(s) && speed(s) > 0.1 && s.state !== "fallen",
        hold: 2,
      },
    ],
    words: [
      ["Gait", "The pattern in which legs take turns, such as a trot."],
      ["Open loop", "A brain that moves to a plan without checking the result. Closed loop means it corrects itself."],
    ],
  },
  {
    id: "practise",
    title: "Let it practise",
    idea:
      "Choosing numbers by hand is slow, so let the computer do it. It changes the numbers a little, tests the result, " +
      "and keeps whatever scores better. That is the simplest kind of machine learning.",
    goals: [
      {
        text: "Let your brain practise",
        how: "Press Practise. It works on any computer, and you can keep using the app.",
        go: "build",
        event: "practice started",
      },
      {
        text: "Wait for a better score",
        how: "Every dot is one try. Filled dots beat all tries before them.",
        go: "build",
        event: "practice better",
      },
      {
        text: "Take over the best numbers",
        how: "Press Use the best one, then compare how it moves.",
        go: "build",
        event: "practice used",
      },
      {
        text: "Every try starts the same way and gets the same orders. Why?",
        options: ["It is faster that way", "So that luck doesn't decide which one looks better", "The robot remembers its last try"],
        right: 1,
        why: "If one try got an easier start, its better score would say nothing about its numbers. A fair test changes one thing only.",
      },
    ],
    words: [
      ["Objective", "The score that says what is better."],
      ["Hill climbing", "Keep a change if it helps, drop it if it doesn't."],
      ["Local optimum", "A solution that small changes can't improve, although a better one exists elsewhere."],
    ],
  },
  {
    id: "code",
    title: "Read the code",
    idea:
      "Under every drawing and every network there is code. Reading it takes away the magic: a brain is a function that gets " +
      "numbers from the sensors and returns one number for each motor.",
    goals: [
      {
        text: "Open the code of a brain",
        how: "Press Code at the top of the window.",
        go: "watch",
        event: "code",
      },
      {
        text: "Run a brain written in Python",
        how: "On Build, choose New, from code. Or turn your nodes into code with the button above them. Then press Run.",
        go: "build",
        event: "design ran",
        if: (d) => (d as { kind: string }).kind === "code",
      },
      {
        text: "Change one line and run it again",
        how: "Change a number, such as how far a leg swings, and press Run again.",
        go: "build",
        event: "code changed",
      },
    ],
    words: [
      ["Observation", "The list of numbers that goes in."],
      ["Action", "The list of numbers that comes out, one for each motor."],
    ],
  },
  {
    id: "sense",
    title: "Give it a new sense",
    idea:
      "A brain can only react to what it feels. New senses are often worth more than a cleverer brain. " +
      "You write a sensor once, and it works for one robot here and for thousands at a time in training.",
    goals: [
      {
        text: "Save a sensor",
        how: "Open Sensors on the Build screen. The example measures how far away the closest thing is. Press Check and save.",
        go: "build",
        event: "sensor saved",
      },
      {
        text: "Run a brain that uses it",
        how: "Add a Sense node and choose your sensor in it, or tick the sensor in a brain made of code. Then press Run.",
        go: "build",
        event: "design ran",
        if: (d) => (d as { sensors: number }).sensors > 0,
      },
    ],
    words: [
      ["Observation space", "Everything the brain can feel."],
      ["Tensor", "A table of numbers. One row for each robot lets a graphics card work on all of them at once."],
    ],
  },
  {
    id: "reward",
    title: "Write a reward that can't be cheated",
    idea:
      "A learning robot does what earns points, not what you meant. Give points for staying upright, and it learns to stand still. " +
      "People who train robots spend much of their time closing such loopholes.",
    goals: [
      {
        text: "Judge a reward",
        how: "Press What would this teach? The app lets a few behaviours earn points and shows who wins.",
        go: "lab/rewards",
        event: "judged",
      },
      {
        text: "Write one where doing the job wins",
        how: "`world.command[:, 0]` is the speed you ask, and `world.body_velocity[:, 0]` is the speed it has. Give more points the closer they are, and judge it again.",
        go: "lab/rewards",
        event: "judged",
        if: (d) => d === true,
      },
      {
        text: "A reward pays for a high step count. What could go wrong?",
        options: ["It walks too slowly", "It taps its feet on the spot", "Nothing, more steps means more walking"],
        right: 1,
        why: "Steps on the spot are the cheapest way to earn those points. Pay for what you want, not for a sign of it.",
      },
    ],
    words: [
      ["Reward", "The points for one moment. Training maximises their sum."],
      ["Reward hacking", "Scoring well without doing what was intended."],
    ],
  },
  {
    id: "learn",
    title: "See learning happen",
    idea:
      "In training, thousands of copies try things at random, and a network slowly shifts towards whatever earned more. " +
      "The app saves the brain along the way, so you can watch what it knew at each point.",
    goals: [
      {
        text: "Open a training run",
        how: "Choose the example, which was trained on our computer, or one of your own.",
        go: "train/runs",
        event: "run opened",
      },
      {
        text: "Watch a brain that can't do it yet",
        how: "Click a large empty dot in the chart. That brain appears in the view.",
        go: "train/example-walk",
        when: (s) => (fromRun(s) ?? Infinity) < 1.1e7,
        hold: 2,
      },
      {
        text: "Watch one that passed",
        how: "Click a large filled dot, and give it an order with the pad.",
        go: "train/example-walk",
        when: (s) => (fromRun(s) ?? 0) > 1.1e7,
        hold: 2,
      },
      {
        text: "The practice score rises long before it can walk. Why?",
        options: [
          "The score is wrong",
          "Staying up also earns points, and that comes first",
          "The first brains walk, only not in the picture",
        ],
        right: 1,
        why: "A rising score only says that it earns more points. That is why each saved brain also takes a separate test.",
      },
    ],
    words: [
      ["Reinforcement learning", "Learning from points instead of from examples."],
      ["PPO", "The method used here: change the network in small, safe steps."],
      ["Checkpoint", "A brain saved during training."],
    ],
  },
  {
    id: "fair",
    title: "Make a fair comparison",
    idea:
      "Is this brain better, or was it lucky? Give both the same tests, and train each method several times. " +
      "This is where a demo turns into engineering.",
    goals: [
      {
        text: "Put a second brain beside the first",
        how: "Choose a brain for B. Both get the same orders and the same shoves.",
        go: "test",
        when: (s) => !!s.rival,
      },
      {
        text: "Run the torture test on both",
        how: "Press Test both brains. It can take a few minutes, and you can do other things meanwhile.",
        go: "test/torture",
        event: "tortured",
        if: (d) => (d as number) > 1,
      },
      {
        text: "Method A was trained once and scores 71. Method B, also once, scores 68. Is A better?",
        options: ["Yes, 71 is more than 68", "You can't tell yet", "No, they are equal"],
        right: 1,
        why:
          "The same method gives different brains when it starts from other random numbers. Train each a few times, then compare. " +
          "Lab, Studies shows such a comparison with its uncertainty.",
      },
    ],
    words: [
      ["Seed", "The number that decides all random choices of one training run."],
      ["Baseline", "The simple method a new one has to beat."],
      ["Confidence interval", "The range in which the true value probably lies."],
    ],
  },
  {
    id: "export",
    title: "Take it out of the app",
    idea:
      "What you can show counts. An export is a folder with readable code, your results and a README, and it runs without this app. " +
      "Put it on GitHub, and others can try it.",
    goals: [
      {
        text: "Export a project",
        how: "Press Export at the top, choose a title, and save it.",
        go: "watch",
        event: "project",
      },
      {
        text: "Your brain works in the simulator. Will it work on a real robot?",
        options: ["Yes, physics is physics", "Perhaps, but the simulator leaves things out", "No, simulators are games"],
        right: 1,
        why:
          "Real motors lag, sensors are noisy, and floors give way. Engineers vary those things in training, " +
          "and then test with the robot hanging from a strap.",
      },
    ],
    words: [
      ["Deployment", "Running a trained brain on the real machine."],
      ["Sim-to-real gap", "Everything the simulator gets wrong."],
      ["Domain randomisation", "Training with many slightly wrong simulators, so that the real one is just another."],
    ],
  },
];

export const isQuiz = (g: Goal): g is Quiz => "options" in g;

/** Watches for one goal. */
export class Watcher {
  private from: number | null = null;

  constructor(readonly goal: Goal) {}

  /** True once the robot has done it for long enough. */
  sees(s: Status): boolean {
    if (!("when" in this.goal)) return false;
    if (s.paused || !this.goal.when(s)) {
      this.from = null;
      return false;
    }
    if (this.from === null || s.time < this.from) this.from = s.time;
    return s.time - this.from >= (this.goal.hold ?? 0);
  }

  hears(what: string, detail?: unknown): boolean {
    return "event" in this.goal && this.goal.event === what && (!this.goal.if || this.goal.if(detail));
  }
}
