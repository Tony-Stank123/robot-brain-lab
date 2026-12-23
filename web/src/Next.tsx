/** Where to go after the lessons. Every link and price here was checked in December 2026. */
import { Icon } from "./icons";
import { IconButton, Section } from "./ui";

type Place = [name: string, about: string, url: string];

const PLACES: [title: string, places: Place[]][] = [
  [
    "Maths, in this order",
    [
      ["Linear algebra in pictures", "Short films by 3Blue1Brown about vectors and matrices, which every network is made of.", "https://www.3blue1brown.com/topics/linear-algebra"],
      ["Mathematics for Machine Learning", "A textbook on the algebra, calculus and probability behind learning. Free as a PDF.", "https://mml-book.github.io/"],
    ],
  ],
  [
    "How robots move",
    [
      ["Modern Robotics", "A university textbook on joints, forces and motion, with videos. Free as a PDF.", "https://hades.mech.northwestern.edu/index.php/Modern_Robotics"],
      ["Underactuated Robotics", "MIT's course notes on machines that walk, fly and balance, with code to run.", "https://underactuated.mit.edu/"],
    ],
  ],
  [
    "How robots learn",
    [
      ["Deep RL Course", "By Hugging Face. Short units, and in each one you train something yourself.", "https://huggingface.co/learn/deep-rl-course/unit0/introduction"],
      ["Spinning Up in Deep RL", "By OpenAI. Explains PPO, the method used here, with code short enough to read.", "https://spinningup.openai.com/en/latest/"],
      ["Reinforcement Learning: An Introduction", "The standard textbook, by Sutton and Barto. Free as a PDF.", "http://incompleteideas.net/book/the-book-2nd.html"],
    ],
  ],
  [
    "Tools that professionals use",
    [
      ["MuJoCo", "The physics engine inside this app. Its manual explains every line of a robot file.", "https://mujoco.readthedocs.io/en/stable/overview.html"],
      ["mjlab", "What trains the brains in this app. The train.py you export uses it directly.", "https://github.com/mujocolab/mjlab"],
      ["Isaac Lab", "NVIDIA's tool for the same job. Much of mjlab looks like it on purpose, but it asks for 16 GB of video memory.", "https://isaac-sim.github.io/IsaacLab/main/index.html"],
      ["ROS 2", "Connects the programs on a robot, in research and in industry. Start with Lyrical, which is supported until May 2031.", "https://docs.ros.org/en/lyrical/"],
    ],
  ],
  [
    "Real robots",
    [
      ["SO-101 arm", "An open arm that learns by copying your movements. Parts for a pair cost about 230 dollars, plus 3D printing.", "https://github.com/TheRobotStudio/SO-ARM100"],
      ["Microduck", "A 25 cm walker that you train in simulation, like here. 399 dollars before taxes. New orders ship from April 2027, to some countries.", "https://pollen-robotics.com/microduck/"],
      ["Open Duck Mini", "A 42 cm walker that you print and build yourself. Its makers aim for parts under 400 dollars.", "https://github.com/apirrone/Open_Duck_Mini"],
      ["Crazyflie 2.1 Brushless", "A 32 gram drone made for experiments, for about 480 dollars.", "https://www.bitcraze.io/products/crazyflie-2-1-brushless/"],
    ],
  ],
  [
    "Papers behind this app",
    [
      ["Learning to Walk in Minutes", "Why practising with thousands of copies at once is so quick.", "https://arxiv.org/abs/2109.11978"],
      ["Proximal Policy Optimization", "PPO, the method behind every training run here.", "https://arxiv.org/abs/1707.06347"],
      ["Concrete Problems in AI Safety", "Reward hacking, and four more ways in which learning goes wrong.", "https://arxiv.org/abs/1606.06565"],
      ["Deep Reinforcement Learning that Matters", "Why a single training run proves so little.", "https://arxiv.org/abs/1709.06560"],
    ],
  ],
];

const IDEAS: [title: string, about: string, screen: string][] = [
  ["Does a new sense help?", "Train a robot with and without a radar in a world with walls. Use three seeds for each.", "lab/new"],
  ["What does your reward really teach?", "Pay for walking backwards or for standing tall, and predict the result before you train.", "lab/rewards"],
  ["How good can hand-made rules get?", "Let a brain made of nodes practise, then set it against the trained one in a torture test.", "build"],
];

export function Next() {
  return (
    <div className="panel scrolls">
      <header className="back">
        <IconButton icon="arrow_left" label="All lessons" onClick={() => (location.hash = "learn")} />
        <span className="soft">All lessons</span>
      </header>
      <header>
        <h2>Where to go next</h2>
        <p className="soft">
          The lessons give you the ideas. Working with robots also takes maths, programming and time with real machines. These are good places to
          continue, and everything but the robots is free.
        </p>
      </header>
      <Section title="First, a project of your own">
        <div className="rows">
          {IDEAS.map(([name, about, screen]) => (
            <a key={name} href={`#${screen}`}>
              <span className="main">
                <b>{name}</b>
                <small>{about}</small>
              </span>
              <Icon name="chevron_right" size={16} />
            </a>
          ))}
        </div>
        <p className="soft">Then export it, write down what surprised you, and put it on GitHub.</p>
      </Section>
      {PLACES.map(([title, places]) => (
        <Section key={title} title={title}>
          <div className="rows">
            {places.map(([name, about, url]) => (
              <a key={name} href={url} target="_blank" rel="noreferrer">
                <span className="main">
                  <b>{name}</b>
                  <small>{about}</small>
                </span>
                <Icon name="open" size={16} />
              </a>
            ))}
          </div>
        </Section>
      ))}
      <p className="small soft">Links open in your browser. Prices and dates are from December 2026.</p>
    </div>
  );
}
