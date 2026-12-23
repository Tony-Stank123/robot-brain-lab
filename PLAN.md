# Robot Brain Lab: plan

Phase 0, written 2026-12-22. Section 12 records the scope you added on 2026-12-23.
The project format, Python API and plugin designs are in [docs/DESIGN.md](docs/DESIGN.md).

## 1. The short version

- **Your laptop can do this.** Real training ran on it at about 40,000 robot-steps per
  second with 4,096 simulated dogs, using 2.1 of your 6 GB of video memory.
- **You don't need WSL2.** The GPU tools ran directly on Windows.
- **I recommend changing the suggested stack**: use *mjlab* (MuJoCo Warp + PyTorch)
  instead of MuJoCo Playground/MJX. Section 4 explains why.
- **A dog learned to walk in a trial run**, after about 6 minutes of training. That's a good sign, but
  it was one seed with mjlab's stock settings, so it does not count as passing Phase 2.
- **The biggest risks** are mjlab's "preliminary" Windows support and making the
  final experiment fair. Section 8 covers both.

## 2. Key ideas

**Simulation.** MuJoCo is a physics engine: it calculates how a robot moves, bumps and
falls. We advance it in tiny steps of 5 thousandths of a second. The brain makes a
new decision every 4 steps, so 50 times per simulated second.

**Reinforcement learning (RL).** The robot tries things and gets points for good results,
such as moving at the requested speed. Over millions of tries, it shifts towards actions
that score well. Nobody tells it how to move its legs.

**Policy.** This is the technical word for the brain: it takes in senses and gives out
actions. For a Learning brain, the policy is a small neural network.

**Reward and reward hacking.** The reward is the scoring rule. Robots exploit sloppy rules,
for example by shuffling on their knees because it scores well. That's why we watch
replays as well as the score.

**PPO.** This is the learning method we'll use. It improves the brain in small, limited
steps, so one bad batch of experience is less likely to wreck it.

**Parallel robots.** The GPU simulates thousands of dogs at once and they all teach one
brain. That turns days of experience into minutes.

**Instinct + correction (residual learning).** You write a rough rule, and the network
only learns what to add to it. It starts from "nearly walking" instead of
"random twitching". If the rule is bad, though, it can hold the network back.

**Seed.** Training involves randomness, and the seed picks which randomness. One run
might just be lucky, so we repeat with several seeds and report the spread.

## 3. Your machine (checked 2026-12-22)

| Item | Found | What it means |
|---|---|---|
| Laptop | HP Victus 15-fa1xxx, i5-13420H, 8 cores / 12 threads | Good |
| OS | Windows 11 Home, build 28000 | Good |
| GPU | RTX 4050 Laptop, 6 GB, driver 621.40 | New enough: Warp needs R580 or later |
| RAM | 15.6 GB, 8.1 GB free before training and 4.6 GB during | **Tightest limit.** Close heavy apps while training |
| Disk | 73 GB free on C: | Enough. The test environment took 4 GB |
| WSL2 | Installed, but with no Linux inside | Not needed |
| Tools | Python 3.12, uv, Node 24, Git, ffmpeg | All ready |

### Measurements

Task: the Unitree Go1 walking on flat ground, stock mjlab 1.6.2, native Windows. These are
full PPO iterations (physics, rewards and learning), not physics alone.

| Robots at once | Robot-steps per second | Video memory used |
|---|---|---|
| 1,024 | 16,300 | 1.4 GB |
| 2,048 | 28,200 | 1.6 GB |
| **4,096** | **39,700** | **2.1 GB** |

- First ever start took 142 s while GPU code compiled. Later starts took about 25 s.
  The app must show this as "warming up", not look frozen.
- Each figure is one short run (8 to 10 iterations), so expect some variation. A hot
  laptop may slow down in long runs.

**CPU fallback.** Ordinary MuJoCo on 12 threads managed 18,400 robot-steps per second for
*physics only* (3,800 on one thread). Rewards and learning would lower that. So the CPU is
**at least 2 times slower** than the GPU's full training, and probably more. I have
not measured full CPU training. It's usable for playing, testing and small runs, but not
comfortable for the 5-seed experiment.

### Did a dog learn anything?

Yes. I ran one trial training session: stock mjlab settings, 4,096 robots, one seed. After every
50 rounds, all 4,096 dogs were asked to walk forward at 0.5 m/s for 10 s, without shoves.

| Training time | Robot-steps | Average speed | Fell | Within 0.15 m/s of 0.5 |
|---|---|---|---|---|
| 2.1 min | 5.0 million | 0.00 m/s | 0% | 0% |
| 4.2 min | 9.9 million | 0.38 m/s | 0% | 91% |
| 6.1 min | 14.8 million | 0.50 m/s | 0% | 100% |
| 8.1 min | 19.8 million | 0.49 m/s | 0% | 100% |

Times exclude start-up and testing. **Look at the first row:** the dog never fell because it had
learned to stand still. "Never falls" sounds great and means nothing by itself, which is why the
test also checks speed.

I also replayed the final brain on 10 dogs. None fell, and the footsteps show a proper trot, with
diagonal legs moving together about 2.9 times a second. Frames are in
[feasibility/probe_replay.png](feasibility/probe_replay.png).

This isn't a Phase 2 pass. It used mjlab's code rather than ours, one seed and no saved, versioned
test. The brain also sees its exact body speed (with noise added), which a real robot would have to
estimate.

## 4. Stack: what I'd change

| Part | Suggested | Recommended | Why |
|---|---|---|---|
| Training | Playground / MJX (JAX) | **mjlab 1.6.2** (MuJoCo Warp + PyTorch) | See below |
| Learning code | PPO | **RSL-RL 5.4.2** (PPO) | Comes with mjlab |
| Physics (play) | MuJoCo | MuJoCo 3.11.0 | Same version mjlab uses |
| Backend | FastAPI + WebSockets | Same | Good fit |
| Frontend | React, TypeScript, Three.js, React Flow | Same, plus Vite and Monaco (code editor) | Good fit, all MIT |
| Robot | Menagerie | **Unitree Go1**, BSD-3 licence | mjlab ships a tuned Go1 walking task |

Why not Playground/MJX:

1. [JAX's support table](https://docs.jax.dev/en/latest/installation.html) says "no" for
   NVIDIA GPUs on Windows and "experimental" for WSL2.
2. [Playground](https://github.com/google-deepmind/mujoco_playground) has itself moved to
   MuJoCo Warp and PyTorch. Its original JAX tasks, including the Go1 walker, are
   now in an older `rss2025` folder and no longer published to PyPI.
3. [Warp](https://github.com/NVIDIA/warp) publishes Windows packages with CUDA support, and
   I confirmed it works here.
4. Blocks and vectorised code brains are easier to write and debug in PyTorch than in JAX.

The catch: [mjlab's FAQ](https://github.com/mujocolab/mjlab/blob/v1.6.2/docs/source/faq.rst)
calls its Windows testing "preliminary" and says Windows may lag behind Linux. If it breaks,
we move the training process to WSL2. Only that process would move.

Two traps found:

- mjlab **uploads logs to a cloud service (Weights & Biases) by default**. We'll force local
  logging and test that it stays off.
- mjlab 1.6.2 pins MuJoCo 3.11, although 4.2 exists. We'll pin exact versions and not chase
  the newest.

## 5. What already exists

| Project | What it does | How ours differs |
|---|---|---|
| [mjlab](https://github.com/mujocolab/mjlab) ([paper](https://arxiv.org/abs/2601.22074)) | GPU robot training for researchers | We build on it. It has no beginner app or block brains |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) ([paper](https://arxiv.org/abs/2502.08844)) | Robot tasks and training recipes | Code-first, not an app for beginners |
| [Web-Gewu](https://arxiv.org/abs/2604.17050) | Browser robot-RL teaching platform with live reward curves | **The closest match.** Its abstract doesn't mention programmable or hybrid brains, or controlled experiments |
| [mjswan](https://pypi.org/project/mjswan/) | Shares trained robots as web pages | Plays brains; useful idea for later |

I read Web-Gewu's abstract, not its code. So please don't claim ours is "the first" of anything.

### Papers behind the experiment

I checked each title and author on arXiv. I read abstracts, not full papers.

- **PPO**: Schulman et al., 2017, [1707.06347](https://arxiv.org/abs/1707.06347)
- **Thousands of robots at once**: Rudin et al., 2021, [2109.11978](https://arxiv.org/abs/2109.11978).
  Reports flat-ground walking in under four minutes on one workstation GPU.
- **Instinct + correction**: Johannink et al., 2018, [1812.03201](https://arxiv.org/abs/1812.03201),
  and Silver et al., 2018, [1812.06298](https://arxiv.org/abs/1812.06298)
- **Rhythm + learning for four legs**: Iscen et al., [1910.02812](https://arxiv.org/abs/1910.02812);
  SYNLOCO, Zhang et al., 2023, [2310.06606](https://arxiv.org/abs/2310.06606)
- **Residual learning on legged robots**: Carroll et al., 2023, [2302.07343](https://arxiv.org/abs/2302.07343);
  Jeon et al., 2025, [2510.12717](https://arxiv.org/abs/2510.12717), which reports better sample
  efficiency than learning from scratch, using a much more advanced instinct than ours
- **Walking with damaged legs**: Liu et al., 2022, [2210.00474](https://arxiv.org/abs/2210.00474);
  Kim et al., 2024, [2403.00398](https://arxiv.org/abs/2403.00398), using the Go1;
  Okamoto et al., 2021, [2111.10005](https://arxiv.org/abs/2111.10005)
- **Honest RL statistics**: Henderson et al., 2017, [1709.06560](https://arxiv.org/abs/1709.06560);
  Agarwal et al., 2021, [2108.13264](https://arxiv.org/abs/2108.13264)

So "hybrid learns faster" is already plausible. Our narrower question is whether a
*simple, beginner-written* instinct helps, and whether it helps after an *injury*.

## 6. Architecture

```text
 Browser: React + Three.js  (Explore and Lab are two views of one project)
        |  REST + WebSocket, 127.0.0.1 only, token + origin check
 App server: FastAPI  ---- calls only the public Python API
        |
        +-- Play process      MuJoCo on CPU, 1-2 dogs, 50 decisions/s
        +-- Training process  mjlab + PPO on GPU, one at a time, from a saved queue
        +-- User-code process runs Code brains, with time and memory limits
        |
 Project folder: project.yaml, brains, runs, checkpoints
```

- **Engine first.** Everything works from Python and the command line. The app is a client.
- **Live training view.** The play process runs the newest saved brain while training goes on.
  Phase 2 showed that both physics engines give the same walk, so this replaced streaming from
  the trainer. It also lets you go back to any earlier brain.
- **Same physics everywhere.** Both processes load one compiled robot file with the same
  settings, and refuse to run if its hash differs. The CPU and GPU engines still round
  numbers differently, so we'll also test that a brain scores similarly in both.
- **Pause and crash recovery.** Checkpoints hold the network, optimiser and counters. A crashed
  job resumes from its last checkpoint, with fresh random numbers, so it isn't identical to an
  uninterrupted run.
- **User code is not sandboxed.** A separate process with a timeout stops accidents such as
  infinite loops. It doesn't stop malicious code, and the app will say so.

## 7. The experiment, planned before we see results

**Question:** does a human-written instinct help a robot learn faster and recover better from
injury than learning from scratch?

| Method | Network? | Instinct? |
|---|---|---|
| Instinct only | No | Yes |
| Learning only | Yes | No |
| Hybrid | Yes | Yes |

**Keeping it fair**

- Learning only and Hybrid get the same steps, rewards, network size, settings and seeds.
- **Both get the same rhythm clock as a sense.** Otherwise a hybrid win might only show that
  a clock is useful.
- We tune settings on Learning only, then freeze them. Any tuning of the instinct is logged,
  because human effort is a hidden cost.
- The instinct, tests and settings are committed before the final runs start.

**Measures**

| Measure | Definition |
|---|---|
| Steps to walk | First checkpoint that passes the walking test below. "Never" is reported as never |
| Speed error | Average gap between requested and actual speed |
| Fall rate | Share of trials with a fall |
| Energy use | Motor work per metre travelled |
| Recovery | Time to get back to the requested speed after a shove |
| After injury | All of the above with one leg limp |

**Walking test (`walk-flat@1`, also the Phase 2 gate):** asked to walk forward at 0.5 m/s for
10 s, the dog must not fall and must average within 0.15 m/s of that speed. It must pass at least
9 of 10 trials with different fixed starts. I'm proposing the 0.5 and 0.15 figures;
you only specified "follows a forward command". A replay review must also show real steps, not
dragging or hopping.

**Injury:** one leg's three motors go limp. Each leg is tested in turn. We report two separate
results: *no retraining*, and *small, equal retraining budget*. Instinct only can't retrain, so
that cell is "not applicable".

**Statistics:** at least 5 seeds, with means and 95% confidence intervals. Hybrid and Learning are
compared seed by seed. Trials within one seed are averaged first, as they aren't independent.
Five seeds give wide intervals, so "we can't tell" is a possible, honest answer. If hybrid loses,
the report will say so.

**Compute:** at the measured speed, 50 million steps takes about 21 minutes. Two learned methods with
5 seeds is 10 runs, or about 3.5 hours. Retraining all 10 brains for 5 million steps on each of 4 injured legs
adds about 1.5 hours. With start-up and testing, expect **roughly 6 to 8 hours**, so an overnight
job. That's an estimate, to be updated after Phase 2. It leaves room for 10 seeds over two nights,
which I'd recommend.

**Updated after Phase 2:** a 30-million-step run took 8.5 to 11.1 minutes, so 50 million steps should take about 14 to
19 minutes, a little faster than estimated. The dog already passed the walking test at 12.4 million steps, so the
curves should be compared early in training as well as at the end.

## 8. Risks

| Risk | Chance | Plan |
|---|---|---|
| mjlab breaks on Windows | Medium | Pin versions. Fall back to WSL2 for training only |
| Dog "walks" by cheating | High | Replay checks, foot-slip and body-height measures, fixed test |
| RAM runs out (15.6 GB) | Medium | One training job at a time. `robotlab doctor` warns first |
| CPU and GPU physics disagree | Medium | Same file and hash, plus a comparison test |
| Hybrid doesn't help, or a bad instinct hurts | Medium | That's a valid result. Report it |
| Same seed gives slightly different runs | High | Measure and document it. Never promise identical results |
| Laptop heat or sleep ruins long runs | Medium | Resume from checkpoints, log speed, stay plugged in |
| A website reaches the local server | Low | Localhost only, origin check, token |
| Scope: two audiences is a lot of app | **High** | Keep the phase gates. Lab features wait for Phase 6 |

## 9. Phases

All seven phases were built by 2026-12-23. Still open: the beginner test with three friends ([script](docs/FRIEND_TEST.md)).

Each phase ends with something you can try, then waits for your OK.

| Phase | You'll be able to | Done when |
|---|---|---|
| 1 | See a dog standing in your browser | `robotlab serve` streams live MuJoCo; brain interface tested |
| 2 | Run one command and get a walking dog | At least 9 of 10 trials pass, and the replay looks like walking |
| 3 | Train from the app in Explore Mode | Sliders, live graph, checkpoints, automatic run logs |
| 4 | Shove it, ice the floor, break a leg | Torture test and Arena, with injury tests |
| 5 | Build block and hybrid brains | Compiler tests, "Show me the code", "Open in Lab" |
| 6 | Write code brains and use Lab Mode | Experiment manager, exports, one example of each plugin |
| 7 | Read the answer | Experiment, REPORT.md, README, demo script, both acceptance tests |

"Watch a robot walk within 1 minute" will count from opening the app, with a clearly labelled
**pre-trained** brain. It can't include the first install, which downloads several GB.

## 10. Limits and licences

- Results come from **simulation only and may not transfer to a real robot.**
- Single-seed results are labelled "exploratory".
- Go1 model: BSD-3-Clause, Unitree Robotics, via
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go1).
  We'll keep its licence file and citation.
- MuJoCo, MuJoCo Warp, Warp and mjlab: Apache-2.0. RSL-RL: BSD-3-Clause. FastAPI, React, Three.js,
  React Flow, Vite and the Monaco wrapper: MIT. NVIDIA's bundled CUDA parts are free to use but not open source.

## 11. Decisions for you

Saying "OK" accepts all three:

1. Use **mjlab on native Windows** instead of Playground/MJX.
2. Use the **Unitree Go1** as the version 1 dog.
3. Use the **walking test** above: 0.5 m/s, within 0.15 m/s, for 10 s, passing at least 9 of 10.

## 12. Scope added on 2026-12-23

You asked for the remaining phases to be built without stopping for an OK after each, plus four additions. They replace
the "one dog on flat ground" and "simulation only" limits. Commits stay local and nothing is pushed.

| Addition | How it will work | Done when |
|---|---|---|
| **Obstacles and objects** | A *world* is a small settings file: boxes, ramps, steps, balls, walls, ice patches, each fixed or pushable. The same file is used for playing and training | Objects can be added in the app, and a robot bumps into them |
| **Your own sensors** | A Python file with `read(world)`, vectorised, returning a few numbers per robot. The same code runs in play and in training | A brain trains with a sensor it couldn't have had before |
| **All kinds of machines** | A *machine* is a folder: a MuJoCo model plus `machine.toml` (motors, resting pose, what each motor does, what counts as failing). Training is one general task: follow a movement command, at the right height, the right way up | A dog, a drone and a wheeled rover, all trained here, and a folder of your own works |
| **Real robots** | A *deploy pack*: the network as ONNX, every number needed to use it (joint order, gains, scaling, rate), a controller script with safety stops, and the training data | The exported network gives the same actions as ours, and the controller script can drive our simulated robot through its hardware interface |

Decisions behind these:

- **"All kinds of machines" means anything with motors that MuJoCo can simulate as rigid parts.** That covers legs, wheels,
  arms and rotors. It doesn't cover aerodynamics beyond simple thrust, water, soft bodies or cloth.
- **Real robots can't sense their own exact speed.** Our first brains use it. So the app gets a "senses a real robot has"
  setting that leaves it out, and the deploy pack refuses to call a brain ready for hardware without it.
- **I have no robot to test on.** The pack is tested against the simulator only, and says so. First tests belong on a stand,
  with an emergency stop in hand.
- **Your code runs in the play or training process**, never in the app itself. A watchdog restarts the play process if your
  code hangs. This is protection from accidents, not a secure sandbox.
