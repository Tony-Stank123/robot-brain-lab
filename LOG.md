# Log

## 2026-12-22: Phase 0

**Checked.** Windows 11 Home, i5-13420H, RTX 4050 Laptop 6 GB, 15.6 GB RAM, 73 GB free disk.
WSL2 is installed but has no Linux distribution.

**Found.** MuJoCo Playground has moved from JAX/MJX to MuJoCo Warp and PyTorch. Its Go1 walking
task now lives in the older `rss2025` folder. JAX doesn't support NVIDIA GPUs on native
Windows. Warp does.

**Measured.** Installed mjlab 1.6.2 with CUDA PyTorch in a throwaway environment and ran real PPO
training on native Windows: 16,300 / 28,200 / 39,700 robot-steps per second with
1,024 / 2,048 / 4,096 robots. The highest video memory use was 2.1 GB. CPU physics alone reached
18,400 per second on 12 threads. The scripts and exact package list are in `feasibility/`.

**Trap.** mjlab logs to Weights & Biases, a cloud service, by default. It was disabled for every
run here and must stay disabled in the app.

**Trial training run** (one seed, stock mjlab settings, 8.1 minutes, 19.8 million steps). At 2 minutes the
dog stood still. By 6 minutes it averaged 0.50 m/s when asked for 0.5, with no falls across 4,096
robots. A 10-robot replay showed a trot. This is evidence of feasibility, not a Phase 2 pass.

**Proposed.** mjlab instead of Playground/MJX, Unitree Go1, and a precise walking test. Waiting for
approval.

**Not done.** No app code. Full CPU training speed, WSL2 speed and same-seed repeatability have
not been measured.

## 2026-12-22: Phase 1

**Built.** The brain interface, the Go1 robot, a CPU simulation, a separate real-time play process, a local
server and the 3D page. `start.cmd` runs it all. Work is on the branch `phase-1-standing-dog`.

**Problems found and fixed**

- *Path too long.* PyTorch can't load from this very long project folder. The Python environment now lives in
  `%USERPROFILE%\.robotlab\venv`, and the built web page is committed so the app doesn't need Node.
- *The dog slowly sank.* Holding fixed joint targets isn't enough, because the motors act like soft springs: it
  tilted 9.5 degrees after a minute. The standing brain now senses the sag and corrects it. A first version
  swayed by 7 cm, so the correction was slowed from 0.05 to 0.02 per decision.
- *Clipping would have changed the physics.* An early version limited targets to the joint range. Training doesn't,
  so that was removed.
- *A third of the frames were lost.* Short sleeps are rounded up on Windows, giving 32 updates per second instead
  of 50. The server now sends each frame as it arrives: 50.2 per second, none skipped in a 4-second check.

**Same physics.** A test compares about 60 physics settings with the model mjlab trains on, and finds no differences.
It covers settings only. CPU and GPU engines may still round differently; that is a Phase 2 test.

**Changed from the design.** Status messages share the `/ws/view` connection for now. `/ws/metrics` arrives with
training. The security token is a cookie set by our own page, so there is nothing to copy.

**Measured.** The app uses about 1.3 GB of RAM just after starting, mostly PyTorch loaded in two processes, and
under 5% of one CPU core. That RAM counts against training, so it's worth reducing in Phase 3 if memory gets tight.

**Tests.** 49 Python and 6 web tests pass. Breaking the origin and cookie checks on purpose makes their tests fail.

## 2026-12-23: Phase 2, a dog that walks

**Built.** `robotlab train` (settings file in, run folder out), a brain file format that can't contain code, the
fixed test `walk-flat@1`, `robotlab eval` with an optional video, and `tools/compare_physics.py`. The training task
(senses, rewards, pushes, random floor grip) is mjlab's Go1 flat-ground task, unchanged. The learning method is
RSL-RL's PPO.

**Result: passed.** Three training runs, 30 million steps each, 10 trials each on the CPU physics you watch:

| Run | Seed | Passed | Speed (0.50 asked) | Foot slip | Training time |
|---|---|---|---|---|---|
| 002301 | 0 | 10 of 10 | 0.450 m/s | 0.041 m/s | 8.5 min |
| 003408 | 0 again | 10 of 10 | 0.456 m/s | 0.042 m/s | 9.0 min |
| 004345 | 1 | 10 of 10 | 0.482 m/s | 0.045 m/s | 11.1 min |

No falls, and nothing but feet touched the ground. The replays show a trot: diagonal pairs of legs, 2.6 to 2.9 steps
a second per foot. All three brains walk a little slower than asked. That is within the 0.15 m/s limit.

**When it learned (first run).** Up to 7.5 million steps (2.2 minutes) it only stood still, never falling and never
walking. At 12.4 million steps (3.6 minutes) it first passed 10 of 10, and so did every later checkpoint. Speed
drifted between 0.45 and 0.56 m/s from one checkpoint to the next.

**Same seed, not the same brain.** The two seed-0 runs already differ in round 1, and ended with scores of 75.5 and
77.6. Seed 1 got 79.2. So seeds make runs similar, not identical, as expected on a graphics card.

**CPU and GPU physics agree.** From the same 10 starts, joint angles differed by less than a millionth of a radian on
average for all 10 seconds. This was on flat ground with normal grip only. Ice and broken legs need their own check
in Phase 4.

**Problems found and fixed**

- *A false alarm in the comparison.* The first version read leftover senses on the GPU, so the dogs didn't start
  alike. The very first senses should match exactly, and that check exposed it.
- *My fall test was wrong twice.* A folded pose turned out to be a deep squat, and the dog recovers from a hard
  sideways spin. The test now throws it into the air while spinning, and it lands on its back or side.

**Not done.** `resume.pt` is saved, but resuming hasn't been built or tested. The brain senses its exact body speed,
which a real robot would have to estimate.

## 2026-12-23: Phase 3, training from the app

**Built.** The app opens on a labelled pre-trained dog you can steer. The Train screen has four sliders, a live score graph and
the walking test of every saved brain, and shows the newest brain moving. Training can be paused and continued, and survives a
crash or closing the app. New commands: `robotlab resume` and `robotlab doctor`.

**Tried for real.** One dog was trained only through the page, paused at 4.9 million steps, continued, then its training program
was killed on purpose at 10.7 million and continued again. It passed 10 of 10 from 12.4 million steps on. The live view kept
50 frames a second during training, with no skipped frames in an 8-second check.

**Problems found and fixed**

- *The score seemed to collapse after a pause.* The first tries after continuing are cut short, so their totals are low. Those
  rounds are now marked and left off the graph.
- *A slider that did nothing.* "Step height" set the target height of the feet. Asking for 14 cm instead of 10 gave 1.7 cm,
  inside the 1.4 to 2.1 cm range of normal dogs. The reward charges for the gap to the target, so moving the target changes nothing.
  It was replaced by "Lift the feet", which sets how much that reward counts.
- *Two sliders that froze the dog.* See below.

**Do the sliders work?** One dog per setting, 15 million steps, seed 0, compared with three normal dogs at the same point. One
dog each is thin evidence, so treat these as signs, not proof.

| Slider | Normal dogs | Turned up | Result |
|---|---|---|---|
| Random shoves 2x | survives 6 to 9 of 24 shoves | 24 of 24 | Works |
| Follow commands 3x | speed error 0.18 to 0.23 m/s | 0.03 m/s | Works |
| Lift the feet 2x | feet rise 1.5 to 2.2 cm | 2.9 cm | Works |
| Lift the feet 3x and 5x | walks | stands still | Freezes |
| Move smoothly 2x and 4x | walks | stands still | Freezes |

A strong penalty from the first second makes standing still the best choice. Anything above 1x is now added gradually between
12 and 20 million steps, after the dog has learned to walk.

## 2026-12-23: Phase 4, torture tests, Arena, worlds and other machines

**Built.** Two new screens. **World** has a map where you add boxes, balls, pillars, walls, ramps, stairs, ice and gates.
**Test** has shoves, slippery floors, limp legs, an Arena for two brains side by side, and the fixed torture test. A drone and a
rover can be picked too. They have no trained brain yet, so the rover stands still and the drone falls.

**What the torture test measures.** Shoves of 1, 1.5 and 2 m/s, floors with grip 0.3, 0.1 and 0.05 plus a shove, each limb
limp, and an obstacle course (gates for a drone). Three tries each. A try counts only if the machine stays up *and* keeps
following orders, so a brain that stands still scores 0.

**Result for the pre-trained dog: 44 of 100.** Shoves 78, slippery floor 100, broken parts 0, obstacles 0. It was only ever
trained on flat ground with all four legs, so the zeros are expected. Three tries is a small number.

**Problems found and fixed**

- *Ice was too easy.* The first version only made the floor slippery, and the dog passed every time. The friction really was
  0.05 and its feet did slip, so the result was true but told us nothing. Each icy try now includes a shove.
- *The second dog in the Arena stood on the camera,* and the drone's camera looked over its head. Both were found by looking.

**Not done.** The comparison of CPU and GPU physics still covers flat ground only.

## 2026-12-23: Phases 5 and 6, partly done

Stopped part-way because a usage limit was reached. This is a work-in-progress commit.

**Works and is tested.** Block brains (compiled to Python, checked against a separate interpreter), code brains, custom sensors,
hybrids, and training for the drone and rover. Tests compare senses, motors and injuries between play and training.
The starter blocks pass 10 of 10 on the rover and drone. The dog's Trot block is a rough shuffle: 0.29 m/s when asked for 0.5,
so it fails the walking test on its own. Four searches for better numbers didn't fix that.

**Drone.** Trained for 20 million steps. It passed 10 of 10 from 7.5 million steps on.

**Strong sliders.** With penalties added gradually, "Move smoothly" 4x and "Lift the feet" 4x both passed 10 of 10
(30 million steps, one dog each). Feet rose 6.3 cm at 4x, against 1.5 cm for the pre-trained dog.

**Not finished.** The Build screen compiles but hasn't been tried in a browser. The Train screen has no controls yet for
hybrids, sensors, worlds or injuries, although the server accepts them, and "Train on top of it" leads nowhere. Not started:
Lab Mode, the real-robot export, the experiment, REPORT.md and the demo script.

## 2026-12-23, morning: the experiment is fixed before it runs

- **Overnight pilots** (one dog each, seed 0, 15 million steps, both with a 3 Hz clock): the hybrid first passed the walking test
  at 2.6 million steps, and learning only at 9.9 million. One seed proves nothing, but it did show me which way the result may go,
  so the real study uses seeds 10 to 14, which nobody has looked at.
- **Rover:** trained for 15 million steps, 10 of 10 from 5.0 million on. The trained drone and rover now ship with the app.
- **Study design** (`configs/instinct-study.toml`, committed before the first run): instinct only, learning only and hybrid,
  5 seeds, 20 million steps, the same clock, rewards and settings, tested about every million steps.
- **Changes from PLAN section 7, made before any result:** 20 million steps instead of 50, because dogs walked by 12 million.
  Retraining is one 5-million-step run per dog in which each copy has a random leg limp, instead of a separate run per leg.
  That is cheaper, and harder, because the brain isn't told which leg is limp. Each leg is still tested in turn.
- **Known weakness:** I tuned the Trot instinct by hand-written search on the same kind of walking the test uses. That effort is a
  cost that learning only doesn't have. The searches are described above.

## 2026-12-23, morning: Phases 5 and 6 finished

**Built.** The Build screen for blocks, code and sensors, with undo. Hybrids, memory, sensors, injuries and obstacles in the Train
screen. Lab, which compares runs, opens every setting, and holds rewards and studies. Missions for newcomers, and plain advice when
a run isn't going well. Hills, extra weight and weak motors in Test. A pack for real robots. A Python API and [docs/LAB.md](docs/LAB.md),
whose examples are checked by tests.

**Real robots.** Before you get a pack, its controller drives the simulated machine through the same interface you'd fill in for a
real one. For the dog's start-up it had to be held up, because it tips over while limp. Nothing was tried on hardware.

**The pre-trained dog on hills and with weight** (one run of 5 seconds each, asked for 0.5 m/s):

| | Speed (m/s) |
|---|---|
| Flat, no load | 0.49 |
| 3, 6 and 10 kg on its back | 0.41, 0.28, 0.14 |
| 5, 10 and 18 degrees uphill | 0.34, 0.12, -0.04 |
| 10 degrees downhill | 0.76 |

It only ever practised on flat ground without a load, and it doesn't fall. It just can't push hard enough.

**Problems found by trying it, and fixed**

- Repairing the machine after a hill left gravity at -0.0 instead of 0.0. That is harmless, but the check that a repaired machine is
  *exactly* the original failed, so it was fixed.
- "More ways to train" showed its contents while closed. One mission could never be finished. The Lab link ran off a phone's screen.
- An unknown brain in a download link crashed the request instead of saying "not found".

**Acceptance, first half.** A fresh copy with a new environment installed in 32 seconds, with all packages already downloaded. From
launch to a walking dog took 32 seconds, while the experiment was using the graphics card.

## 2026-12-23, 09:00: Phase 7, the experiment

**Run.** `configs/instinct-study.toml` from start to finish: 10 dogs for 20 million steps, then 5 million more each with limp legs. It took about
an hour and a half and used a copy of the code made before the start, so work on the app couldn't change it. Results: [REPORT.md](REPORT.md).

**Answer.** Hybrids passed the walking test after 3.8 million steps, learning alone after 10.5 million. Learning alone ended closer to the asked speed
and used 40% less motor work. With a limp leg nobody could keep the asked speed, with or without extra practice.

**Checked before writing.** Hybrid seed 13 seemed to walk at 3.0 million steps but was recorded at 8.9 million. That is right: the test also refuses
walks in which the body or legs drag on the ground. The table's label for the looser count said "walking test passed", which was wrong. It now
says "kept the asked speed without falling". No number changed.

**Tests.** The training, task, physics and study tests all pass (30), run again after the last changes to the app.

**Acceptance, second half.** In the fresh copy I followed only [docs/LAB.md](docs/LAB.md): wrote the "stay low" reward, ran the example study without
a browser (2 methods, 5 seeds), and got the table and the SVG plot. It took 13 minutes, because I cut practice from 15 to 2 million steps. So
no dog walks yet, and this tests the workflow, not the reward. It showed that the table said "never" for motor work when there was nothing to
measure. It now says "n/a".

**Still open.** The test with three friends needs real people. No exported brain has been tried on real hardware.

## 2026-12-23, afternoon: a real Windows app

**Built.** `Robot Brain Lab Setup.exe`, 107 MB. It installs an app with its own window, about 200 MB on disk, without administrator rights, Python
or a terminal. [packaging/windows](packaging/windows/README.md) has the details. The small size comes from leaving out the graphics card
parts until someone wants to train, dropping developers' files, and Windows' own file compression, which cuts the rest by almost two thirds
without slowing the start.

**Problems found by using the installed app, and fixed**

- Windows' `expand.exe` loses a file without any error when it is alone in its archive. Setup now checks every file against a list.
- The export for a real robot needed `onnx`, which only came along with the training parts. It is now part of the app.
- `mjlab` refuses to start without a video helper I had left out as unnecessary.
- In a window about 1000 pixels wide, the help boxes covered the Train panel.
- The first start took 25 seconds, mostly the virus scanner. Setup now does that part, and starts take about 7 seconds.

**Checked in the installed app.** Watching, blocks, own sensors and rewards, the torture test (44, the same as before) and the export for a real robot
work without the training parts. The app then downloaded them (2.4 GB, about 9 minutes here; 2.5 GB on disk). A training run closed halfway was saved, and
continued to the end after reopening. Updating, opening twice, removing, and refusing to install while open all work. All tests pass (268).

**Not checked.** Another computer, Windows 10, a PC without an NVIDIA card, and how SmartScreen treats a downloaded copy.

## 2026-12-23, evening: version 0.9.0, a new design and the way into the field

**Asked for.** The page looked like Scratch and should look like professional software. The app should be ready to sell or share, and a real starting point for
people who want to work in robotics.

**Built**

- **A new page.** One calm look in dark and light, a tool rail, inspector panels, live graphs of speed and foot contacts, and nodes with wires instead of
  puzzle blocks. Guided by the public "taste" design rules (read on GitHub, not installed).
- **Learn:** ten lessons. The app checks the goals itself, so nothing can be ticked off by hand.
- **Code** behind every brain, reward and run, as Python that runs without the app.
- **Project export** for GitHub, with code, results, a README and a script that trains again with the same settings.
- **Where next:** courses, tools and small real robots. Every link was opened and read.
- **For PCs without an NVIDIA card:** practice by evolution on the processor, and a real finished training run to explore.
- **The Windows app:** the page's bar is the window's title bar, with a new start screen, setup window and error screen.
- [docs/SELLING.md](docs/SELLING.md): licences, signing, the Store, the name and a listing text.

**Problems found by using the app, and fixed**

- A cold start took 9.3 seconds until the robot moved. It takes 2.8 now, on this PC.
- On a 144 Hz screen the page drew far more pictures than the physics sends. The app used almost two processor cores, and uses about half a core now.
- **The exported controller read its network from the disk again in every step.** It is the code a real robot would run 50 times a second. It now reads it once.
- Closing the app during an export took 36 seconds. It takes 5 at most.
- The setup window failed with "Out of memory", because its picture was used after its file had been closed.
- Every maximise and restore made the window 31 pixels taller.
- A GPL package came along with the training parts. It is only for several graphics cards, so it is left out, and training was tested without it.

**Not explained.** Twice in about 200 pictures of the window, its three buttons were missing. It couldn't be reproduced in three different ways. They are now redrawn every
second, which should repair it, but the cause is unknown.

**Checked.** All tests pass: 318 in Python and 37 for the page. The final setup was installed from nothing and used.

**Not checked.** Another PC, Windows 10, a PC without an NVIDIA card, other screen scalings, and what SmartScreen says. Nobody but the makers has used it. The export
has never driven a real robot.

## 2026-12-23, night: version 0.10.0, reach the flag, and bring in any robot

**Asked for.** Place a flag, let the robot learn to reach it past obstacles, punish failures and reward it for getting faster. And let people import any robot or
machine they want.

**Built**

- **A flag in the World screen,** and a second thing to train: reach it. The points come from getting closer by the shortest way round, from arriving, from being
  quick, and are lost by falling or being late. The sliders "Reward being fast" and "Punish failures" change how much. The run page shows how often it gets there and
  how long it takes.
- **Bring in a machine:** a URDF or MuJoCo file with its shapes, a folder or a zip, chosen or dropped anywhere in the window. The app finds legs, wheels or rotors,
  motors and a pose to stand in, says what it had to guess, and lets you correct it.
- **An example that everyone can watch:** a dog that learned to reach the flag. It is labelled as an example, with its real test results.

**Measured** (10 tries each; the table is in [docs/LAB.md](docs/LAB.md))

- The pre-trained walker, steered straight at the flag, reaches it in 0 of 10 because of the walls. After 15 million steps (5 minutes) a dog reaches it in 10 of 10, first
  in 6.8 seconds and at the end in 3.1.
- On 18 courses it had never seen, that dog arrived in 90 of 90 tries. The courses had up to five boxes and walls. Mazes and stairs weren't tried.
- **Against our expectation, starting from the pre-trained brain didn't help.** Dogs from nothing needed as much practice and ended up faster (2 seeds each).
- Two machines from URDF files learned from nothing: a four-legged one to follow orders (10 of 10) and to reach the flag (10 of 10 in 2.4 seconds), and a car with steering
  wheels to reach the flag (9 of 10).
- **An imported humanoid (Unitree G1, 29 motors) learned to walk from nothing:** 10 of 10 on the walking test after 14.8 million steps, without a fall, at 0.47 m/s when
  asked for 0.5. One run, stopped there. It hasn't been trained to reach a flag.

**Problems found by trying it, and fixed**

- One copy among thousands got impossible numbers in the rover's training, and that stopped the whole run. Such a copy now starts again, in every kind of training.
- **The humanoid learned to fall over as fast as it could.** With 29 motors, jerky movement cost more points than it could earn, and falling ended the loss. The
  penalty now counts per motor, and staying up earns something.
- Exporting a brain that goes to a flag crashed, and so did one for a machine with both joints and wheels.
- A car that steers and drives couldn't be trained, because it has two kinds of motors.
- The torture test gave flag brains 0 points for not following orders they never learned. It now says that they have their own test.
- The camera cut off everything taller than a dog.

**Checked.** All 414 tests of the engine and 38 of the page pass. The setup file (112 MB) was installed in a trial folder. There, a six-legged machine was brought in and stood
up, and the example dog reached the flag.

**Not checked.** Other robots than the ones named here, a real drop of a folder by hand, another PC, Windows 10, and any real robot.

## 2026-12-25: published under the MIT licence

- The project got a licence (MIT) and went to GitHub.
- The email address in the 23 commits so far was replaced with GitHub's private one. That gave every commit a new number. The two example runs name the
  commit they were made with, so those numbers were updated. Nothing else in the history changed.
- `samples/spider.urdf` is a small six-legged machine for trying **Bring in a machine**.
- The README got recordings, a video and charts. The recordings show the real app and real brains, at true speed unless they say otherwise. The charts are drawn from measured
  results in `docs/media/results.json` by `tools/readme_charts.py`.
- Version 0.10.0 is a download on GitHub now. The setup file was built again so that it contains the MIT licence. Checked in a fresh folder: it installs, the window opens and closes, the
  dog reaches the flag in 3.5 s, and `samples/spider.urdf` comes in. Windows Defender finds nothing. It isn't signed, and it hasn't been tried on a second PC.
