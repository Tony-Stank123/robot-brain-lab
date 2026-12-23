# Does a hand-written instinct help a robot dog?

2026-12-23. **Simulation only.** These results may not carry over to a real robot.

## The short answer

I compared three kinds of brain: a hand-written trot alone (**instinct**), a neural network trained from nothing (**learning**), and a
network that learns corrections on top of the trot (**hybrid**).

- **Learning faster: yes.** Hybrids passed the walking test after 3.8 million steps of practice on average. Learning alone took 10.5 million.
- **Walking better in the end: no.** After equal practice, learning alone kept the asked speed more closely and used 40% less motor work.
- **Recovering better from an injury: not in a useful way.** With a limp leg, no brain of any kind could keep the asked speed, not even after
  extra practice. After that practice the hybrids did fall less often, 16% of trials against 31%, but they barely moved.

![Speed in the walking test against practice. Hybrids reach the asked speed at about 3 million steps, learning alone at about 12 million, and learning ends slightly closer to it.](docs/instinct-learning.png)

## What was done

The machine is a simulated Unitree Go1 on flat ground. The design was fixed in [the settings file](configs/instinct-study.toml) before the first run.

| | Instinct | Learning | Hybrid |
|---|---|---|---|
| Brain | [Trot](configs/Trot.json), made of blocks | Network (PPO) | Trot, plus half of what a network adds |
| Practice | None | 20 million steps | 20 million steps |
| Trained dogs | None: it has no randomness to repeat | 5 (seeds 10 to 14) | 5 (the same seeds) |

A *seed* fixes the random choices in training. Training again with other seeds shows how much of a result is luck. Learning and hybrid had
the same rewards, settings and network size. Both could also feel the trot's 3-per-second clock, so a clock alone can't explain a win.

- **Walking test (`walk-flat@1`):** walk at 0.5 m/s for 10 seconds, from 10 different starts. At least 9 of the 10 must stay within
  0.15 m/s without falling. The dog must also really step: no dragging, sliding or crouching. Saved brains were tested about every million steps.
- **Shoves:** sudden sideways pushes of 1.0 and 1.5 m/s, 20 for each dog.
- **Injury:** all three motors of one leg go limp. Each leg was tested in turn, 10 times.
- **Extra practice:** 5 million more steps for each learned brain, in which every simulated dog had a random limp leg.

Numbers are means over the 5 dogs, with 95% confidence intervals in brackets. The last column compares hybrid with learning seed by seed.
A winner is named only if that interval excludes zero.

## Results

### Healthy dogs, after 20 million steps

| Measure | Instinct | Learning | Hybrid | Better |
|---|---|---|---|---|
| Practice before first passing the test (million steps) | never passed | 10.5 (8.3 to 12.7) | 3.8 (0.2 to 7.4) | **Hybrid**, by 6.7 (4.5 to 8.9) |
| Speed error (m/s) | 0.21 | 0.03 (0.01 to 0.05) | 0.07 (0.06 to 0.08) | **Learning**, by 0.04 (0.02 to 0.06) |
| Falls | 0% | 0% | 0% | Same |
| Motor work (joules per metre) | 146 | 41 (37 to 46) | 68 (65 to 72) | **Learning**, by 27 (25 to 29) |
| Kept going after a shove | 0% | 36% (11 to 61) | 55% (41 to 69) | Can't tell |
| Time to recover, when it did (s) | never did | 0.40 (0.25 to 0.54) | 0.18 (0.11 to 0.24) | Hybrid, by 0.22 (0.06 to 0.38) |

All ten learned brains passed the walking test at the end.

### With a limp leg, no extra practice

| Measure | Instinct | Learning | Hybrid | Better |
|---|---|---|---|---|
| Kept the asked speed without falling | 0% | 0% | 0% | Same |
| Speed error (m/s; standing still scores 0.50) | 0.50 | 0.43 (0.37 to 0.50) | 0.42 (0.41 to 0.44) | Can't tell |
| Falls | 100% | 47% (24 to 71) | 54% (32 to 77) | Can't tell |

### With a limp leg, after 5 million steps of practice with limp legs

The instinct can't learn, so it isn't in this table.

| Measure | Learning | Hybrid | Better |
|---|---|---|---|
| Kept the asked speed without falling | 0% | 0% | Same |
| Speed error (m/s; standing still scores 0.50) | 0.45 (0.40 to 0.50) | 0.39 (0.34 to 0.43) | Hybrid, but only just: by 0.06 (0.00 to 0.12) |
| Falls | 31% (20 to 43) | 16% (6 to 26) | **Hybrid**, by 15 points (10 to 21) |

**Seen afterwards, so only exploratory:** the extra practice spoiled healthy walking in 2 of the 5 learning dogs (seeds 12 and 13), and in none of the
hybrids. The instinct may protect what was already learned. That would need its own experiment.

### Every dog's first pass (million steps)

| Seed | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|
| Learning | 9.9 | 8.9 | 11.9 | 12.9 | 8.9 |
| Hybrid | 3.0 | 2.1 | 3.0 | **8.9** | 2.1 |

Hybrid 13 kept the asked speed from 3.0 million steps, but its body or legs touched the ground too often to count as walking until 8.9 million.
Counting speed and falls alone, the averages would be 2.5 million for hybrids and 10.5 million for learning. The stricter test is the one that was planned.

## What might explain it

These are guesses, not findings.

- The trot already moves at about 0.29 m/s. A dog that begins by moving doesn't need to discover stepping. Learning alone
  stood almost still for the first 5 million steps or more.
- The same trot may hold the hybrid back later. The network's corrections are halved before they are added, so it may be harder to get away from a wasteful gait.
- Neither brain is told which leg is limp, and 5 million steps is little practice.

## What this doesn't show

- **The trot wasn't free.** I tuned it by searching over its settings, on the same kind of walking as the test. Learning alone needed none of that
  effort, and the steps saved don't count it. A trot tuned less, or by a beginner, may help less.
- **Five dogs per method is few.** "Can't tell" means just that, not "the same". There are also about ten comparisons here,
  so the narrow ones (shove recovery time, speed after practice) could be luck.
- **It is one trot, one machine, one speed and flat ground**, with one setting for how strongly the network's corrections count.
- **The brains sense their exact speed.** Real robots don't.
- **I had seen one early pair before this study.** With seed 0, the hybrid passed at 2.6 million steps and learning at 9.9 million. So the direction
  wasn't a surprise. Seeds 10 to 14 were unused until the study ran.
- **The plan changed before the study began.** It used 20 million steps instead of 50, and one round of practice with a random limp leg instead of
  one round per leg. With longer training, the final comparisons could differ.
- **Training and testing use two versions of the physics**, on the graphics card and on the processor. I compared them on flat ground only.

## Related work

I read the abstracts of these papers, not the full text. The idea isn't new, and I don't claim a first.

- Learning corrections on top of a controller: Johannink et al., 2018, [1812.03201](https://arxiv.org/abs/1812.03201), and
  Silver et al., 2018, [1812.06298](https://arxiv.org/abs/1812.06298).
- The same for legged robots: Carroll et al., 2023, [2302.07343](https://arxiv.org/abs/2302.07343), and Jeon et al., 2025,
  [2510.12717](https://arxiv.org/abs/2510.12717), which also reports needing less practice, with a far more advanced controller.
- Walking with damaged legs: Liu et al., 2022, [2210.00474](https://arxiv.org/abs/2210.00474), and Kim et al., 2024,
  [2403.00398](https://arxiv.org/abs/2403.00398).
- The learning method, PPO: Schulman et al., 2017, [1707.06347](https://arxiv.org/abs/1707.06347). Many robots at once: Rudin et al., 2021,
  [2109.11978](https://arxiv.org/abs/2109.11978).
- Why several seeds matter: Henderson et al., 2017, [1709.06560](https://arxiv.org/abs/1709.06560), and Agarwal et al., 2021,
  [2108.13264](https://arxiv.org/abs/2108.13264).

## Run it yourself

It took about an hour and a half on an RTX 4050 laptop. If it stops, the same command carries on.

```powershell
robotlab study configs/instinct-study.toml
```

```powershell
robotlab plot runs/studies/instinct --out instinct.svg
```

Every number above comes from [docs/instinct-results.json](docs/instinct-results.json). The graphics card isn't perfectly repeatable, so expect similar
numbers, not identical ones.
