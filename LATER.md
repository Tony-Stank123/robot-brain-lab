# Later

Ideas deliberately left out of version 1.

**From the brief**
- Arms that pick things up (they need a task of their own)
- Accounts, cloud training, mobile app
- Walking on rough ground, stairs and gaps

**Found during Phase 0**
- Run finished brains fully in the browser with the official MuJoCo WebAssembly
  package, so a brain can be shared as a web page with no install
- WSL2 as an optional faster or better-supported training setup
- A "locked joint" injury as well as the version 1 "limp leg"
- A hybrid where the network also changes the instinct's rhythm speed and step
  length, not just its output (as in Policies Modulating Trajectory Generators)
- Training with random injuries, as a stronger fourth method in the experiment
- Tests on a real robot

**Found during Phase 3**
- Rename and delete dogs from the app (for now, delete a run's folder in `runs`)
- Several differently trained dogs on screen side by side while they learn

**Found during Phases 5 to 7**
- Injuries and learning algorithms as plugins
- A queue for unrelated runs (a study already does its runs one after another)
- Show hills in the 3D view. For now the machine feels the hill but the floor looks flat
- Practice on hills and with loads. The pre-trained dog slows from 0.49 to 0.12 m/s on a 10 degree hill
- Compare CPU and GPU physics with obstacles, not only on flat ground
- Test whether an instinct protects healthy walking during injury practice. In the study, 2 of 5 learning-only dogs lost it and no hybrid did
- A Mac app: the engine and page work there, but it needs its own window program, and Macs can't train
- An MSIX package for the Microsoft Store, which signs it for free. The log and the training parts have to move out of the app's own folder first
- A quiet way to tell people that a new version exists, without watching them
- More than one language
- A button to remove only the training parts
- Repeat the study with other instincts, more seeds, and longer practice with limp legs

**Found with the flag and imported machines**
- A new random course for every copy in training, so that a brain learns courses in general
- Flags on top of stairs and ramps, and several flags in a row
- Stay at the flag after arriving, instead of starting again
- Read xacro and SDF files directly
- Tank tracks, and machines that swim or glide
- Show whether an imported motor is stronger than the real one, from its data sheet
