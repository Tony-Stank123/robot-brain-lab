# Later

Ideas deliberately left out of version 1.

**From the brief**
- More robots (the robot plugin is the route), including humanoids
- User-uploaded robots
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
