# nero-catch

This project teaches an AgileX Nero, a 7-DOF arm, to catch an underhand tennis ball thrown from 3–5 m. It uses a rigid
3D-printed cup and two cheap webcams, with no motion capture. Everything is trained in simulation: a PPO policy
(Brax) runs on MuJoCo MJX on the GPU and only sees the ball the way the real webcams would, with noise, latency and
calibration error. The cup wasn't designed by hand either. It came out of a CMA-ES search in which each candidate shape
is scored by a trained policy that actually tries to catch with it.

<p align="center"><img src="docs/gallery/media/star_r3_catch.gif" width="640" alt="Simulated catch with the round-3 star cup, real time then 1/4 speed"></p>

## Current best (in sim)

The best system so far is the round-3 star cup with the calm policy `star_live_s`. On 2048 test throws aimed the
way a person aims (drag included) it catches **87.6%**, with the cup moving less than any earlier policy, and it keeps
81.2% under the real loop's timing and dropouts (`--live_gaps`), 84.9% with the learned ball detector's error model. Every change and its before/after score:
[`runs/eval/changes.md`](runs/eval/changes.md).

| | |
|---|---|
| Catch rate | **87.6%** of 2048 throws at full realism; 81.2% with the live loop's wait, unseen throws, jitter and delays (84.9% with the learned detector's error model). The older `star_spec3_s` scored 86.3% on throws aimed with a drag shortcut, 79.8% on these |
| Cup | Round-3 "star" cup, about 226 g printed: [`design/star/stl/star_r3_best_mm.stl`](design/star/stl/star_r3_best_mm.stl) |
| Policy | [`runs/rl/star_live_s/params_best.pkl`](runs/rl/star_live_s/) (peak cup speed 0.63 m/s, still after the catch) |
| Cameras | Two 1080p webcams at 60 fps, 1.2 m apart, about 1.2 m behind the arm |

<p align="center">
  <img src="docs/gallery/charts/catch_by_generation.png" width="49%" alt="Catch rate by cup generation">
  <img src="docs/gallery/designs/star_r3.png" width="49%" alt="Round 1-3 star cups">
</p>

<p align="center"><a href="docs/gallery/media/star_r3_reel.mp4"><img src="docs/gallery/media/star_r3_reel.jpg" width="640" alt="Reel of the first six throws of a fixed seed (click to play)"></a><br>
<sub>The first six throws of a fixed seed, not cherry-picked (click for the video).</sub></p>

Most of the remaining misses come from sensing. A policy given the true ball state catches 97.7% (round-2 cup), and
better calibration and detection take the same r3 policy from 86.4% to 90.1% (left). Moving the cameras further apart
makes things worse, not better (right).

<p align="center">
  <img src="docs/gallery/charts/sense_sweep.png" width="49%" alt="Catch rate with smaller sensing errors">
  <img src="docs/gallery/charts/camera_spacing.png" width="49%" alt="Catch rate against stereo camera spacing">
</p>

Things that didn't beat r3: internal ribs (85.6% vs 86.6% on the same throws), smoothing out the wall's bumps,
letting the arm "give" on impact (its cup moves at most 0.41 m/s against a 6.4 m/s ball), a privileged critic,
teacher-student distillation and a third camera. Every number and the log behind it is in
[`runs/eval/README.md`](runs/eval/README.md). The whole story, from the first CPU runs to this benchmark, is in the
[gallery](docs/gallery/index.html).

## How it works

- **Simulation:** a MuJoCo/MJX model of the arm, cup and ball, with air drag and spin. The arm's response is fitted to
  logs from the real arm (system ID).
- **Sensing:** two simulated 60 fps webcams with detection noise, dropouts, latency and calibration error. A
  spin-aware tracker turns the pixels into a predicted ball path, and that prediction is what the policy sees.
- **Training:** Brax PPO on the GPU with 4096 throws in parallel. Most runs start from an earlier run's policy.
- **Cup design:** a policy trained on a whole family of cup shapes scores candidates in a CMA-ES search over a
  57-number design code. The winner gets its own fine-tuned policy, and the next round searches around it. Three rounds
  of this produced r3.

<p align="center"><img src="docs/gallery/charts/training_star.png" width="80%" alt="Star-cup training runs, each starting from the one before"></p>

## Contents

```
catch/      the library: simulation environments, throws, cup geometry, trainer
design/     the cups: star/ (current), legacy/ (earlier optimizers), manual/ (first hand-made cups)
models/     MuJoCo scenes and meshes, build_model.py, third_party/ (AgileX URDF)
scripts/    command-line tools by job: eval/, design/, physics/, viz/, checks/, train/, sync/
launch/     shell launchers for long jobs: train/<run>.sh, pipelines/, eval/, design/
runs/       outputs: rl/<run>/ (every training run), eval/ (results), pipelines/, star_search/
rig/        the physical robot: cameras/ (detector, calibration), arm/ (CAN interface, system ID)
docs/       gallery/ (results website), research/ (notes)
env/        environment setup for WSL and Windows, and the machines used
archive/    one-off scripts and the old -> new path lists of each reorganisation
```

Every folder has a README. The main indexes are [training runs](runs/rl/README.md),
[evaluation results](runs/eval/README.md), [cup designs](design/README.md), [models](models/README.md),
[launchers](launch/README.md) and [scripts](scripts/README.md).

## Setup

Everything except the rig tools runs in WSL2 (Ubuntu 24.04) from the repo root. [`REPRODUCE.md`](REPRODUCE.md) has
the full setup, including the files that live only on Hugging Face.

```bash
bash env/setup.sh && source .venv/bin/activate          # Python environment in .venv/

# evaluate the best system on 1024 realistic throws (CPU, ~10 min)
JAX_PLATFORMS=cpu python scripts/eval/ceiling_tests.py --n 1024 --senses cam --no_reach
# render it catching
python scripts/viz/star_reel.py --run star_spec3_s --designs design/star/designs/r3_best.json --video runs/rl/star_spec3_s/reel.mp4
# train it again under a new run name (GPU, hours)
RUN=star_spec3b_s bash launch/train/star_spec3_s.sh
# run a whole new co-design round (GPU)
bash launch/pipelines/chain_round.sh 6
```

The complete copy, with every checkpoint, the AgileX URDF and all videos, is on Hugging Face at
[`abzhong/nero-catch`](https://huggingface.co/abzhong/nero-catch).

## Transfer to real

Simulation has levelled off, so the next steps are on the real rig:

1. Print the r3 cup and drop a ball into it to check the simulated bounce.
2. Redo the arm system ID with the printed cup (`rig/arm/arm_response.py`, which moves the arm). The simulated arm was
   fitted with a 110 g cup. r3 prints at about 185 g on the Bambu P1S in PLA (2 walls, 15% infill, as sliced by
   OrcaSlicer with `scripts/design/slice_mass.py`), or about 84 g with the thin 0.9 mm wall
   (`design/star/stl/star_r3_best_thin_mm.stl`).
3. Mount the webcams 1.2 m apart and calibrate them by following [`rig/cameras/README.md`](rig/cameras/README.md).
4. Measure camera latency with an LED test, then build the live loop: cameras → detector → tracker → policy → arm at
   100 Hz.

The rig tools run in Windows Python (`env/setup_windows.ps1`), because the cameras and the CAN adapter are attached to
Windows.
