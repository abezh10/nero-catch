# nero-catch

An AgileX Nero 7-DOF arm learning to catch an underhand-thrown tennis ball (3–5 m) in a rigid 3D-printed cup, seen
only through two ordinary webcams. The catching policy (Brax PPO in MuJoCo/MJX) and the cup's shape were designed
together: the cup was searched with the trained policy in the loop.

<p align="center"><img src="docs/gallery/media/star_r3_catch.gif" width="640" alt="Simulated catch with the round-3 star cup, real time then 1/4 speed"></p>

## Results (simulation)

| | |
|---|---|
| **Catch rate** | **86.3%** of 2048 realistic throws, against 68.4% for the best earlier cup and policy on the same throws |
| With better sensing | 90.1% with 3x better camera calibration and 2x better ball detection; 90.6% with perfect sensing |
| Cup | Round-3 "star" cup, 239 g: [`design/star/stl/star_r3_best_mm.stl`](design/star/stl/star_r3_best_mm.stl) |
| Policy | [`runs/rl/star_spec3_s/params_best.pkl`](runs/rl/star_spec3_s/) |
| Sensing | Two 1080p webcams at 60 fps, 1.2 m apart, about 1.2 m behind the arm |

"Realistic" means the policy only sees what the simulated webcams see, with calibration and detection errors, ball
spin and stiff contact. A policy given the true ball state catches 97.7% (round-2 cup), so the remaining misses come
mostly from sensing. Where each number comes from: [`runs/eval/README.md`](runs/eval/README.md).

<p align="center">
  <img src="docs/gallery/charts/catch_by_generation.png" width="49%" alt="Catch rate by cup generation">
  <img src="docs/gallery/designs/star_r3.png" width="49%" alt="Round 1-3 star cups">
</p>

Tried and not better: internal ribs, smoother walls, letting the arm "give" on impact, a privileged
critic, teacher-student distillation, a wider camera baseline and a third camera.

The full story, from the first CPU runs to this benchmark, with videos and what did and didn't work:
[**gallery**](docs/gallery/index.html) (open `docs/gallery/index.html`; reel: [`star_r3_reel.mp4`](docs/gallery/media/star_r3_reel.mp4)).

## How it works

- **Simulation:** MuJoCo/MJX model of the arm, the cup and the ball (drag and spin), with the arm's response fitted to
  the real arm (system ID).
- **Sensing:** two simulated 60 fps webcams with realistic errors; a spin-aware tracker turns pixels into a predicted
  ball path, which the policy sees.
- **Training:** Brax PPO on the GPU, 4096 throws in parallel.
- **Cup design:** a policy trained on a whole family of cup shapes scores candidate cups in a CMA-ES search; the winner
  gets its own fine-tuned policy. Three rounds of this gave the r3 cup.

## Repository

```
catch/      the library: simulation environments, throws, cup geometry, trainer
design/     the cups: star/ (current), legacy/ (earlier optimizers), manual/ (first hand-made cups)
models/     MuJoCo scenes and meshes, build_model.py, third_party/ (AgileX URDF)
scripts/    command-line tools by job: eval/, design/, physics/, viz/, checks/, train/, sync/
launch/     shell launchers for long jobs: train/<run>.sh, pipelines/, eval/, design/
runs/       outputs: rl/<run>/ (every training run), eval/ (results), pipelines/, star_search/
rig/        the physical robot: cameras/ (detector, calibration), arm/ (CAN interface, system ID)
docs/       gallery/ (results website), research/ (notes)
env/        environment setup (WSL and Windows) and the machines used
archive/    one-off scripts and the old -> new path lists of each reorganisation
```

Each folder has a README. Indexes: [training runs](runs/rl/README.md), [evaluation results](runs/eval/README.md),
[cup designs](design/README.md), [models](models/README.md), [launchers](launch/README.md), [scripts](scripts/README.md).

## Getting started

Everything runs in WSL2 (Ubuntu 24.04) except the rig tools. Full setup, including the files that live only on
Hugging Face: [`REPRODUCE.md`](REPRODUCE.md).

```bash
bash env/setup.sh && source .venv/bin/activate          # Python environment in .venv/

# evaluate the best system on 1024 realistic throws (CPU, ~10 min)
JAX_PLATFORMS=cpu python scripts/eval/ceiling_tests.py --n 1024 --senses cam --no_reach
# watch it catch
python scripts/viz/star_reel.py --run star_spec3_s --designs design/star/designs/r3_best.json --video runs/rl/star_spec3_s/reel.mp4
# train it again under a new name (GPU, hours)
RUN=star_spec3b_s bash launch/train/star_spec3_s.sh
# run a whole new co-design round (GPU)
bash launch/pipelines/chain_round.sh 6
```

The complete copy, with every checkpoint, the AgileX URDF and all videos, is on Hugging Face:
[`abzhong/nero-catch`](https://huggingface.co/abzhong/nero-catch).

## Next: the real arm

Simulation has levelled off, so the next steps are on the rig:

1. Print the r3 cup and drop-test a ball into it to check the simulated bounce.
2. Repeat the arm system ID with the printed cup (`rig/arm/arm_response.py`; it moves the arm). The simulated arm was
   fitted with a 110 g cup, and r3 is 239 g.
3. Mount the webcams 1.2 m apart and calibrate them ([`rig/cameras/README.md`](rig/cameras/README.md)).
4. Build an LED test for camera latency, then the live loop: cameras → detector → tracker → policy → arm at 100 Hz.

The rig tools run in Windows Python (`env/setup_windows.ps1`), where the cameras and the CAN adapter are attached.
