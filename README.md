# nero-catch

Teach an AgileX Nero 7-DOF arm to catch a tennis ball in a 3D-printed cup, with RL in MuJoCo (MJX).

**Gallery:** open [`gallery/index.html`](gallery/index.html) for catcher designs, training curves, sim-to-real checks and videos.

**Complete copy:** the Hugging Face repo [`abzhong/nero-catch`](https://huggingface.co/abzhong/nero-catch) also holds every checkpoint,
the AgileX URDF and all videos. [`REPRODUCE.md`](REPRODUCE.md) explains how to rebuild everything on another computer.

## Layout

| Path | What |
|---|---|
| `assets/catcher/Nero_Catcher_Cup.stl` | Cup CAD (meters, origin at mount face, +Z out of cup) |
| `third_party/agx_arm_urdf/` | AgileX URDF + meshes (`git clone https://github.com/agilexrobotics/agx_arm_urdf`), not committed |
| `tools/build_model.py` | Generates `models/` from the URDF + cup STL (numpy + trimesh only) |
| `models/scene.xml` | Floor, ball, arm + cup — load this in MuJoCo |
| `scripts/drop_test.py` | Drops balls at increasing offsets; checks cup collision + bounce tuning |
| `scripts/view.py` | Interactive viewer |

## Model facts

- Tennis ball nominal: 67.0 mm, 57.7 g (ITF median); randomize 65.4–68.6 mm, 56.0–59.4 g in training.
- Cup: 100 g, mounted 6 mm above `flange_link` (same as the AgileX gripper). Collision = 157 primitives
  following the measured inner bowl profile. A median ball rests at z = 59 mm, 96% below the 90 mm rim.
- Catch tolerance: rim opening 77 mm vs 67 mm ball, so the ball must arrive within about ±4.5 mm of the axis.
- Joint gains/torques/armature are placeholders until system ID on the real arm.

## Setup (Windows host)

MuJoCo's DLLs are blocked by Windows application control on this machine, so everything runs in WSL2.

1. Admin PowerShell: `wsl --install -d Ubuntu-24.04`, then reboot and create a Linux user.
2. GPU (once the RTX 2080 Super is in): install the normal Windows NVIDIA driver. Do **not** install a driver inside WSL.
3. In Ubuntu:
   ```bash
   sudo apt update && sudo apt install -y python3-venv python3-pip git
   cd /mnt/c/Users/abzhong/nero-catch
   python3 -m venv ~/venvs/catch && source ~/venvs/catch/bin/activate
   pip install -r requirements.txt               # CPU: model building, drop tests, viewer
   pip install -r requirements-gpu.txt           # with an NVIDIA GPU: MJX training
   python scripts/drop_test.py
   python scripts/view.py                        # WSLg opens the window
   ```
