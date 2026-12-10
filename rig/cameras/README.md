# Real-rig camera tools (camera calibration and ball detection)

None of these scripts move the arm. The extrinsic calibration only *reads* joint angles; you move the arm yourself.

One-time setup (Windows Python): `py -m pip install -r env/requirements-windows.txt`, plus AgileX's `pyAgxArm` SDK for step 3
(see [`REPRODUCE.md`](../../REPRODUCE.md#4-real-arm)).

| Step | Command | Good result |
|---|---|---|
| 1. Ball colour | `py rig/cameras/ball_detector.py --cam 0`, press `t`, drag a box around the ball | Red ring stays on the ball, no false hits |
| 2. Lens, per camera | `py rig/cameras/calib_intrinsics.py --cam 0 --square_mm <measured>` (then `--cam 1`) | RMS < 0.4 px |
| 3. Camera poses | Ball Blu-Tacked in the cup; `py rig/cameras/calib_extrinsics.py --cams 0 1`, ~30 poses | Reprojection median < 1 px; error scale < 0.33 |

Camera placement: keep the pair about **1.2 m apart** (each ~0.6 m either side of the throw line, ~1.2 m behind the arm base and
1.2 m high). Wider was worse in simulation (2.4 m: 79.6% vs 86.4%). Fix them firmly (one rigid bar or two weighted tripods) and
tape-measure the lens-to-lens distance; step 3 prints the calibrated distance to compare.

Tips for detection (option 2):
- **Short exposure** (manual, 2 ms or less) with bright, even light. Blur is the biggest source of centre error at 6 m/s.
- **Plain, non-yellow background** behind the flight path; nothing tennis-ball coloured in view.
- Keep the 1920x1080 MJPG mode at 60 fps (check the fps shown in step 1).
- Calibrate with the **same ball, light and detector** used for catching: the detector's small lighting bias
  (~1.4 px toward the lit side in simulation) is then absorbed by the calibration.

Self-tests without hardware (WSL): `python rig/cameras/ball_detector.py --sim_test`, `python rig/cameras/calib_extrinsics.py --synthetic`.

Not covered yet: camera-to-arm clock offset (latency). The simulator assumes it's known to about ±3 ms after an LED test.
