# rig/arm/

Real-arm interface and system identification of the AgileX Nero.
Everything that talks to the arm runs in Windows Python (`& $py rig/arm/<script>.py` in PowerShell; setup in
[`REPRODUCE.md`](../../REPRODUCE.md#4-real-arm));
the offline analysis also runs in WSL.

- `nero_link.py`: shared CAN connection (gs_usb adapter). `rig/cameras/` uses only `connect` + `joints` (read-only).
- Read-only checks (send no motion commands): `probe.py`, `read_limits.py`, `fb_latency.py`, `fk_check.py`.
- `arm_response.py`: system-ID step/ramp/chirp tests. **This one moves the arm**; run it only deliberately.
- Offline analysis: `analyze.py` (per-joint response), `fit_arm.py` (fit the sim arm to a log), `sim_replay.py` (replay a log in MuJoCo).
- `logs/`: recorded tests and fits. `parked_pose.json`: safe parked joint angles.
