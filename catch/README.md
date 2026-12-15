# catch/

The library everything else imports (`from catch import cam_env`, `python -m catch.train_mjx`).

| File | What |
|---|---|
| `cam_env.py` | The environment used for everything current: the policy sees the ball only through two simulated webcams (detector errors, latency, calibration errors) and a spin-aware tracker. Also holds the camera placement and the fitted arm model |
| `mjx_env.py` | The base GPU (MJX) catching environment `cam_env.py` builds on: arm, cup, ball, reward and the base observations |
| `train_mjx.py` | Brax PPO training; writes `runs/rl/<run>/` |
| `throws.py` | Underhand throw generator with air drag |
| `star_cup.py` | The star-cup shape family: design code -> wall geometry and collision tiles. Radial (57 numbers: ring radii, rim heights, floor), loft (68: plus ring offsets and free ring heights, for leaning walls and hooked lips; `to_loft` gives the same cup) and rib (69). `printable()` checks clearance, overhang, lip and mass |
| `shape_field.py` | Per-environment cup shapes for shape-conditioned training |
| `legacy/` | The first CPU environment and Stable-Baselines3 trainer ([`legacy/README.md`](legacy/README.md)) |
