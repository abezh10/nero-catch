# runs/

Outputs only (launchers are in `launch/`).

- `rl/<run>/`: `config.json`, `metrics.csv`, `train.log`, `params_best.pkl` per training run (all checkpoints and videos are on Hugging Face only).
- `star_search/`: cup-search logs and the winners of each round (`r3_best.json` is copied to `design_opt/star_designs/`).
- `ceiling/`, `cam_view/`, `catch_records/`: outputs of the evaluation and viewing scripts.
- Loose `_*.py` files are one-off analyses (not in git; on Hugging Face).
