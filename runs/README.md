# runs/

Outputs only (launchers are in `launch/`).

| Folder | What | In git |
|---|---|---|
| `rl/<run>/` | One folder per training run: `config.json`, `metrics.csv`, `train.log`, `params_best.pkl`. Index of all runs: [`rl/README.md`](rl/README.md) | Yes (checkpoints and videos are on Hugging Face only) |
| `eval/` | Evaluation results behind the main README's numbers: [`eval/README.md`](eval/README.md) | Yes |
| `pipelines/` | Logs of chained jobs from `launch/pipelines/` (`chain_*.log`, `queue_v3_vs_v2t*.log`), the notes of the first overnight run (`overnight_log.md`), and `.pc_ready`, a flag file that `queue_v3_vs_v2t*.sh` checks | Yes |
| `star_search/` | Star-cup search logs and winners (`<tag>.jsonl`, `<tag>.out`, `<tag>_best.json`). Winners are copied to `design/star/designs/` | Yes, except the `.mp4` reels (Hugging Face) |
| `ball_net/<name>/` | Learned ball detectors from `scripts/cameras/ball_net.py`: `config.json`, `params.pkl`, `train.log` | Yes |
| `camera_data/<set>/` | Rendered webcam frames and their labels (`scripts/cameras/`) | No (Hugging Face) |
| `ceiling/`, `cam_view/`, `catch_records/` | Outputs of the evaluation and viewing scripts | No (Hugging Face) |
| `viz/` | Videos and stills from the viewing and physics scripts (`--video runs/viz/<name>.mp4`); curated ones are copied to `docs/gallery/media/` | No (Hugging Face) |

One-off analysis scripts that used to sit loose in `runs/` are now in `archive/oneoff_analyses/`.
