source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
python scripts/watch_grid.py --run v2t_gpu --params best --video runs/v2t_gpu_best_grid.mp4 --seconds 30 2>&1 | grep -v -E "^W0|^I0|TfrtCpu"
