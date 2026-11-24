source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
timeout 900 python scripts/watch_grid.py --run v2t_gpu --video runs/v2t_grid_test.mp4 --seconds 4 2>&1 | grep -E "wrote|loaded|rror"
ffmpeg -loglevel error -y -i runs/v2t_grid_test.mp4 -vf "select=eq(n\,22)" -frames:v 1 runs/v2t_grid_test.png
