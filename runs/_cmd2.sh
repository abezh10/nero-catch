source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
python tools/build_model.py 2>&1 | grep -E "wrote|catcher:"
MUJOCO_GL=egl python scripts/watch_throws.py --video runs/toss.mp4 --n 6 2>&1 | grep -v -i warn
