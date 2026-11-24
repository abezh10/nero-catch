source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
for c in v2t v2w13 v2w15; do
  echo "== $c"
  python scripts/catcher_test.py --scene models/scene_$c.xml --n 60 --tilt 20 40 --aim 0 --err 0 1 2 4 2>&1 | grep -v -E "^W0|^I0"
done
