source ~/venvs/catch/bin/activate; cd /mnt/c/Users/abzhong/nero-catch
for c in v2t v3; do echo "== $c"; python scripts/catcher_test.py --scene models/scene_$c.xml --n 60 --tilt 0 20 40 60 --aim -20 0 20 --err 0 2 & done; wait
