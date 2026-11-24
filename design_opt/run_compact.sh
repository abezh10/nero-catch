source ~/venvs/catch/bin/activate; cd /mnt/c/Users/abzhong/nero-catch
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
until grep -q BEST design_opt/logs/opt_rigid.out; do sleep 10; done
python design_opt/optimize.py --run compact --workers 3 --gens 14 --rmax 55 --zmax 110 > design_opt/logs/opt_compact.out 2>&1
