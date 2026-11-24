source ~/venvs/catch/bin/activate; cd /mnt/c/Users/abzhong/nero-catch
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
python design_opt/optimize.py --run rigid --workers 3 --gens 24 > design_opt/logs/opt_rigid.out 2>&1 &
python design_opt/optimize.py --run liner30 --liner 0.3 --workers 2 --gens 20 > design_opt/logs/opt_liner30.out 2>&1 &
wait
