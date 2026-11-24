source ~/venvs/catch/bin/activate; cd /mnt/c/Users/abzhong/nero-catch
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
# usage: run_val_c.sh key [key...]   full held-out grid, stiff + base contact
for k in "$@"; do
  python design_opt/validate_final.py $k $k --contact stiff > design_opt/logs/val_${k}_stiff.out 2>&1
  python design_opt/validate_final.py $k $k --contact base > design_opt/logs/val_${k}_base.out 2>&1
done
