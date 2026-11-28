ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
# usage: run_val_c.sh key [key...]   full held-out grid, stiff + base contact
for k in "$@"; do
  python design_opt/validate_final.py $k $k --contact stiff > design_opt/logs/val_${k}_stiff.out 2>&1
  python design_opt/validate_final.py $k $k --contact base > design_opt/logs/val_${k}_base.out 2>&1
done
