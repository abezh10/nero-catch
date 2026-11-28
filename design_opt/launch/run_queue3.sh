ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
until grep -q BEST design_opt/logs/opt_compact.out; do sleep 10; done
until grep -q "\[" design_opt/logs/val_liner30_2_stiff_liner.out 2>/dev/null; do sleep 5; done
python design_opt/pick.py 4 > design_opt/logs/pick_final.txt 2>&1
V=design_opt/validate_final.py
python $V compact_1 compact_1 --contact stiff > design_opt/logs/val_compact_1_stiff.out 2>&1 &
python $V compact_1b compact_1 --contact base > design_opt/logs/val_compact_1_base.out 2>&1 &
python $V compact_2 compact_2 --contact stiff --errs 1.5 > design_opt/logs/val_compact_2_stiff.out 2>&1 &
python $V compact_3 compact_3 --contact stiff --errs 1.5 > design_opt/logs/val_compact_3_stiff.out 2>&1 &
wait
