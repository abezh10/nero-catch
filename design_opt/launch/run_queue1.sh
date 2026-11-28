ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT/design_opt
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
until grep -q "\[" logs/val_rigid_1_base.out 2>/dev/null; do sleep 5; done
mv logs/val_rigid_1_stiff.out logs/val_rigid_3_stiff.out; mv logs/val_rigid_1_base.out logs/val_rigid_3_base.out
mv logs/val_rigid_1_stiff_None.json logs/val_rigid_3_stiff_None.json; mv logs/val_rigid_1_base_None.json logs/val_rigid_3_base_None.json
cd ..
python design_opt/validate_final.py rigid_1 rigid_1 --contact stiff > design_opt/logs/val_rigid_1_stiff.out 2>&1
python design_opt/validate_final.py rigid_1 rigid_1 --contact base > design_opt/logs/val_rigid_1_base.out 2>&1
python design_opt/validate_final.py rigid_2 rigid_2 --contact stiff --errs 1.5 > design_opt/logs/val_rigid_2_stiff.out 2>&1
python design_opt/validate_final.py rigid_4 rigid_4 --contact stiff --errs 1.5 > design_opt/logs/val_rigid_4_stiff.out 2>&1
