source ~/venvs/catch/bin/activate; cd /mnt/c/Users/abzhong/nero-catch
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
for d in v2t v3; do
  python design_opt/validate_final.py $d models/scene_$d.xml --contact stiff > design_opt/logs/val_${d}_stiff.out 2>&1
  python design_opt/validate_final.py $d models/scene_$d.xml --contact base > design_opt/logs/val_${d}_base.out 2>&1
done
