source ~/venvs/catch/bin/activate; cd /mnt/c/Users/abzhong/nero-catch
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
for d in v2t v3; do
  python design_opt/validate_final.py $d models/scene_$d.xml --contact stiff --liner 0.3 --errs 1.5 > design_opt/logs/val_${d}_stiff_liner.out 2>&1
done
