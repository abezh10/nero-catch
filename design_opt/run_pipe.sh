source ~/venvs/catch/bin/activate; cd /mnt/c/Users/abzhong/nero-catch
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
python design_opt/pipeline_check.py rigid_1 200 > design_opt/logs/pipe_rigid_1.out 2>&1
python design_opt/validate_final.py rigid_1_kmeans design_opt/gen/scene_rigid_1_kmeans.xml --contact stiff --errs 0 1.5 >> design_opt/logs/pipe_rigid_1.out 2>&1
