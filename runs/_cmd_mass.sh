source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
python scripts/mass_sweep.py --run v2t_gpu 2>&1 | grep -v -E "^W0|^I0|TfrtCpu"
