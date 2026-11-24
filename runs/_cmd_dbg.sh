source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
python runs/_sweep_v2.py 2>&1 | grep --line-buffered -v -E "^W0|^I0|TfrtCpu"
