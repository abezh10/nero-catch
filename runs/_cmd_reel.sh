source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
python scripts/best_reel.py "$@" 2>&1 | grep -v -E "^W0|^I0|TfrtCpu|dllPath|IsWddm|macro_block|fork"
