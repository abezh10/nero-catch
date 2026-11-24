pkill -f "catch.train_mjx"; pkill -f watch_grid.py; sleep 5
ps -eo pid,args | grep -E "train_mjx|watch_grid" | grep -v grep || echo "all stopped"
cd /mnt/c/Users/abzhong/nero-catch && rm -rf runs/rl/v1_gpu runs/rl/v2t_gpu
