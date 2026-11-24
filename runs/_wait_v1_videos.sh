until grep -q "done in" /mnt/c/Users/abzhong/nero-catch/runs/rl/v1_gpu/train.log; do sleep 30; done
bash /mnt/c/Users/abzhong/nero-catch/runs/make_videos.sh v1_gpu
