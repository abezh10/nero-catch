until grep -q "done in" /mnt/c/Users/abzhong/nero-catch/runs/rl/v2t_gpu/train.log; do sleep 30; done
bash /mnt/c/Users/abzhong/nero-catch/runs/make_videos.sh v2t_gpu
