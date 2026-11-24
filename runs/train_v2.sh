source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
mkdir -p runs/rl/v2_ppo
python -u -m catch.train --catcher v2 --envs 6 --hours 8.25 --name v2_ppo 2>&1 | grep --line-buffered -v -i warn > runs/rl/v2_ppo/train.log
echo "EXIT $?" >> runs/rl/v2_ppo/train.log
