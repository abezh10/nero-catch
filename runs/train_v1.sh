source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
mkdir -p runs/rl/v1_ppo
python -u -m catch.train --catcher v1 --envs 6 --hours 8.25 --name v1_ppo 2>&1 | grep --line-buffered -v -i warn > runs/rl/v1_ppo/train.log
echo "EXIT $?" >> runs/rl/v1_ppo/train.log
