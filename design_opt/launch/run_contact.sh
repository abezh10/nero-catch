ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
A="--n 60 --tilt 0 20 40 --aim -15 0 15 --mode full"
for sc in v3 v2t; do
python design_opt/fasteval.py --scene models/scene_$sc.xml $A --ball_solref -150000 -71 > design_opt/logs_stiff_$sc.txt 2>&1 &
python design_opt/fasteval.py --scene models/scene_$sc.xml $A --liner_solref -20000 -101 > design_opt/logs_liner30_$sc.txt 2>&1 &
python design_opt/fasteval.py --scene models/scene_$sc.xml $A --ball_solref -150000 -71 --liner_solref -150000 -260 > design_opt/logs_stiffliner30_$sc.txt 2>&1 &
done
wait
