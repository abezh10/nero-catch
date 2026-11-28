ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
ps -eo pid,args | grep -E '[q]ueue_BDC.sh|[t]rain_gpu_v3_ft.sh|[c]atch.train_mjx'
for p in $(ps -eo pid,args | grep -E '[q]ueue_BDC.sh' | awk '{print $1}'); do kill $p; done
for p in $(ps -eo pid,args | grep -E '[t]rain_gpu_v3_ft.sh' | awk '{print $1}'); do kill $p; done
for p in $(ps -eo pid,args | grep '[c]atch.train_mjx' | awk '{print $1}'); do kill $p; done
sleep 4; ps -eo pid,args | grep -E '[q]ueue_BDC|[c]atch.train_mjx' || echo "all stopped"
echo "QUEUE DONE (aborted $(date): soft ball contact lets the ball pass through walls; rerun as queue_BDC_s)" >> $ROOT/runs/rl/queue_BDC.log
