ps -eo pid,args | grep '[c]atch.train_mjx' | grep v3_stereo_ft
for p in $(ps -eo pid,args | grep '[c]atch.train_mjx' | grep v3_stereo_ft | awk '{print $1}'); do kill $p; done
sleep 3; ps -eo pid,args | grep '[c]atch.train_mjx' || echo "stopped"
