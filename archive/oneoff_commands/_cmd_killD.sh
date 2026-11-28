ps -eo pid,args | grep '[c]atch.train_mjx' | grep v3_stereo_pc_s
for p in $(ps -eo pid,args | grep '[c]atch.train_mjx' | grep v3_stereo_pc_s | awk '{print $1}'); do kill $p; done
sleep 3; ps -eo pid,args | grep '[c]atch.train_mjx' | grep -c v3_stereo_pc_s
