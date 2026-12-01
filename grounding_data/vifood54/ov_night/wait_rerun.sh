#!/usr/bin/env bash
# chờ GPU trống >= 14 GB trong 3 lần đo liên tiếp (mỗi 60 s) rồi chạy lại pipeline đêm
cd /mnt/atin_t2/tuan/SoPSoP
ok=0
while [ $ok -lt 3 ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -ge 14000 ]; then ok=$((ok+1)); else ok=0; fi
  echo "[$(date '+%T')] GPU trống ${free} MiB (đạt $ok/3)"
  [ $ok -lt 3 ] && sleep 60
done
echo "[$(date '+%F %T')] GPU đủ trống -> chạy lại pipeline" | tee -a grounding_data/vifood54/ov_night/SUMMARY.md
bash scripts/vifood54/run_ov_pseudo_night.sh 2>&1 | tee -a grounding_data/vifood54/ov_night_console.log
