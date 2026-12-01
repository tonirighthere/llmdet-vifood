#!/usr/bin/env bash
# Hàng đợi GPU 1/12: B1-EN-lr (trần đúng cho OV-lr, mốc đúng cho chương LLM), rồi đánh giá.
#   tmux new-window -t =training -n polite5 -c /mnt/atin_t2/tuan/SoPSoP 'bash scripts/vifood54/queue_0112.sh'
set -uo pipefail
cd "$(dirname "$0")/../.."
L=llmdet_vietnamese_food/work_dirs
exec python scripts/vifood54/gpu_polite.py --name q0112 -- \
  "bash scripts/vifood54/run_ov_lr.sh b1 >> $L/b1_lr.log 2>&1" \
  "bash scripts/vifood54/eval_b1_lr.sh >> $L/eval_b1_lr.log 2>&1"
