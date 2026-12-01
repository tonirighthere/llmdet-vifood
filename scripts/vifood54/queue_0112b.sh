#!/usr/bin/env bash
# B1-EN-lr dừng sớm ở iter 10000/16000 (theo yêu cầu, để kịp so sánh): test checkpoint best rồi đánh giá như eval_b1_lr.sh.
#   tmux new-window -t =training -n polite6 -c /mnt/atin_t2/tuan/SoPSoP 'bash scripts/vifood54/queue_0112b.sh'
set -uo pipefail
cd "$(dirname "$0")/../.."
L=llmdet_vietnamese_food/work_dirs
exec python scripts/vifood54/gpu_polite.py --name q0112b -- \
  "cd llmdet_vietnamese_food && B=\$(ls work_dirs/vifood54_b1_od_en_lr/best_coco_bbox_mAP_iter_*.pth | head -1) && python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py \$B --work-dir work_dirs/vifood54_en_test_b1_lr --out work_dirs/vifood54_en_test_b1_lr/preds.pkl >> work_dirs/b1_lr_test.log 2>&1" \
  "bash scripts/vifood54/eval_b1_lr.sh >> $L/eval_b1_lr.log 2>&1"
