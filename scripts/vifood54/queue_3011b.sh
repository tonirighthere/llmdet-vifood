#!/usr/bin/env bash
# Hàng đợi GPU tối 30/11: 2 run OV kiểm tra với learning rate đúng (PLAN_GAP mục 3; B1-EN-lr đã cắt), rồi bảng OV.
#   tmux new-window -t =training -n polite4 -c /mnt/atin_t2/tuan/SoPSoP 'bash scripts/vifood54/queue_3011b.sh'
set -uo pipefail
cd "$(dirname "$0")/../.."
L=llmdet_vietnamese_food/work_dirs
W=llmdet_vietnamese_food/work_dirs
G=grounding_data/vifood54
PREDS="--pred OV_S1_EN=$W/vifood54_ov_en_test_s1/preds.pkl --pred OV_S1P_EN=$W/vifood54_ov_en_test_s1p/preds.pkl --pred OV_S1P_s2_EN=$W/vifood54_ov_en_test_s1p_s2/preds.pkl --pred OV_S1_EN_lr=$W/vifood54_ov_en_test_s1_lr/preds.pkl --pred OV_S1P_EN_lr=$W/vifood54_ov_en_test_s1p_lr/preds.pkl --pred B3b_EN_lr*=$W/vifood54_en_test_b3b_lrfix/preds.pkl"
EV="python scripts/vifood54/eval_ov.py --gt $G/annotations_en/instances_test.json --ov $G/annotations_ov_en/ov_classes.json $PREDS"
exec python scripts/vifood54/gpu_polite.py --name q3011b -- \
  "bash scripts/vifood54/run_ov_lr.sh s1p >> $L/ov_s1p_lr.log 2>&1" \
  "bash scripts/vifood54/run_ov_lr.sh s1 >> $L/ov_s1_lr.log 2>&1" \
  "$EV --bootstrap 0 --baseline OV_S1_EN_lr --out $G/ov_night/EVAL_OV_EN_lr.md >> $G/ov_night/eval_ov_lr.log 2>&1" \
  "$EV --bootstrap 300 --baseline OV_S1_EN_lr --out $G/ov_night/EVAL_OV_EN_lr_vs_OV_S1_EN_lr.md >> $G/ov_night/eval_ov_lr.log 2>&1"
