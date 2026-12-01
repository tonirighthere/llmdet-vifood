#!/usr/bin/env bash
# Hàng đợi GPU 30/11: chạy lại OV-S1P-EN seed 2 (lần trước chết ở iter 7000 vì CIFS "Host is down" lúc 02:21,
# preds từ iter 6000 đã đổi tên thành vifood54_ov_en_test_s1p_s2_HONG_iter6000). Train tiếp từ iter_6000.pth.
# q2911 lúc này chỉ còn bootstrap trên CPU nên không tranh GPU.
#   tmux new-window -t =training -n polite3 -c /mnt/atin_t2/tuan/SoPSoP 'bash scripts/vifood54/queue_3011.sh'
set -uo pipefail
cd "$(dirname "$0")/../.."
L=llmdet_vietnamese_food/work_dirs
W=llmdet_vietnamese_food/work_dirs
G=grounding_data/vifood54
exec python scripts/vifood54/gpu_polite.py --name q3011 -- \
  "bash scripts/vifood54/run_ov_s1p_seed.sh 2 >> $L/ov_s1p_s2.log 2>&1" \
  "python scripts/vifood54/eval_ov.py --gt $G/annotations_en/instances_test.json --ov $G/annotations_ov_en/ov_classes.json --bootstrap 0 --baseline OV_S1P_EN --pred OV_S1_EN=$W/vifood54_ov_en_test_s1/preds.pkl --pred OV_S1P_EN=$W/vifood54_ov_en_test_s1p/preds.pkl --pred OV_S1P_s2_EN=$W/vifood54_ov_en_test_s1p_s2/preds.pkl --pred OV_S1P_goc_EN=$W/vifood54_ov_en_test_s1p_goc/preds.pkl --pred B3b_EN*=$W/vifood54_en_test_b3b/preds.pkl --out $G/ov_night/EVAL_OV_EN_s2.md >> $G/ov_night/eval_ov_s2.log 2>&1"
