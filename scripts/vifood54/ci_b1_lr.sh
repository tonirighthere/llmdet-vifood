#!/usr/bin/env bash
# CI cho B1-EN-lr, chỉ các mô hình báo cáo cần (nhanh hơn eval_b1_lr.sh phần 2-3):
#   tập đóng: B1-EN, B3b-EN-lr so với mốc B1-EN-lr (bootstrap 1000, nhiều tiến trình);
#   OV: OV-S1P-EN-lr so với trần B1-EN-lr* (bootstrap 300).
set -uo pipefail
cd "$(dirname "$0")/../.."
W=llmdet_vietnamese_food/work_dirs; G=grounding_data/vifood54; A=$G/annotations_en
python scripts/vifood54/eval_ov.py --gt $A/instances_test.json --ov $G/annotations_ov_en/ov_classes.json \
  --pred OV_S1P_EN_lr=$W/vifood54_ov_en_test_s1p_lr/preds.pkl --pred "B1_EN_lr*=$W/vifood54_en_test_b1_lr/preds.pkl" \
  --bootstrap 300 --baseline OV_S1P_EN_lr --out $G/ov_night/EVAL_OV_EN_lr_vs_OV_S1P_EN_lr.md > $G/ov_night/eval_ov_lr_b1.log 2>&1 &
python scripts/vifood54/analyze_eval.py --gt $A/instances_test.json \
  --pred B1_EN=$W/vifood54_en_test_b1/preds.pkl --pred B1_EN_lr=$W/vifood54_en_test_b1_lr/preds.pkl \
  --pred B3b_EN_lr=$W/vifood54_en_test_b3b_lrfix/preds.pkl \
  --baseline B1_EN_lr --bootstrap 1000 --workers 8 --out $G/EVAL_LLM_RETEST_EN_vs_B1_EN_lr.md > $W/boot_par_B1_EN_lr.log 2>&1
wait
echo XONG_CI_B1LR
