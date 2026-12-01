#!/usr/bin/env bash
# Bảng OV có bootstrap ghép cặp (CPU) cho các biến thể đã có preds: mốc OV-S1-EN và mốc OV-S1P-EN.
# Chỉ đưa vào mô hình đã có preds.pkl -> chạy lại được khi có thêm biến thể.
#   BOOT=300 bash scripts/vifood54/eval_ov_night.sh
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
P=llmdet_vietnamese_food/work_dirs
ARGS=()
for x in "OV_S1_EN vifood54_ov_en_test_s1" "OV_W_EN vifood54_ov_en_test_w" "OV_S1P_EN vifood54_ov_en_test_s1p" \
         "OV_S1P_s2_EN vifood54_ov_en_test_s1p_s2" "OV_S1P_goc_EN vifood54_ov_en_test_s1p_goc" \
         "OV_S1P_r2_EN vifood54_ov_en_test_s1p_r2" "B1_EN* vifood54_en_test_b1" "B3b_EN* vifood54_en_test_b3b"; do
  set -- $x
  [ -f "$P/$2/preds.pkl" ] && ARGS+=(--pred "$1=$P/$2/preds.pkl")
done
for bl in OV_S1_EN OV_S1P_EN; do
  python scripts/vifood54/eval_ov.py --gt grounding_data/vifood54/annotations_en/instances_test.json \
    --ov grounding_data/vifood54/annotations_ov_en/ov_classes.json "${ARGS[@]}" --bootstrap "${BOOT:-300}" \
    --baseline "$bl" --out "grounding_data/vifood54/ov_night/EVAL_OV_EN_vs_${bl}.md" \
    && echo "-> grounding_data/vifood54/ov_night/EVAL_OV_EN_vs_${bl}.md"
done
