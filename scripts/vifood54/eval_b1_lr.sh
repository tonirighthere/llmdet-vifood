#!/usr/bin/env bash
# Đánh giá B1-EN-lr sau khi train (queue_0112.sh). Ba phần:
#   1. Grounding câu (GPU, ~18 phút): chỉ B1-EN-lr; B1-EN (EVAL_GROUNDING_EN.md) và B3b-EN-lr (EVAL_GROUNDING_EN_B5V2BFLLR.md)
#      đã chấm cùng script, cùng file câu.
#   2. OV: B1-EN-lr* làm trần cho OV-S1P-EN-lr (cùng công thức train, có box novel).
#   3. Tập đóng: so ghép cặp mọi mô hình với B1-EN-lr (bootstrap 1000, nhiều tiến trình).
# Phần 2 và 3 chỉ dùng CPU, chạy song song.
#   PART=gpu: chỉ phần 1 (chạy qua gpu_polite);  PART=cpu: chỉ phần 2 và 3 (không cần GPU);  mặc định: cả ba.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
W=llmdet_vietnamese_food/work_dirs
G=grounding_data/vifood54
A=$G/annotations_en
B1LR=$(ls "$W"/vifood54_b1_od_en_lr/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1)
[ -n "$B1LR" ] && [ -f "$W/vifood54_en_test_b1_lr/preds.pkl" ] || { echo "!! chưa có B1-EN-lr"; exit 1; }

# 1. grounding (GPU)
GMD=$G/EVAL_GROUNDING_EN_B1LR.md
PART=${PART:-all}
if [ "$PART" != cpu ] && [ ! -f "$GMD" ]; then
  (cd llmdet_vietnamese_food && PYTHONPATH=. python ../scripts/vifood54/eval_grounding.py --lang en \
    --config configs/grounding_dino_swin_t_vifood54_b1_od_en.py --ann "../$A/test_vg_cap.jsonl" \
    --model B1_EN_lr="${B1LR#llmdet_vietnamese_food/}" \
    --out "../$GMD") || echo "!! grounding lỗi, vẫn chạy tiếp phần CPU"
fi

[ "$PART" = gpu ] && { echo "XONG grounding B1-EN-lr: $GMD"; exit 0; }

# 2. OV (CPU, đơn luồng)
# bảng điểm (không bootstrap) cho tập đóng, có ngay
python scripts/vifood54/analyze_eval.py --gt "$A/instances_test.json" \
  --pred B1_EN_lr=$W/vifood54_en_test_b1_lr/preds.pkl --pred B3b_EN_lr=$W/vifood54_en_test_b3b_lrfix/preds.pkl \
  --bootstrap 0 --out "$G/EVAL_EN_B1LR.md" > "$W/eval_b1lr_point.log" 2>&1 &
OVP="--pred OV_S1_EN_lr=$W/vifood54_ov_en_test_s1_lr/preds.pkl --pred OV_S1P_EN_lr=$W/vifood54_ov_en_test_s1p_lr/preds.pkl"
OVP="$OVP --pred B1_EN_lr*=$W/vifood54_en_test_b1_lr/preds.pkl --pred B3b_EN_lr*=$W/vifood54_en_test_b3b_lrfix/preds.pkl"
EV="python scripts/vifood54/eval_ov.py --gt $A/instances_test.json --ov $G/annotations_ov_en/ov_classes.json $OVP"
$EV --bootstrap 0 --baseline OV_S1P_EN_lr --out $G/ov_night/EVAL_OV_EN_lr_b1.md
$EV --bootstrap 300 --baseline OV_S1P_EN_lr --out $G/ov_night/EVAL_OV_EN_lr_vs_OV_S1P_EN_lr.md \
  > $G/ov_night/eval_ov_lr_b1.log 2>&1 &

# 3. tập đóng (CPU, nhiều tiến trình)
ARGS=()
for x in "B1_EN vifood54_en_test_b1" "B3b_EN vifood54_en_test_b3b" "B1_EN_lr vifood54_en_test_b1_lr" \
         "B3b_EN_lr vifood54_en_test_b3b_lrfix" "B3b_EN_lr_last vifood54_en_test_b3b_lrfix_last" \
         "B5b_fl_lr_best vifood54_en_test_b5v2bfllr_best" "B5b_fl_lr_last vifood54_en_test_b5v2bfllr_last"; do
  set -- $x; [ -f "$W/$2/preds.pkl" ] && ARGS+=(--pred "$1=$W/$2/preds.pkl")
done
python scripts/vifood54/analyze_eval.py --gt "$A/instances_test.json" "${ARGS[@]}" --baseline B1_EN_lr \
  --bootstrap "${BOOT:-1000}" --workers "${WORKERS:-8}" --out "$G/EVAL_LLM_RETEST_EN_vs_B1_EN_lr.md" \
  > "$W/boot_par_B1_EN_lr.log" 2>&1
wait
echo "XONG eval B1-EN-lr: $GMD, ov_night/EVAL_OV_EN_lr_b1.md, ov_night/EVAL_OV_EN_lr_vs_OV_S1P_EN_lr.md, EVAL_LLM_RETEST_EN_vs_B1_EN_lr.md"
