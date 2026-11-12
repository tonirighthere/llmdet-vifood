#!/usr/bin/env bash
# B5ft-EN: train (fine-tune từ B3b-EN + loss LMM đã sửa) -> bỏ LMM khỏi các checkpoint -> grounding trên VAL ->
# chọn checkpoint có L2 R@1 val cao nhất -> test mAP + grounding test. Chạy lại được: bước đã có kết quả thì bỏ qua.
#   tmux new -d -s training 'bash scripts/vifood54/run_b5ft_en.sh 2>&1 | tee llmdet_vietnamese_food/work_dirs/vifood54_en_b5ft_pipeline.log'
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096  # CIFS: "Too many open files"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
A=$ROOT/grounding_data/vifood54/annotations_en
OUT=$ROOT/grounding_data/vifood54
cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True

CFG=configs/grounding_dino_swin_t_vifood54_b5ft_lmm_en.py
TEST_CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py   # detector thuần, 54 lớp EN
WD=work_dirs/vifood54_b5ft_lmm_en
TEST_OUT=work_dirs/vifood54_en_test_b5ft
EVAL_ITERS=(4000 5000 6000 7000 8000)   # trước 4000 (1000 bước cập nhật) chưa đáng chọn

# 1. train
[ -f "$WD/iter_8000.pth" ] || python mmdet_train.py "$CFG" --work-dir "$WD" --amp \
  || echo "!! B5ft-EN: train dừng sớm, đánh giá các checkpoint đã có" >&2

# 2. bỏ LMM khỏi từng checkpoint
MODELS=()
for it in "${EVAL_ITERS[@]}"; do
  src=$WD/iter_$it.pth; dst=$WD/det_iter_$it.pth
  [ -f "$src" ] || [ -f "$dst" ] || continue
  [ -f "$dst" ] || python ../scripts/vifood54/strip_lmm.py "$src" "$dst"
  MODELS+=(--model "B5ft_EN_it$it=$dst")
done
[ ${#MODELS[@]} -gt 0 ] || { echo "!! không có checkpoint để đánh giá" >&2; exit 1; }

# 3. grounding trên VAL -> chọn checkpoint
VAL_MD=$OUT/EVAL_GROUNDING_EN_VAL_B5FT.md
[ -f "$VAL_MD" ] || PYTHONPATH=. python ../scripts/vifood54/eval_grounding.py --lang en --config "$TEST_CFG" \
  --ann "$A/val_vg_cap.jsonl" "${MODELS[@]}" --out "$VAL_MD"
BEST_IT=$(python - "$VAL_MD" <<'EOF'
import re, sys
best = None
for line in open(sys.argv[1], encoding='utf-8'):
    m = re.match(r'\| B5ft_EN_it(\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|', line)
    if m:
        it, l2 = int(m.group(1)), float(m.group(4))   # cột thứ 3 = L2 R@1
        if best is None or l2 > best[1]:
            best = (it, l2)
print(best[0])
EOF
)
BEST=$WD/det_iter_$BEST_IT.pth
echo "== chọn theo L2 R@1 val: iter $BEST_IT ($BEST)"
cp "$BEST" "$WD/best_det.pth"

# 4. test mAP + grounding test của checkpoint được chọn
[ -f "$TEST_OUT/preds.pkl" ] || python mmdet_test.py "$TEST_CFG" "$WD/best_det.pth" \
  --work-dir "$TEST_OUT" --out "$TEST_OUT/preds.pkl"
PYTHONPATH=. python ../scripts/vifood54/eval_grounding.py --lang en --config "$TEST_CFG" --ann "$A/test_vg_cap.jsonl" \
  --model "B5ft_EN_it$BEST_IT=$WD/best_det.pth" --out "$OUT/EVAL_GROUNDING_EN_B5FT.md"

cd "$ROOT"
python scripts/vifood54/analyze_eval.py --gt "$A/instances_test.json" \
  --pred B3b_EN=llmdet_vietnamese_food/work_dirs/vifood54_en_test_b3b/preds.pkl \
  --pred B5_EN_it16000=llmdet_vietnamese_food/work_dirs/vifood54_en_test_b5_last/preds.pkl \
  --pred "B5ft_EN_it$BEST_IT=llmdet_vietnamese_food/$TEST_OUT/preds.pkl" \
  --out grounding_data/vifood54/EVAL_EN_B5FT.md --bootstrap 0
echo "XONG B5ft-EN: chọn iter $BEST_IT; EVAL_GROUNDING_EN_VAL_B5FT.md, EVAL_GROUNDING_EN_B5FT.md, EVAL_EN_B5FT.md"
