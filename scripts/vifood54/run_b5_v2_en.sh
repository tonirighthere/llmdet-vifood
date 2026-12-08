#!/usr/bin/env bash
# B5-EN v2: bước 1 căn chỉnh connector/LoRA (detector đứng yên, 2000 iter) -> bước 2 đúng lịch B3b-EN (batch 2, 8000 iter)
# -> đánh giá CẢ checkpoint tốt nhất (L2 R@1 grounding trên val) và checkpoint cuối: mAP test (+ AP theo tần suất lớp, bootstrap CI) và
# grounding câu, đặt cạnh B1-EN / B3b-EN / B5-EN lần 1. Chạy lại được: bước nào đã có kết quả thì bỏ qua.
#   tmux new -d -s training 'bash scripts/vifood54/run_b5_v2_en.sh 2>&1 | tee llmdet_vietnamese_food/work_dirs/vifood54_b5_v2_en.log'
#   SMOKE=1 bash scripts/vifood54/run_b5_v2_en.sh   # 40 iter mỗi bước: kiểm tra VRAM batch 2 và loss LLM, không đánh giá
#   bash scripts/vifood54/run_b5_v2_en.sh b         # B5b: caption v2 (caption_v2.py -> attach --suffix _lmm_v2); mặc định 'a' = caption hiện tại
# Biến thể kiểm tra lại nhánh LLM (28/11, xem sessions/PLAN_LLM_RETEST.md), kết hợp tự do:
#   ALIGN_FREEZE_LORA=1  khóa LoRA ở bước căn chỉnh (đúng Step 1 của paper: chỉ connector/cross-attn học)
#   LR_FIX=1             tắt auto_scale_lr ở cả 2 bước -> lr hiệu dụng = lr danh nghĩa (cao hơn ~8 lần so với B5b)
#   LEAN_CKPT=1          checkpoint không lưu optimizer, bước 2 giữ 5 file (cần ~16 GB trống thay vì ~30 GB)
#   SEED=<n>             đổi seed bước 2 (bước căn chỉnh dùng chung giữa các seed)
#   vd: ALIGN_FREEZE_LORA=1 LR_FIX=1 bash scripts/vifood54/run_b5_v2_en.sh b   -> B5b_fl_lr, so với đối chứng B3b_EN_lr
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096  # CIFS: "Too many open files"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
A=$ROOT/grounding_data/vifood54/annotations_en
cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True
W=work_dirs
TEST_CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py   # detector thuần, 54 lớp EN
ALIGN_CFG=configs/grounding_dino_swin_t_vifood54_b5_align_en.py
VARIANT=${1:-a}
case "$VARIANT" in
  a) B5_CFG=configs/grounding_dino_swin_t_vifood54_b5_lmm_en_v2.py;  S2=$W/vifood54_b5_lmm_en_v2;  LMM=train_vg_cap_rfs_lmm.jsonl ;;
  b) B5_CFG=configs/grounding_dino_swin_t_vifood54_b5_lmm_en_v2b.py; S2=$W/vifood54_b5_lmm_en_v2b; LMM=train_vg_cap_rfs_lmm_v2.jsonl ;;
  *) echo "biến thể không hợp lệ: $VARIANT (a | b)"; exit 1 ;;
esac
TAG=B5${VARIANT}
S1=$W/vifood54_b5_align_en   # bước căn chỉnh dùng chung cho a và b (caption hiện tại)
best() { ls "$1"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1; }
SUF=$([ "$VARIANT" = a ] && echo "" || echo "b")
BASE_SUF=$SUF
AO=(); XO=()   # cfg-options thêm cho bước căn chỉnh (AO) và bước 2 (XO)
if [ -n "${ALIGN_FREEZE_LORA:-}" ]; then S1=${S1}_frozenlora; S2=${S2}_frozenlora; TAG=${TAG}_fl; SUF=${SUF}fl; AO+=(model.freeze_lora=True); fi
if [ -n "${LR_FIX:-}" ]; then
  S1=${S1}_lrfix; S2=${S2}_lrfix; TAG=${TAG}_lr; SUF=${SUF}lr
  AO+=(auto_scale_lr.enable=False); XO+=(auto_scale_lr.enable=False)
fi
if [ "${LEAN_CKPT:-0}" = 1 ]; then   # ổ đầy: checkpoint có Qwen ~2,3 GB/file khi bỏ optimizer; giữ 5 file (iter 4000-8000)
  AO+=(default_hooks.checkpoint.save_optimizer=False)
  XO+=(default_hooks.checkpoint.save_optimizer=False default_hooks.checkpoint.max_keep_ckpts=5)
fi
if [ -n "${SEED:-}" ]; then S2=${S2}_s$SEED; TAG=${TAG}_s$SEED; SUF=${SUF}s$SEED; XO+=(randomness.seed=$SEED); fi
AOPT=(); [ ${#AO[@]} -gt 0 ] && AOPT=(--cfg-options "${AO[@]}")
echo "run: TAG=$TAG  S1=$S1  S2=$S2  align-opts=[${AO[*]-}]  step2-opts=[${XO[*]-}]"

[ -f "$A/train_vg_cap_rfs_lmm.jsonl" ] || { echo "thiếu *_lmm.jsonl -> python scripts/vifood54/captions/build_lmm_en.py"; exit 1; }
[ -f "$A/$LMM" ] || { echo "thiếu $LMM -> VIFOOD_LANG=en python scripts/vifood54/captions/vlm_captions.py attach --suffix _lmm_v2"; exit 1; }

if [ "${SMOKE:-0}" = 1 ]; then
  O=(train_cfg.max_iters=40 train_cfg.val_interval=40 default_hooks.logger.interval=5 default_hooks.checkpoint.interval=40)
  python mmdet_train.py "$ALIGN_CFG" --work-dir "${S1}_smoke" --amp --cfg-options "${O[@]}" ${AO[@]+"${AO[@]}"}
  python mmdet_train.py "$B5_CFG" --work-dir "${S2}_smoke" --amp --cfg-options "${O[@]}" load_from="${S1}_smoke/iter_40.pth" \
    ${XO[@]+"${XO[@]}"}
  echo "SMOKE xong: xem memory và loss_lmm_image / d1.loss_lmm_region trong log của ${S1}_smoke, ${S2}_smoke"; exit 0
fi

# ── bước 1: căn chỉnh (detector không đổi) ──
[ -f "$S1/iter_2000.pth" ] || python mmdet_train.py "$ALIGN_CFG" --work-dir "$S1" --amp ${AOPT[@]+"${AOPT[@]}"}
# ── bước 2: train chung grounding + 2 loss LLM ──
# load_from truyền tường minh: config ghi cứng work_dirs/vifood54_b5_align_en, sai khi S1 là biến thể (_frozenlora/_lrfix)
[ -f "$S2/iter_8000.pth" ] || python mmdet_train.py "$B5_CFG" --work-dir "$S2" --amp \
  --cfg-options load_from="$S1/iter_2000.pth" ${XO[@]+"${XO[@]}"} \
  || echo "!! bước 2 dừng sớm, dùng checkpoint đã lưu"
# ── chọn checkpoint theo L2 R@1 grounding trên VAL (như run_b5ft_en.sh): mAP val không phản ánh grounding câu ──
VMODELS=()
for it in 4000 5000 6000 7000 8000; do   # trước 4000 chưa đáng chọn
  src=$S2/iter_$it.pth; dst=$S2/det_iter_$it.pth
  [ -f "$src" ] || continue
  [ -f "$dst" ] || python ../scripts/vifood54/strip_lmm.py "$src" "$dst"
  VMODELS+=(--model "${TAG}_it$it=$dst")
done
[ ${#VMODELS[@]} -gt 0 ] || { echo "không có checkpoint bước 2"; exit 1; }
VAL_MD=../grounding_data/vifood54/EVAL_GROUNDING_EN_VAL_B5V2${SUF^^}.md
[ -f "$VAL_MD" ] || PYTHONPATH=. python ../scripts/vifood54/eval_grounding.py --lang en --config "$TEST_CFG" \
  --ann "$A/val_vg_cap.jsonl" "${VMODELS[@]}" --out "$VAL_MD"
BEST_IT=$(python - "$VAL_MD" "$TAG" <<'PYEOF'
import re, sys
best = None
for line in open(sys.argv[1], encoding='utf-8'):
    m = re.match(r'\| %s_it(\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|' % re.escape(sys.argv[2]), line)
    if m and (best is None or float(m.group(4)) > best[1]):   # cột thứ 3 = L2 R@1
        best = (int(m.group(1)), float(m.group(4)))
print(best[0])
PYEOF
)
BEST=$S2/iter_$BEST_IT.pth
LAST=$(ls -t "$S2"/iter_*.pth | head -1)
echo "best (L2 R@1 val, iter $BEST_IT) = $BEST ; last = $LAST"

MODELS=(--model B3b_EN="$(best $W/vifood54_b3b_ft_en)")
CTL=$W/vifood54_b3b_ft_en_lrfix   # đối chứng không LLM cùng lr (run_llm_retest_en.sh ctl)
[ -n "$(best $CTL)" ] && MODELS+=(--model B3b_EN_lr="$(best $CTL)")
[ -f $W/vifood54_b5_lmm_en/best_det.pth ] && MODELS+=(--model B5_EN_v1=$W/vifood54_b5_lmm_en/best_det.pth)
PREDS=(--pred B1_EN=llmdet_vietnamese_food/$W/vifood54_en_test_b1/preds.pkl
       --pred B3b_EN=llmdet_vietnamese_food/$W/vifood54_en_test_b3b/preds.pkl)
[ -f $W/vifood54_en_test_b5/preds.pkl ] && PREDS+=(--pred B5_EN_v1=llmdet_vietnamese_food/$W/vifood54_en_test_b5/preds.pkl)
if [ "$VARIANT" = b ]; then  # đặt B5a cạnh B5b nếu đã chạy
  for k in best last; do
    [ -f $W/vifood54_b5_lmm_en_v2/${k}_det.pth ] && MODELS+=(--model B5a_$k=$W/vifood54_b5_lmm_en_v2/${k}_det.pth) || true
    [ -f $W/vifood54_en_test_b5v2_$k/preds.pkl ] && PREDS+=(--pred B5a_$k=llmdet_vietnamese_food/$W/vifood54_en_test_b5v2_$k/preds.pkl) || true
  done
fi
if [ "$SUF" != "$BASE_SUF" ]; then  # đặt bản gốc (B5a/B5b) cạnh biến thể
  [ -f $W/vifood54_en_test_b5v2${BASE_SUF}_best/preds.pkl ] && PREDS+=(--pred B5${VARIANT}_best=llmdet_vietnamese_food/$W/vifood54_en_test_b5v2${BASE_SUF}_best/preds.pkl) || true
fi
BASELINE=B3b_EN
if [ -f $W/vifood54_en_test_b3b_lrfix/preds.pkl ]; then
  PREDS+=(--pred B3b_EN_lr=llmdet_vietnamese_food/$W/vifood54_en_test_b3b_lrfix/preds.pkl)
  [ -n "${LR_FIX:-}" ] && BASELINE=B3b_EN_lr   # biến thể lr đúng so với đối chứng cùng lr
fi
for x in "best $BEST" "last $LAST"; do
  set -- $x
  DET=$S2/${1}_det.pth
  OUT=$W/vifood54_en_test_b5v2${SUF}_$1
  [ -f "$DET" ] || python ../scripts/vifood54/strip_lmm.py "$2" "$DET"
  [ -f "$OUT/preds.pkl" ] || python mmdet_test.py "$TEST_CFG" "$DET" --work-dir "$OUT" --out "$OUT/preds.pkl"
  MODELS+=(--model ${TAG}_$1="$DET")
  PREDS+=(--pred ${TAG}_$1=llmdet_vietnamese_food/$OUT/preds.pkl)
done

PYTHONPATH=. python ../scripts/vifood54/eval_grounding.py --lang en --config "$TEST_CFG" --ann "$A/test_vg_cap.jsonl" \
  "${MODELS[@]}" --out ../grounding_data/vifood54/EVAL_GROUNDING_EN_B5V2${SUF^^}.md

cd "$ROOT"
python scripts/vifood54/analyze_eval.py --gt "$A/instances_test.json" "${PREDS[@]}" \
  --baseline "$BASELINE" --out grounding_data/vifood54/EVAL_EN_B5V2${SUF^^}.md --bootstrap "${BOOTSTRAP:-300}"
echo "XONG: EVAL_EN_B5V2${SUF^^}.md (mAP + CI + so ghép cặp với $BASELINE + AP theo tần suất lớp), EVAL_GROUNDING_EN_B5V2${SUF^^}.md"
