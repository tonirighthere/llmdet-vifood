#!/usr/bin/env bash
# Nền LLMDet, bản TIẾNG ANH:
#   B0-LLMDet-EN: zero-shot LLMDet Swin-T với 54 tên EN (vài phút);  B1-L-EN: công thức B1-EN, khởi tạo từ LLMDet thay MM-GDINO.
# Câu hỏi: trọng số LLMDet (GroundingCap-1M) có tốt hơn MM-GDINO khi fine-tune món Việt bằng prompt tiếng Anh?
#   bash scripts/vifood54/run_llmdet_base_en.sh          # cả B0-LLMDet và B1-L-EN (~2.5-4 h GPU)
#   ONLY_B0=1 bash scripts/vifood54/run_llmdet_base_en.sh  # chỉ zero-shot
# Cần huggingface/llmdet/llmdet_swin_t_det.pth (có trong vifood54_pretrained.zip) hoặc tiny.pth (fushh7/LLMDet) để tự tách.
set -uo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True
W=work_dirs
CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py
PRE=../huggingface/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth
DET=../huggingface/llmdet/llmdet_swin_t_det.pth
best() { ls "$1"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1; }
[ -f "$DET" ] || python ../scripts/vifood54/strip_lmm.py ../huggingface/llmdet/tiny.pth "$DET" || { echo "thiếu checkpoint LLMDet"; exit 1; }
tst() {  # <thư mục> <checkpoint>
  [ -f "$W/$1/preds.pkl" ] || python mmdet_test.py "$CFG" "$2" --work-dir "$W/$1" --out "$W/$1/preds.pkl"
}

tst vifood54_en_test_b0_mmgdino "$PRE"      # mốc zero-shot cùng prompt EN
tst vifood54_en_test_b0_llmdet "$DET"
if [ "${ONLY_B0:-0}" != 1 ]; then
  WD=$W/vifood54_b1_llmdet_en
  [ -f "$WD/iter_16000.pth" ] || python mmdet_train.py "$CFG" --work-dir "$WD" --amp --cfg-options load_from="$DET" \
    $([ "${LEAN_CKPT:-0}" = 1 ] && echo default_hooks.checkpoint.save_optimizer=False) \
    || echo "!! train dừng sớm, dùng checkpoint tốt nhất"
  BEST=$(best "$WD"); [ -n "$BEST" ] || { echo "không có checkpoint B1-L-EN"; exit 1; }
  tst vifood54_en_test_b1_llmdet "$BEST"
fi

cd "$ROOT"
P=llmdet_vietnamese_food/$W
ARGS=()
for x in "B1_EN vifood54_en_test_b1" "B0_MMGDINO_EN vifood54_en_test_b0_mmgdino" "B0_LLMDet_EN vifood54_en_test_b0_llmdet" \
         "B1_L_EN vifood54_en_test_b1_llmdet" "B3b_EN vifood54_en_test_b3b"; do
  set -- $x
  [ -f "$P/$2/preds.pkl" ] && ARGS+=(--pred "$1=$P/$2/preds.pkl")
done
BL=(); [ -f "$P/vifood54_en_test_b1/preds.pkl" ] && BL=(--baseline B1_EN)
python scripts/vifood54/analyze_eval.py --gt grounding_data/vifood54/annotations_en/instances_test.json \
  "${ARGS[@]}" ${BL[@]+"${BL[@]}"} --bootstrap "${BOOT:-300}" --out grounding_data/vifood54/EVAL_LLMDET_BASE_EN.md
echo "XONG: EVAL_LLMDET_BASE_EN.md — so B1_L_EN với B1_EN ở bảng 'So ghép cặp'"
