#!/usr/bin/env bash
# Open-vocabulary TIẾNG ANH trên ViFood-54 (46 base / 8 novel), test đủ 54 tên EN -> AP_base / AP_novel (EVAL_OV_EN.md).
#   bash scripts/vifood54/run_ov_en.sh s1          # mốc OV-S1-EN (~4 h GPU), khởi tạo MM-GDINO
#   bash scripts/vifood54/run_ov_en.sh pseudo      # OV-S1P-EN: pseudo-box cho lớp novel (cần OV-S1-EN), ~4 h GPU
#   bash scripts/vifood54/run_ov_en.sh s1l         # OV-S1-L-EN: như s1 nhưng khởi tạo từ checkpoint LLMDet (~4 h GPU)
#   bash scripts/vifood54/run_ov_en.sh b0l         # B0-LLMDet zero-shot (vài phút)
#   bash scripts/vifood54/run_ov_en.sh w           # OV-W-EN (caption có tên novel qua LLM; cần S1 + *_lmm.jsonl)
#   bash scripts/vifood54/run_ov_en.sh nonovel     # ablation của w
#   bash scripts/vifood54/run_ov_en.sh eval        # chỉ gộp bảng từ các preds đã có
# Biến môi trường:
#   BOOT=300               số mẫu bootstrap ghép cặp AP_novel so với OV_S1_EN (0 = bỏ, CPU ~10-20 phút)
#   ALIGN_FREEZE_LORA=1    bước căn chỉnh của w/nonovel khóa cả LoRA (đúng Step 1 của paper)
#   WEAK_FOLDER=1          pseudo: dùng thêm ảnh ngoài annotations_ov_en/weak/weak_folder.jsonl (build_weak_set.py folder)
#   PSEUDO_ARGS="--siglip --drop-unlabeled"   pseudo: cờ cho make_pseudo_boxes.py (SigLIP xác nhận box, bỏ ảnh thiếu pseudo)
#   SMOKE=1                pseudo/s1l: train 40 iter để kiểm tra, không đánh giá
#   PTAG=<tên>             pseudo: tách biến thể ra thư mục riêng (vifood54_ov_s1p_<tên>_od_en, test s1p_<tên>,
#                          PSEUDO_REPORT_<tên>.md, bản sao dữ liệu pseudo ở annotations_ov_en/pseudo_<tên>/).
#                          KHÔNG đặt PTAG = chạy lại đúng OV-S1P-EN cũ (đã có iter_16000 thì bỏ qua train).
#   PROPOSER=<ckpt>        pseudo: detector khoanh ứng viên (mặc định OV-S1-EN tốt nhất); vòng 2 = checkpoint OV-S1P-EN
#   PSEUDO_ONLY=1          pseudo: dừng sau khi sinh pseudo-box + báo cáo P/R (không train) — dùng cho cổng chất lượng
#   SEED=<n>               đổi seed khi train (thêm randomness.seed)
#   LEAN_CKPT=1            checkpoint không lưu optimizer (nhẹ hơn ~2 lần; mất khả năng --resume đúng trạng thái Adam)
#   vd A (28/11):  PTAG=goc bash scripts/vifood54/run_ov_en.sh pseudo                       # bản gốc, không C1-C3
#   vd D2 (30/11): PTAG=r2 PROPOSER=work_dirs/vifood54_ov_s1p_od_en/best_coco_bbox_mAP_iter_16000.pth \
#                  PSEUDO_ARGS="--siglip --drop-unlabeled" bash scripts/vifood54/run_ov_en.sh pseudo
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096
MODE=${1:?s1 | pseudo | s1l | b0l | w | nonovel | eval}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OV=$ROOT/grounding_data/vifood54/annotations_ov_en
EN=$ROOT/grounding_data/vifood54/annotations_en
WK=$OV/weak
cd "$ROOT"
[ -f "$OV/train_od_rfs.jsonl" ] || python scripts/vifood54/make_ov_split.py --en
cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True
W=work_dirs
TEST_CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py   # detector thuần, prompt 54 tên EN
S1_CFG=configs/grounding_dino_swin_t_vifood54_ov_s1_od_en.py
PRE=../huggingface/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth
LDET=../huggingface/llmdet/llmdet_swin_t_det.pth                 # LLMDet Swin-T đã bỏ LLM (strip_lmm.py)
best() { ls "$1"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1; }
test_ckpt() {  # <tên> <checkpoint detector>
  local out=$W/vifood54_ov_en_test_$1
  [ -f "$out/preds.pkl" ] || python mmdet_test.py "$TEST_CFG" "$2" --work-dir "$out" --out "$out/preds.pkl"
}
weak_preds() {  # <tag> <checkpoint> [hậu tố thư mục]: detector chạy trên ảnh weak (prompt 54 tên), chỉ xuất preds
  local ann=../grounding_data/vifood54/annotations_ov_en/weak/instances_weak_$1.json out=$W/vifood54_ov_weak_preds_$1${3:-}
  [ -f "$out/preds.pkl" ] || python mmdet_test.py "$TEST_CFG" "$2" --work-dir "$out" --out "$out/preds.pkl" \
    --cfg-options test_dataloader.dataset.ann_file="$ann" test_evaluator.ann_file="$ann" \
    test_evaluator.format_only=True test_evaluator.outfile_prefix="$out/fmt"
}
train() {  # <config> <work_dir> [cfg-options...]
  local cfg=$1 wd=$2; shift 2
  if [ "${SMOKE:-0}" = 1 ]; then
    python mmdet_train.py "$cfg" --work-dir "${wd}_smoke" --amp --cfg-options train_cfg.max_iters=40 \
      train_cfg.val_interval=40 default_hooks.logger.interval=5 default_hooks.checkpoint.interval=40 "$@"
    echo "SMOKE xong: ${wd}_smoke"; exit 0
  fi
  local extra=("$@"); [ -n "${SEED:-}" ] && extra+=(randomness.seed="$SEED")
  [ "${LEAN_CKPT:-0}" = 1 ] && extra+=(default_hooks.checkpoint.save_optimizer=False)   # checkpoint không kèm optimizer (ổ đầy)
  local opts=(); [ ${#extra[@]} -gt 0 ] && opts=(--cfg-options "${extra[@]}")
  [ -f "$wd/iter_16000.pth" ] || python mmdet_train.py "$cfg" --work-dir "$wd" --amp ${opts[@]+"${opts[@]}"} \
    || echo "!! $wd dừng sớm, dùng checkpoint tốt nhất"
}

S1=$W/vifood54_ov_s1_od_en
case "$MODE" in
s1)
  train "$S1_CFG" "$S1"
  test_ckpt b0 "$PRE"
  test_ckpt s1 "$(best "$S1")" ;;
b0l)
  [ -f "$LDET" ] || python ../scripts/vifood54/strip_lmm.py ../huggingface/llmdet/tiny.pth "$LDET"
  test_ckpt b0l "$LDET" ;;
s1l)
  [ -f "$LDET" ] || python ../scripts/vifood54/strip_lmm.py ../huggingface/llmdet/tiny.pth "$LDET"
  SL=$W/vifood54_ov_s1_llmdet_en
  train "$S1_CFG" "$SL" load_from="$LDET"
  test_ckpt s1l "$(best "$SL")" ;;
pseudo)
  B1=${PROPOSER:-$(best "$S1")}; [ -n "$B1" ] && [ -f "$B1" ] || { echo "không có detector đề xuất: ${B1:-OV-S1-EN}"; exit 1; }
  PS=${PTAG:+_$PTAG}   # hậu tố biến thể
  [ -n "${PROPOSER:-}" ] && [ -z "${PTAG:-}" ] && { echo "PROPOSER cần đi kèm PTAG (tránh ghi đè preds vòng 1)"; exit 1; }
  echo "pseudo: PTAG=${PTAG:-<không>} PROPOSER=$B1 PSEUDO_ARGS='${PSEUDO_ARGS:-}'"
  # 1) ảnh train có lớp novel -> chỉ giữ nhãn mức ảnh + box base (CPU)
  [ -f "$WK/weak_novel.jsonl" ] || python ../scripts/vifood54/weak/build_weak_set.py novel
  # 2) OV-S1 (chưa từng học lớp novel) chạy trên các ảnh đó -> box + điểm (GPU, vài phút)
  PSUF=""; [ -n "${PROPOSER:-}" ] && PSUF=$PS   # preds của proposer khác OV-S1 lưu thư mục riêng
  weak_preds novel "$B1" "$PSUF"
  SRC=(--src novel "$WK/weak_novel.jsonl" "$WK/instances_weak_novel.json" "$W/vifood54_ov_weak_preds_novel$PSUF/preds.pkl")
  if [ "${WEAK_FOLDER:-0}" = 1 ]; then
    [ -f "$WK/weak_folder.jsonl" ] || { echo "thiếu $WK/weak_folder.jsonl -> build_weak_set.py folder ..."; exit 1; }
    weak_preds folder "$B1" "$PSUF"
    SRC+=(--src folder "$WK/weak_folder.jsonl" "$WK/instances_weak_folder.json" "$W/vifood54_ov_weak_preds_folder$PSUF/preds.pkl")
  fi
  # 3) chọn pseudo-box, ghép vào dữ liệu OV train, tính lại RFS / class dropout (CPU) + báo cáo chất lượng
  # PSEUDO_ARGS: cờ thêm cho bước chọn pseudo-box, vd "--siglip --drop-unlabeled" (C1-C3)
  # (--oracle chỉ để BÁO CÁO precision/recall; không dùng để chọn tham số — xem sessions/PLAN_0712.md mục rò rỉ giao thức)
  RPT=../grounding_data/vifood54/PSEUDO_REPORT$PS.md
  python ../scripts/vifood54/weak/make_pseudo_boxes.py "${SRC[@]}" --oracle "$WK/weak_novel_oracle.jsonl" --report "$RPT" ${PSEUDO_ARGS:-}
  if [ -n "${PTAG:-}" ]; then   # lưu bản sao dữ liệu đã train (file gốc bị ghi đè ở lần sinh pseudo-box sau)
    mkdir -p "$OV/pseudo_$PTAG"
    cp "$OV"/train_od_pseudo.jsonl "$OV"/train_od_rfs_pseudo.jsonl "$OV"/class_drop_pseudo.json "$OV"/label_map_pseudo.json \
       "$RPT" "$OV/pseudo_$PTAG/"
  fi
  [ "${PSEUDO_ONLY:-0}" = 1 ] && { echo "PSEUDO_ONLY: xong sinh pseudo-box -> $RPT"; exit 0; }
  # 4) train như OV-S1-EN (MM-GDINO, 16k iter) trên dữ liệu có pseudo-box, 5) test
  SP=$W/vifood54_ov_s1p${PS}_od_en
  train configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py "$SP"
  test_ckpt "s1p$PS" "$(best "$SP")" ;;
w|nonovel)
  B1=$(best "$S1"); [ -n "$B1" ] || { echo "chưa có OV-S1-EN: bash scripts/vifood54/run_ov_en.sh s1"; exit 1; }
  if [ "$MODE" = w ]; then SUF=_lmm; CFG=configs/grounding_dino_swin_t_vifood54_ov_s2_lmm_en.py
  else SUF=_lmm_nonovel; CFG=configs/grounding_dino_swin_t_vifood54_ov_s2_lmm_nonovel_en.py; fi
  [ -f "$OV/train_od_rfs$SUF.jsonl" ] || { echo "thiếu $OV/train_od_rfs$SUF.jsonl -> VIFOOD_LANG=en python scripts/vifood54/captions/vlm_captions.py attach --ov $([ "$MODE" = nonovel ] && echo --strip-novel)"; exit 1; }
  AL=$W/vifood54_ov_align_en${ALIGN_FREEZE_LORA:+_frozenlora}; WD=$W/vifood54_ov_s2${SUF}_en${ALIGN_FREEZE_LORA:+_frozenlora}
  # bước căn chỉnh: detector đứng yên (dùng chung cho w và nonovel)
  [ -f "$AL/iter_2000.pth" ] || python mmdet_train.py configs/grounding_dino_swin_t_vifood54_ov_s2_lmm_en.py --work-dir "$AL" --amp \
    --cfg-options load_from="$B1" model.freeze_detector=True ${ALIGN_FREEZE_LORA:+model.freeze_lora=True} \
    train_cfg.max_iters=2000 train_cfg.val_interval=2000 default_hooks.checkpoint.interval=2000
  [ -f "$WD/iter_8000.pth" ] || python mmdet_train.py "$CFG" --work-dir "$WD" --amp --cfg-options load_from="$AL/iter_2000.pth" \
    || echo "!! $WD dừng sớm, dùng checkpoint đã lưu"
  LAST=$(ls -t "$WD"/iter_*.pth | head -1)   # checkpoint cuối: val chỉ có lớp base nên không dùng để chọn cho novel
  [ -f "$WD/last_det.pth" ] || python ../scripts/vifood54/strip_lmm.py "$LAST" "$WD/last_det.pth"
  test_ckpt "$MODE${ALIGN_FREEZE_LORA:+_fl}" "$WD/last_det.pth" ;;
eval) ;;
*) echo "chế độ không hợp lệ: $MODE"; exit 1 ;;
esac

cd "$ROOT"
P=llmdet_vietnamese_food/$W
ARGS=()
for x in "OV_S1_EN s1" "B0_EN b0" "B0_LLMDet_EN b0l" "OV_S1_L_EN s1l" "OV_S1P_EN s1p" "OV_S1P_EN_goc s1p_goc" \
         "OV_S1P2_EN s1p_r2" "OV_S1P_EN_seed2 s1p_seed2" "OV_W_EN w" "OV_W_EN_frozenLoRA w_fl" \
         "OV_W_nonovel_EN nonovel" "OV_W_nonovel_EN_frozenLoRA nonovel_fl"; do
  set -- $x
  if [ -f "$P/vifood54_ov_en_test_$2/preds.pkl" ]; then ARGS+=(--pred "$1=$P/vifood54_ov_en_test_$2/preds.pkl"); fi
done
if [ -f "$P/vifood54_en_test_b3b/preds.pkl" ]; then ARGS+=(--pred "B3b_EN*=$P/vifood54_en_test_b3b/preds.pkl"); fi
[ ${#ARGS[@]} -gt 0 ] || { echo "chưa có preds nào"; exit 1; }
BL=(); [ -f "$P/vifood54_ov_en_test_s1/preds.pkl" ] && BL=(--bootstrap "${BOOT:-300}" --baseline OV_S1_EN)
python scripts/vifood54/eval_ov.py --gt "$EN/instances_test.json" --ov "$OV/ov_classes.json" "${ARGS[@]}" ${BL[@]+"${BL[@]}"} \
  --out grounding_data/vifood54/EVAL_OV_EN.md
echo "XONG: grounding_data/vifood54/EVAL_OV_EN.md"
