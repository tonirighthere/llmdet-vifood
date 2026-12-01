#!/usr/bin/env bash
# Train một biến thể OV-S1P-EN với bộ pseudo-box riêng, KHÔNG đụng dữ liệu / checkpoint vòng 1 (annotations_ov_en/,
# work_dirs/vifood54_ov_s1p_od_en/). Plan: sessions/PLAN_2026-11-28_co_ban_chay_tiep.md (mục A, D).
#
#   bash scripts/vifood54/run_ov_variant.sh goc                         # A: pseudo-box gốc từ preds OV-S1-EN có sẵn
#   PRED_CKPT=work_dirs/vifood54_ov_s1p_od_en/best_coco_bbox_mAP_iter_16000.pth \
#     bash scripts/vifood54/run_ov_variant.sh r2 --siglip --drop-unlabeled   # D: vòng 2, preds từ OV-S1P-EN
#
# Các bước: sao lưu vòng 1 (1 lần) -> thư mục dữ liệu annotations_ov_en_<tag>/ (symlink đầu vào) -> [preds trên 588 ảnh
# novel nếu có PRED_CKPT] -> make_pseudo_boxes.py (đối số còn lại truyền thẳng) -> kiểm tra vòng 1 còn nguyên -> config
# riêng -> smoke 40 iter (phải có "Scaling the original LR by 0.125") -> chờ GPU -> train 16k -> test -> eval_ov (bootstrap).
# Biến: SMOKE_ONLY=1 (dừng sau smoke), MIN_FREE_MB (mặc định 14000), BOOT (mặc định 300).
# Box novel thật (weak_novel_oracle.jsonl) chỉ để ĐO precision / recall trong báo cáo, không quyết định gì (plan mục 0b.2).
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096
TAG=${1:?tag, vd goc | r2}; shift
PARGS=("$@")
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OV=$ROOT/grounding_data/vifood54/annotations_ov_en
D=${OV}_$TAG
NIGHT=$ROOT/grounding_data/vifood54/ov_night
LOG=$NIGHT/variant_$TAG.log
mkdir -p "$NIGHT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "!! DỪNG: $*"; exit 1; }
wait_gpu() {
  local need=${MIN_FREE_MB:-14000} free
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge "$need" ] && return 0
    log "GPU trống $free MiB < $need MiB, chờ 5 phút"; sleep 300
  done
}

# 0) sao lưu dữ liệu vòng 1 (một lần), kiểm tra lại sau khi sinh pseudo-box
BK=$OV/_backup_r1_siglip
if [ ! -f "$BK/MD5SUMS" ]; then
  mkdir -p "$BK"
  cp "$OV"/*pseudo* "$OV/weak/siglip_probs_novel.npz" "$BK/"
  (cd "$BK" && md5sum -- *pseudo* siglip_probs_novel.npz > MD5SUMS)
  log "sao lưu vòng 1 -> $BK"
fi
check_r1() {
  (cd "$OV" && sed 's#  siglip_probs_novel.npz#  weak/siglip_probs_novel.npz#' "$BK/MD5SUMS" | md5sum -c --quiet -) \
    || die "dữ liệu vòng 1 trong $OV đã bị thay đổi (so $BK)"
}
check_r1

# 1) thư mục dữ liệu riêng: đầu vào là bản chép (CIFS không cho symlink), đầu ra (pseudo, class_drop, label_map, cache SigLIP) là file thật
mkdir -p "$D/weak"
for f in ov_classes.json train_od.jsonl class_drop.json label_map_base.json instances_val_base.json; do cp -f "$OV/$f" "$D/$f"; done
for f in weak_novel.jsonl instances_weak_novel.json weak_novel_oracle.jsonl; do cp -f "$OV/weak/$f" "$D/weak/$f"; done

cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True
W=work_dirs
TEST_CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py
WEAK_ANN=../grounding_data/vifood54/annotations_ov_en/weak/instances_weak_novel.json

# 2) preds trên 588 ảnh novel của train
if [ -n "${PRED_CKPT:-}" ]; then
  [ -f "$PRED_CKPT" ] || die "không có $PRED_CKPT"
  PD=$W/vifood54_ov_weak_preds_novel_$TAG
  if [ ! -f "$PD/preds.pkl" ]; then
    wait_gpu
    log "preds trên ảnh novel train bằng $PRED_CKPT"
    python mmdet_test.py "$TEST_CFG" "$PRED_CKPT" --work-dir "$PD" --out "$PD/preds.pkl" \
      --cfg-options test_dataloader.dataset.ann_file="$WEAK_ANN" test_evaluator.ann_file="$WEAK_ANN" \
      test_evaluator.format_only=True test_evaluator.outfile_prefix="$PD/fmt" >> "$LOG" 2>&1 || die "preds weak"
  fi
else
  PD=$W/vifood54_ov_weak_preds_novel     # preds OV-S1-EN (bản đã dùng cho vòng 1)
fi

# 3) chọn pseudo-box
REPORT=$NIGHT/PSEUDO_REPORT_$TAG.md
log "make_pseudo_boxes ${PARGS[*]:-}(không cờ)"
python ../scripts/vifood54/weak/make_pseudo_boxes.py --ov-dir "$D" \
  --src novel "$OV/weak/weak_novel.jsonl" "$OV/weak/instances_weak_novel.json" "$PD/preds.pkl" \
  --oracle "$OV/weak/weak_novel_oracle.jsonl" --report "$REPORT" ${PARGS[@]+"${PARGS[@]}"} >> "$LOG" 2>&1 \
  || die "make_pseudo_boxes"
check_r1
{ grep -E "^- Dòng train|\*\*tổng\*\*" "$REPORT" || true; } | tee -a "$LOG"

# 4) config riêng: chỉ đổi ov_dir của OV-S1P-EN
CFG=configs/grounding_dino_swin_t_vifood54_ov_s1p_${TAG}_od_en.py
sed "s#annotations_ov_en/#annotations_ov_en_${TAG}/#" configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py > "$CFG"
grep -q "annotations_ov_en_${TAG}/" "$CFG" || die "config $CFG chưa trỏ $D"

# 5) smoke 40 iter
WD=$W/vifood54_ov_s1p_${TAG}_od_en
if [ ! -f "${WD}_smoke/iter_40.pth" ]; then
  wait_gpu
  log "smoke 40 iter"
  python mmdet_train.py "$CFG" --work-dir "${WD}_smoke" --amp --cfg-options train_cfg.max_iters=40 \
    train_cfg.val_interval=40 default_hooks.logger.interval=5 default_hooks.checkpoint.interval=40 \
    > "${WD}_smoke.log" 2>&1 || die "smoke (xem ${WD}_smoke.log)"
fi
grep -q "Scaling the original LR by 0.125" "${WD}_smoke.log" || die "smoke: LR không phải x0.125 như OV-S1 / S1P"
grep -q "annotations_ov_en_${TAG}/train_od_rfs_pseudo.jsonl" "${WD}_smoke/"*.py || die "smoke: config không đọc dữ liệu $TAG"
log "smoke ok: $(grep -o 'loss: [0-9.]*' "${WD}_smoke.log" | tail -1)"
[ "${SMOKE_ONLY:-0}" = 1 ] && { log "SMOKE_ONLY: dừng"; exit 0; }

# 6) train 16k iter (cùng lịch / LR / khởi tạo MM-GDINO như OV-S1-EN và OV-S1P-EN)
if [ ! -f "$WD/iter_16000.pth" ]; then
  wait_gpu
  log "train bắt đầu -> $WD"
  RES=(); ls "$WD"/iter_*.pth >/dev/null 2>&1 && RES=(--resume)
  python mmdet_train.py "$CFG" --work-dir "$WD" --amp ${RES[@]+"${RES[@]}"} > "$WD.log" 2>&1 \
    || log "!! train dừng sớm (xem $WD.log), dùng checkpoint tốt nhất"
fi
BEST=$(ls "$WD"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1 || true)
[ -n "$BEST" ] || die "không có checkpoint tốt nhất trong $WD"
log "train xong, checkpoint tốt nhất (val chỉ lớp base): $BEST"

# 7) test (prompt đủ 54 tên EN)
OUT=$W/vifood54_ov_en_test_s1p_$TAG
if [ ! -f "$OUT/preds.pkl" ]; then
  wait_gpu
  python mmdet_test.py "$TEST_CFG" "$BEST" --work-dir "$OUT" --out "$OUT/preds.pkl" >> "$LOG" 2>&1 || die "test"
fi

# 8) bảng OV riêng cho biến thể (không ghi đè EVAL_OV_EN.md), bootstrap ghép cặp so với OV-S1-EN
cd "$ROOT"
P=llmdet_vietnamese_food/$W
python scripts/vifood54/eval_ov.py --gt grounding_data/vifood54/annotations_en/instances_test.json \
  --ov "$OV/ov_classes.json" --bootstrap "${BOOT:-300}" --baseline OV_S1_EN \
  --pred OV_S1_EN=$P/vifood54_ov_en_test_s1/preds.pkl --pred OV_S1P_EN=$P/vifood54_ov_en_test_s1p/preds.pkl \
  --pred "OV_S1P_${TAG}_EN=$P/vifood54_ov_en_test_s1p_$TAG/preds.pkl" --pred "B3b_EN*=$P/vifood54_en_test_b3b/preds.pkl" \
  --out "$NIGHT/EVAL_OV_EN_$TAG.md" >> "$LOG" 2>&1 || die "eval_ov"
{ grep -E "^\| (OV_|B3b)" "$NIGHT/EVAL_OV_EN_$TAG.md" | head -8 || true; } | tee -a "$LOG"
log "XONG $TAG: $NIGHT/EVAL_OV_EN_$TAG.md"
