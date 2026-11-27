#!/usr/bin/env bash
# Chạy trọn sessions/PLAN_OV_PSEUDO_BOX.md qua đêm (Bước 0 -> 5), từng bước ghi log + trạng thái.
#   tmux new -d -s training -n ovnight 'bash scripts/vifood54/run_ov_pseudo_night.sh'
# Chạy lại được: bước nào đã có đầu ra thì bỏ qua (preds.pkl, cache SigLIP, checkpoint).
# Kết quả: grounding_data/vifood54/ov_night/SUMMARY.md, EVAL_OV_EN.md, EVAL_OV_SIGLIP_EN.md, PSEUDO_REPORT_*.md
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
D=grounding_data/vifood54
OUT=$D/ov_night; mkdir -p "$OUT"
SUM=$OUT/SUMMARY.md
EN=$D/annotations_en; OV=$D/annotations_ov_en
W=llmdet_vietnamese_food/work_dirs
TEST_CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py
log() { echo "[$(date '+%F %T')] $*" | tee -a "$SUM"; }
die() { log "!! DỪNG: $*"; exit 1; }
[ -f "$SUM" ] || printf '# Chạy đêm OV pseudo-box (PLAN_OV_PSEUDO_BOX.md)\n\n```\n' > "$SUM"

# ───────── Bước 0: split EN, checkpoint, kiểm tra lại điểm ─────────
log "Bước 0 bắt đầu"
[ -f "$OV/train_od_rfs.jsonl" ] || python scripts/vifood54/make_ov_split.py --en || die "make_ov_split"
python scripts/vifood54/weak/test_weak.py > "$OUT/test_weak.log" 2>&1 || die "test_weak (xem $OUT/test_weak.log)"
put_ckpt() {  # <nguồn> <đích> <sha256>
  if [ -f "$2" ] && [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$3" ]; then return 0; fi
  mkdir -p "$(dirname "$2")"; cp "$1" "$2.part" && mv "$2.part" "$2"
  [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$3" ] || die "SHA256 sai: $2"
}
S1=$W/vifood54_ov_s1_od_en/best_coco_bbox_mAP_iter_14000.pth
WD=$W/vifood54_ov_s2_lmm_en/last_det.pth
put_ckpt share/ov_s1_best_iter14000.pth "$S1" 1f0e025207838364ba8a234cfd57e9de2e7e71a415d6873d214911989e03b2a3
put_ckpt share/ov_w_last_det.pth "$WD" 894c7f776798c35ae10e61d00f181551def0d92a78b896bd8e5a707d60f936a1
log "checkpoint S1, W đã đặt, SHA256 khớp"

mtest() {  # <tag> <ckpt> [ann_file tương đối từ llmdet_vietnamese_food]
  local out=work_dirs/$1 ann=${3:-}
  [ -f "llmdet_vietnamese_food/$out/preds.pkl" ] && return 0
  ( cd llmdet_vietnamese_food && python mmdet_test.py "$TEST_CFG" "../$2" --work-dir "$out" --out "$out/preds.pkl" \
      ${ann:+--cfg-options test_dataloader.dataset.ann_file=$ann test_evaluator.ann_file=$ann} ) \
    > "$OUT/test_$1.log" 2>&1 || die "mmdet_test $1 (xem $OUT/test_$1.log)"
}
[ -f "$OUT/EVAL_OV_EN_truoc.md" ] || cp "$D/EVAL_OV_EN.md" "$OUT/EVAL_OV_EN_truoc.md"   # bảng cũ (máy Trường)
mtest vifood54_ov_en_test_b0 huggingface/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth
mtest vifood54_ov_en_test_s1 "$S1"
mtest vifood54_ov_en_test_w "$WD"
BOOT=0 bash scripts/vifood54/run_ov_en.sh eval > "$OUT/eval0.log" 2>&1 || die "eval bước 0"
log "Bước 0 xong. EVAL_OV_EN.md (mốc cũ: OV_S1_EN 0.090/0.372, OV_W_EN 0.089/0.378):"
grep -E "OV_S1_EN|OV_W_EN" "$D/EVAL_OV_EN.md" | head -4 | tee -a "$SUM"

# ───────── Bước 1: SigLIP chấm lại tên (OV chuẩn) ─────────
log "Bước 1 bắt đầu"
RS=$D/EVAL_OV_SIGLIP_EN.md; VAL=$OUT/VAL_SIGLIP_BASE.md
mtest vifood54_ov_en_val_s1 "$S1" ../$EN/instances_val.json
rescore() {  # <tên> <preds> <gt> <text> <out> [--base-only]
  python scripts/vifood54/ov_siglip_rescore.py --name "$1" --pred "$2" --gt "$3" --ov "$OV/ov_classes.json" \
    --text "$4" --out "$5" ${6:-} >> "$OUT/rescore.log" 2>&1 || die "rescore $1 $4 (xem $OUT/rescore.log)"
}
if [ ! -f "$OUT/.step1_done" ]; then
  rm -f "$RS" "$VAL"
  rescore OV_S1_EN_val "$W/vifood54_ov_en_val_s1/preds.pkl" "$EN/instances_val.json" name_def "$VAL" --base-only
  for t in name name_def; do rescore OV_S1_EN "$W/vifood54_ov_en_test_s1/preds.pkl" "$EN/instances_test.json" $t "$RS"; done
  rescore OV_W_EN "$W/vifood54_ov_en_test_w/preds.pkl" "$EN/instances_test.json" name_def "$RS"
  touch "$OUT/.step1_done"
fi
# chọn biến thể trên val (chỉ lớp base), quy tắc định trước: v1/v3 tốt nhất nếu AP_base val không giảm quá 0.01 so với
# detector gốc; nếu không -> v2 (giữ nguyên tên base của detector).
VARIANT=$(python - "$VAL" <<'EOF'
import sys
r = {l.split('|')[3].strip(): float(l.split('|')[5]) for l in open(sys.argv[1]) if l.startswith('| OV_S1_EN_val')}
best = max(['v1', 'v3'], key=lambda k: r[k])
print(best if r[best] >= r['goc'] - 0.01 else 'v2')
EOF
) || die "chọn biến thể"
log "Bước 1 xong. Biến thể chốt trên val: $VARIANT"
cat "$VAL" | tail -4 | tee -a "$SUM"; tail -12 "$RS" | tee -a "$SUM"
echo "Biến thể chốt trên val (chỉ lớp base): **$VARIANT**" >> "$RS"

# ───────── Bước 2: pseudo-box bản gốc + train thử 40 iter ─────────
log "Bước 2 bắt đầu"
if [ ! -f "$D/PSEUDO_REPORT_goc.md" ]; then
  SMOKE=1 bash scripts/vifood54/run_ov_en.sh pseudo > "$OUT/pseudo_smoke.log" 2>&1 || die "pseudo smoke (xem $OUT/pseudo_smoke.log)"
  cp "$D/PSEUDO_REPORT.md" "$D/PSEUDO_REPORT_goc.md"
fi
log "Bước 2 xong:"; grep -E "tổng|Dòng train|Trạng thái" -A0 "$D/PSEUDO_REPORT_goc.md" | tee -a "$SUM"

# ───────── Bước 3: C1-C3 (SigLIP + bỏ ảnh thiếu pseudo), chọn bản theo quy tắc định trước ─────────
log "Bước 3 bắt đầu"
WK=$OV/weak
if [ ! -f "$D/PSEUDO_REPORT_siglip.md" ]; then
  ( cd llmdet_vietnamese_food && python ../scripts/vifood54/weak/make_pseudo_boxes.py \
      --src novel "../$WK/weak_novel.jsonl" "../$WK/instances_weak_novel.json" work_dirs/vifood54_ov_weak_preds_novel/preds.pkl \
      --oracle "../$WK/weak_novel_oracle.jsonl" --siglip --drop-unlabeled --report "../$D/PSEUDO_REPORT_siglip.md" ) \
    > "$OUT/pseudo_siglip.log" 2>&1 || die "pseudo siglip (xem $OUT/pseudo_siglip.log)"
fi
CHOICE=$(python - "$D/PSEUDO_REPORT_goc.md" "$D/PSEUDO_REPORT_siglip.md" <<'EOF'
import sys
def tot(p):
    l = [x for x in open(p, encoding='utf-8') if x.startswith('| **tổng**')][0].split('|')
    return float(l[6]), float(l[7])
(pg, rg), (ps, rs) = tot(sys.argv[1]), tot(sys.argv[2])
if ps > pg and rs >= rg - 0.10: c, why = 'siglip', 'precision cao hơn, recall không giảm quá 10 điểm'
elif abs(ps - pg) <= 0.03: c, why = ('siglip' if rs > rg else 'goc'), 'precision ngang -> bản recall cao hơn'
else: c, why = 'goc', 'còn lại -> gốc'
print(c); print(f'gốc P={pg:.3f} R={rg:.3f} | siglip P={ps:.3f} R={rs:.3f} -> {c} ({why})', file=sys.stderr)
EOF
) 2>>"$SUM" || die "chọn bản pseudo"
log "Bước 3 xong. Train bản: $CHOICE"
PA=""; [ "$CHOICE" = siglip ] && PA="--siglip --drop-unlabeled"
printf '\n## Lựa chọn (quy tắc định trước, ghi trước khi train)\n\nTrain bản **%s**; PSEUDO_ARGS="%s"\n' "$CHOICE" "$PA" \
  >> "$D/PSEUDO_REPORT_siglip.md"

# ───────── Bước 4: train OV-S1P-EN (16k iter) + test + bootstrap ghép cặp ─────────
log "Bước 4 bắt đầu (train ~3-4 giờ)"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | tee -a "$SUM"
PSEUDO_ARGS="$PA" BOOT=300 bash scripts/vifood54/run_ov_en.sh pseudo > "$OUT/train_s1p.log" 2>&1 \
  || die "train/test S1P (xem $OUT/train_s1p.log)"
cp "$D/PSEUDO_REPORT.md" "$OUT/PSEUDO_REPORT_train.md"
log "Bước 4 xong. EVAL_OV_EN.md:"; grep -E "^\|" "$D/EVAL_OV_EN.md" | head -14 | tee -a "$SUM"

# ───────── Bước 5: SigLIP trên S1P, phân rã lỗi novel ─────────
log "Bước 5 bắt đầu"
P=$W/vifood54_ov_en_test_s1p/preds.pkl
[ -f "$P" ] || die "thiếu $P"
grep -q "| OV_S1P_EN |" "$RS" || rescore OV_S1P_EN "$P" "$EN/instances_test.json" name_def "$RS"
for m in s1 w s1p; do
  python scripts/vifood54/ov_decompose_novel.py "$EN/instances_test.json" "$W/vifood54_ov_en_test_$m/preds.pkl" \
    "$OV/ov_classes.json" > "$OUT/decompose_$m.txt" 2>&1 || log "!! decompose $m lỗi (bỏ qua)"
done
log "Bước 5 xong. SigLIP:"; tail -8 "$RS" | tee -a "$SUM"
log "XONG TOÀN BỘ"
echo '```' >> "$SUM"
