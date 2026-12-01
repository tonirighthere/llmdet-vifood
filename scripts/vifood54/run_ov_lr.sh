#!/usr/bin/env bash
# Kiểm tra lại OV với learning rate đúng (sessions/PLAN_GAP_2026-11-30.md mục 3): cùng config, cùng dữ liệu, cùng
# 16000 iter như OV-S1-EN / OV-S1P-EN, chỉ tắt auto_scale_lr (batch 2 / 16 làm lr thực = 6,25e-6 thay vì 5e-5).
# Không thay dòng chính đã đăng ký trước; ghi trong luận văn là "kiểm tra lại với learning rate đúng".
#   bash scripts/vifood54/run_ov_lr.sh s1p    # OV-S1P-EN-lr (pseudo-box vòng 1, bản SigLIP C1-C3)
#   bash scripts/vifood54/run_ov_lr.sh s1     # OV-S1-EN-lr  (đối chứng: chỉ 46 lớp base)
#   bash scripts/vifood54/run_ov_lr.sh b1     # B1-EN-lr     (tập đóng 54 lớp, cùng công thức: trần cho OV-lr, mốc cho chương LLM)
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096
TAG=${1:?s1p | s1 | b1}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OV=$ROOT/grounding_data/vifood54/annotations_ov_en
case "$TAG" in
  s1p) CFG=configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py
       BK=$OV/_backup_r1_siglip   # dữ liệu phải đúng bản vòng 1 đã train S1P
       (cd "$OV" && sed 's#  siglip_probs_novel.npz#  weak/siglip_probs_novel.npz#' "$BK/MD5SUMS" | md5sum -c --quiet -) \
         || { echo "!! dữ liệu vòng 1 trong $OV khác bản đã train S1P"; exit 1; } ;;
  s1)  CFG=configs/grounding_dino_swin_t_vifood54_ov_s1_od_en.py ;;
  b1)  CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py ;;
  *)   echo "tag phải là s1p, s1 hoặc b1"; exit 1 ;;
esac
cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True
W=work_dirs
WD=$W/vifood54_ov_${TAG}_od_en_lr
OUT=$W/vifood54_ov_en_test_${TAG}_lr
if [ "$TAG" = b1 ]; then WD=$W/vifood54_b1_od_en_lr; OUT=$W/vifood54_en_test_b1_lr; fi
# Train tới đủ 16000 iter; lỗi tạm thời (CIFS "Host is down") hoặc bị nhường GPU -> train tiếp từ checkpoint gần nhất.
export AUTO_RESUME=1
for TRY in 1 2 3 4 5 6; do
  [ -f "$WD/iter_16000.pth" ] && break
  python mmdet_train.py "$CFG" --work-dir "$WD" --amp --cfg-options auto_scale_lr.enable=False && continue
  echo "!! train lỗi (lần $TRY), chờ 5 phút rồi train tiếp từ checkpoint gần nhất"; sleep 300
done
[ -f "$WD/iter_16000.pth" ] || { echo "!! train chưa đủ 16000 iter sau 6 lần, không test"; exit 1; }
# xác nhận đã tắt hệ số 0,125 (log mmengine in dòng này khi còn bật)
if grep -rqs "Scaling the original LR" "$WD"/2026*/*.log; then echo "!! log vẫn có 'Scaling the original LR', không test"; exit 1; fi
BEST=$(ls "$WD"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1 || true)
[ -n "$BEST" ] || { echo "!! không có checkpoint tốt nhất trong $WD"; exit 1; }
[ -f "$OUT/preds.pkl" ] || python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py "$BEST" \
  --work-dir "$OUT" --out "$OUT/preds.pkl"
echo "XONG ${TAG}-EN-lr: $BEST -> $OUT/preds.pkl"
