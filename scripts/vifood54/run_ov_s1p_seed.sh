#!/usr/bin/env bash
# OV-S1P-EN vòng 1 với seed khác (bắt buộc theo sessions/PLAN_OV_PSEUDO_ROUND2.md mục 3): cùng config, cùng dữ liệu
# pseudo-box vòng 1 (annotations_ov_en/, bản SigLIP C1-C3), chỉ đổi randomness.seed. Chạy lại được (bỏ qua bước đã xong;
# train tiếp từ checkpoint khi AUTO_RESUME=1 do gpu_polite.py đặt).
#   bash scripts/vifood54/run_ov_s1p_seed.sh 2
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096
SEED=${1:?seed, vd 2}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OV=$ROOT/grounding_data/vifood54/annotations_ov_en
BK=$OV/_backup_r1_siglip
# dữ liệu phải đúng bản vòng 1 đã train S1P (seed mặc định)
(cd "$OV" && sed 's#  siglip_probs_novel.npz#  weak/siglip_probs_novel.npz#' "$BK/MD5SUMS" | md5sum -c --quiet -) \
  || { echo "!! dữ liệu vòng 1 trong $OV khác bản đã train S1P"; exit 1; }
cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True
W=work_dirs
WD=$W/vifood54_ov_s1p_od_en_s$SEED
OUT=$W/vifood54_ov_en_test_s1p_s$SEED
# Train tới đủ 16000 iter. Lỗi tạm thời (CIFS "Host is down" lúc 02:21 30/11 làm seed 2 chết ở iter 7000) -> chờ rồi
# train tiếp từ checkpoint gần nhất (AUTO_RESUME=1), tối đa 6 lần. KHÔNG test checkpoint của run chưa xong.
export AUTO_RESUME=1
for TRY in 1 2 3 4 5 6; do
  [ -f "$WD/iter_16000.pth" ] && break
  python mmdet_train.py configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py \
    --work-dir "$WD" --amp --cfg-options randomness.seed="$SEED" && continue
  echo "!! train lỗi (lần $TRY), chờ 5 phút rồi train tiếp từ checkpoint gần nhất"; sleep 300
done
[ -f "$WD/iter_16000.pth" ] || { echo "!! train chưa đủ 16000 iter sau 6 lần, không test"; exit 1; }
BEST=$(ls "$WD"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1 || true)
[ -n "$BEST" ] || { echo "!! không có checkpoint tốt nhất trong $WD"; exit 1; }
[ -f "$OUT/preds.pkl" ] || python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py "$BEST" \
  --work-dir "$OUT" --out "$OUT/preds.pkl"
echo "XONG OV-S1P-EN seed $SEED: $BEST -> $OUT/preds.pkl"
