#!/usr/bin/env bash
# Các run GPU bổ sung theo nhận xét đợt 2 (mục II): chạy lại được, bỏ qua bước đã xong, train tiếp khi AUTO_RESUME=1.
#   bash scripts/vifood54/run_gvhd2_gpu.sh capft   # B3b từ B1-EN-lr@10k (caption), 8k vòng, lr 2e-5
#   bash scripts/vifood54/run_gvhd2_gpu.sh odft    # B1 từ B1-EN-lr@10k (không caption), 8k vòng, lr 2e-5
#   bash scripts/vifood54/run_gvhd2_gpu.sh s1p2    # OV-S1P-EN-lr seed 2 (pseudo-box lọc SigLIP)
#   bash scripts/vifood54/run_gvhd2_gpu.sh goc2    # OV-S1P-gốc-EN-lr seed 2 (pseudo-box không lọc)
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096
TAG=${1:?capft|odft|s1p2|goc2}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True AUTO_RESUME=1
W=work_dirs; OPT=(auto_scale_lr.enable=False)
case "$TAG" in
  capft) CFG=configs/grounding_dino_swin_t_vifood54_b3b_ft_en_fromb1lr.py; N=8000; WD=$W/vifood54_b3b_ft_en_fromb1lr ;;
  odft)  CFG=configs/grounding_dino_swin_t_vifood54_b1ft_od_en_fromb1lr.py; N=8000; WD=$W/vifood54_b1ft_od_en_fromb1lr ;;
  s1p2)  CFG=configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py; N=16000; WD=$W/vifood54_ov_s1p_od_en_lr_s2; OPT+=(randomness.seed=2)
         OV=$ROOT/grounding_data/vifood54/annotations_ov_en; BK=$OV/_backup_r1_siglip
         (cd "$OV" && sed 's#  siglip_probs_novel.npz#  weak/siglip_probs_novel.npz#' "$BK/MD5SUMS" | md5sum -c --quiet -) \
           || { echo "!! dữ liệu vòng 1 trong $OV khác bản đã train S1P"; exit 1; } ;;
  goc2)  CFG=configs/grounding_dino_swin_t_vifood54_ov_s1p_goc_od_en.py; N=16000; WD=$W/vifood54_ov_s1p_goc_od_en_lr_s2; OPT+=(randomness.seed=2) ;;
  *) echo "tag sai"; exit 1 ;;
esac
OUT=$W/gvhd2_test_$TAG
for TRY in 1 2 3 4 5 6; do
  [ -f "$WD/iter_$N.pth" ] && break
  python mmdet_train.py "$CFG" --work-dir "$WD" --amp --cfg-options "${OPT[@]}" && continue
  echo "!! train lỗi (lần $TRY), chờ 5 phút rồi train tiếp"; sleep 300
done
[ -f "$WD/iter_$N.pth" ] || { echo "!! $TAG chưa đủ $N vòng, không test"; exit 1; }
if grep -rqs "Scaling the original LR" "$WD"/2026*/*.log; then echo "!! log còn 'Scaling the original LR'"; exit 1; fi
BEST=$(ls "$WD"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | sort -V | tail -1 || true)
[ -n "$BEST" ] || { echo "!! không có best trong $WD"; exit 1; }
[ -f "$OUT/preds.pkl" ] || python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py "$BEST" --work-dir "$OUT" --out "$OUT/preds.pkl"
[ -f "${OUT}_last/preds.pkl" ] || python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py "$WD/iter_$N.pth" --work-dir "${OUT}_last" --out "${OUT}_last/preds.pkl"
echo "XONG $TAG: $BEST -> $OUT/preds.pkl"
