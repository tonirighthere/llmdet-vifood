#!/usr/bin/env bash
# Kiểm tra lại OV với learning rate đúng (sessions/PLAN_GAP_2026-11-30.md mục 3): cùng config, cùng dữ liệu, cùng
# 16000 iter như OV-S1-EN / OV-S1P-EN, chỉ tắt auto_scale_lr (batch 2 / 16 làm lr thực = 6,25e-6 thay vì 5e-5).
# Không thay dòng chính đã đăng ký trước; ghi trong luận văn là "kiểm tra lại với learning rate đúng".
#   bash scripts/vifood54/run_ov_lr.sh s1p    # OV-S1P-EN-lr (pseudo-box vòng 1, bản SigLIP C1-C3)
#   bash scripts/vifood54/run_ov_lr.sh s1     # OV-S1-EN-lr  (đối chứng: chỉ 46 lớp base)
#   bash scripts/vifood54/run_ov_lr.sh b1     # B1-EN-lr     (tập đóng 54 lớp, cùng công thức: trần cho OV-lr, mốc cho chương LLM)
#   bash scripts/vifood54/run_ov_lr.sh goc    # OV-S1P-gốc-EN-lr (GVHD mục 4): pseudo-box bản gốc, KHÔNG lọc SigLIP C1-C3,
#                                             # lấy từ annotations_ov_en/pseudo_goc/ (phải đúng 1.453 box novel)
# Train tiếp B1-EN-lr từ iter 10000 lên 16000 (GVHD mục 3): chạy lại "b1" (AUTO_RESUME); preds cũ của iter 10000
# được đổi tên sang <OUT>_iter10000 để không bị bỏ qua bước test.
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
  goc) CFG=configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py
       PG=$OV/pseudo_goc
       [ -d "$PG" ] || { echo "!! thiếu $PG (bản sao pseudo-box gốc)"; exit 1; }
       for f in train_od_pseudo.jsonl train_od_rfs_pseudo.jsonl class_drop_pseudo.json label_map_pseudo.json; do
         cp "$PG/$f" "$OV/$f"
       done
       N=$(python - "$OV" <<'PYEOF'
import json, sys
ov = sys.argv[1] + '/'
novel = set(json.load(open(ov + 'ov_classes.json'))['novel_ids'])
print(sum(1 for l in open(ov + 'train_od_pseudo.jsonl') for i in json.loads(l)['detection']['instances'] if i['label'] in novel))
PYEOF
)
       echo "box novel trong dữ liệu pseudo gốc: $N"
       [ "$N" = 1453 ] || { echo "!! phải là 1453 (bản gốc), đang là $N"; exit 1; }
       echo "Lưu ý: dữ liệu pseudo trong $OV giờ là bản gốc; chạy lại 's1p' sẽ báo lệch MD5 (đúng như mong muốn)" ;;
  *)   echo "tag phải là s1p, s1, b1 hoặc goc"; exit 1 ;;
esac
cd "$ROOT/llmdet_vietnamese_food"
export PYTORCH_ALLOC_CONF=expandable_segments:True
W=work_dirs
WD=$W/vifood54_ov_${TAG}_od_en_lr
OUT=$W/vifood54_ov_en_test_${TAG}_lr
if [ "$TAG" = b1 ]; then WD=$W/vifood54_b1_od_en_lr; OUT=$W/vifood54_en_test_b1_lr; fi
WD=${LR_WD:-$WD}   # vd trên Colab: LR_WD=/content/drive/MyDrive/vifood/runs/vifood54_ov_goc_od_en_lr
# preds của checkpoint dừng sớm (vd B1-EN-lr iter 10000) -> giữ lại dưới tên khác để test lại checkpoint mới
if [ -f "$OUT/preds.pkl" ] && [ ! -f "$WD/iter_16000.pth" ]; then
  mv "$OUT" "${OUT}_iter$(ls "$WD"/iter_*.pth 2>/dev/null | sed 's/.*iter_//;s/.pth//' | sort -n | tail -1)"
fi
# Train tới đủ 16000 iter; lỗi tạm thời (CIFS "Host is down") hoặc bị nhường GPU -> train tiếp từ checkpoint gần nhất.
export AUTO_RESUME=1
for TRY in 1 2 3 4 5 6; do
  [ -f "$WD/iter_16000.pth" ] && break
  python mmdet_train.py "$CFG" --work-dir "$WD" --amp --cfg-options auto_scale_lr.enable=False ${EXTRA_CFG:-} && continue
  echo "!! train lỗi (lần $TRY), chờ 5 phút rồi train tiếp từ checkpoint gần nhất"; sleep 300
done
[ -f "$WD/iter_16000.pth" ] || { echo "!! train chưa đủ 16000 iter sau 6 lần, không test"; exit 1; }
# xác nhận đã tắt hệ số 0,125 (log mmengine in dòng này khi còn bật)
if grep -rqs "Scaling the original LR" "$WD"/2026*/*.log; then echo "!! log vẫn có 'Scaling the original LR', không test"; exit 1; fi
BEST=$(ls "$WD"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | sort -V | tail -1 || true)   # nhiều best (vd chép best 10k vào) -> lấy iter lớn nhất
[ -n "$BEST" ] || { echo "!! không có checkpoint tốt nhất trong $WD"; exit 1; }
[ -f "$OUT/preds.pkl" ] || python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py "$BEST" \
  --work-dir "$OUT" --out "$OUT/preds.pkl"
echo "XONG ${TAG}-EN-lr: $BEST -> $OUT/preds.pkl"
