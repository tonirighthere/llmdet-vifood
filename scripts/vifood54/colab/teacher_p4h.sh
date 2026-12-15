#!/usr/bin/env bash
# G4 p4h trên Colab — runtime mmdet (chạy setup_colab.sh TRƯỚC; KHÔNG dùng runtime vLLM).
#   bash scripts/vifood54/colab/teacher_p4h.sh ckpt     # tải trọng số MM-GDINO Swin-L (cache trên Drive)
#   bash scripts/vifood54/colab/teacher_p4h.sh infer    # D2 rồi D1 -> $VDRIVE/pseudo_v1/teacher_D2/D1.jsonl (chạy lại tự nối tiếp)
#   bash scripts/vifood54/colab/teacher_p4h.sh select   # CPU: pseudo_D2.jsonl + PSEUDO_D2_REPORT.md (P/R) + d1_phrase_gt.jsonl
#   bash scripts/vifood54/colab/teacher_p4h.sh infer-v2 && ... select-v2   # plan 9.9 (thực thể tên lớp)
set -euo pipefail
MODE=${1:-infer}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
VDRIVE=${VDRIVE:-/content/drive/MyDrive/vifood}
PH=$VDRIVE/phrases_v1
OUT=$VDRIVE/pseudo_v1
CK=grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth
URL=https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg/$CK
mkdir -p "$OUT" "$VDRIVE/weights" huggingface/mm_grounding_dino

ckpt() {
  local dst=huggingface/mm_grounding_dino/$CK
  [ -s "$dst" ] && { echo "có $dst"; return 0; }
  if [ -s "$VDRIVE/weights/$CK" ]; then cp "$VDRIVE/weights/$CK" "$dst"
  else
    wget -q --show-progress -O "$dst.part" "$URL" || { rm -f "$dst.part"; echo "!! không tải được $URL"; exit 1; }
    mv "$dst.part" "$dst"; cp "$dst" "$VDRIVE/weights/$CK"   # cache cho lần sau
  fi
  python3 - "$dst" <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
sd = sd.get('state_dict', sd)
print(f'checkpoint OK: {len(sd)} tensor, backbone Swin-L:', any('layers.2.blocks.17' in k for k in sd))
PY
}

case $MODE in
  ckpt) ckpt ;;
  infer)
    ckpt
    bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null   # symlink ảnh D2 -> Drive
    cd llmdet_vietnamese_food
    for S in D2 D1; do
      PYTHONPATH=. python ../scripts/vifood54/weak/phrase_pseudo_box.py infer --set $S \
        --phrases "$PH/phrases_$S.jsonl" --out "$OUT/teacher_$S.jsonl"
    done ;;
  select)
    bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null
    P=scripts/vifood54/weak/phrase_pseudo_box.py
    python3 $P select-d2 --teacher "$OUT/teacher_D2.jsonl" --phrases "$PH/phrases_final_D2.jsonl" --out "$OUT/pseudo_D2.jsonl"
    python3 $P match-d1 --teacher "$OUT/teacher_D1.jsonl" --phrases "$PH/phrases_final_D1.jsonl" --out "$OUT/d1_phrase_gt.jsonl" ;;
  infer-v2)  # plan 9.9: thêm thực thể tên lớp vào prompt D2
    ckpt
    bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null
    cd llmdet_vietnamese_food
    PYTHONPATH=. python ../scripts/vifood54/weak/phrase_pseudo_box.py infer --set D2 \
      --phrases "$PH/phrases_final_D2.jsonl" --prepend-name ../grounding_data/vifood54/crawl_d2/d2_final.jsonl \
      --out "$OUT/teacher_D2_v2.jsonl" ;;
  select-v2)
    bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null
    python3 scripts/vifood54/weak/phrase_pseudo_box.py select-d2 --teacher "$OUT/teacher_D2_v2.jsonl" \
      --phrases "$PH/phrases_final_D2.jsonl" --out "$OUT/pseudo_D2_v2.jsonl" ;;
  infer-unit)  # plan 9.10: tên lớp + plate + bowl (khung cả đĩa/tô), chỉ D2
    ckpt
    bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null
    cd llmdet_vietnamese_food
    PYTHONPATH=. python ../scripts/vifood54/weak/phrase_pseudo_box.py infer --set D2 --unit-prompt \
      --phrases "$PH/phrases_final_D2.jsonl" --prepend-name ../grounding_data/vifood54/crawl_d2/d2_final.jsonl \
      --out "$OUT/teacher_D2_unit.jsonl" ;;
  select-v3)  # GT=box_annot_100 (dev) mặc định; GT=holdout để đo trên tập giữ riêng
    bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null
    G=grounding_data/vifood54/crawl_d2/box_annot_100.jsonl; TAG=v3
    [ "${GT:-dev}" = holdout ] && { G=grounding_data/vifood54/crawl_d2/box_annot_holdout.jsonl; TAG=v3_holdout; }
    python3 scripts/vifood54/weak/phrase_pseudo_box.py select-d2 --teacher "$OUT/teacher_D2_v2.jsonl" \
      --unit "$OUT/teacher_D2_unit.jsonl" --phrases "$PH/phrases_final_D2.jsonl" --gt "$G" --out "$OUT/pseudo_D2_$TAG.jsonl" ;;
  *) echo "MODE: ckpt | infer | select | infer-v2 | select-v2 | infer-unit | select-v3"; exit 1 ;;
esac
