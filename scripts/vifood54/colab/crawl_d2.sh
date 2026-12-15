#!/usr/bin/env bash
# G4.1 bán tự động trên Colab (runtime RIÊNG, không chạy setup_colab.sh). Ảnh thô và kết quả nằm trên Drive:
#   $VDRIVE/crawl_raw  (ảnh tải về + sources.csv + urls.txt người dán)   $VDRIVE/crawl_d2  (ảnh sạch, VLM, trang duyệt)
#   bash scripts/vifood54/colab/crawl_d2.sh collect  # CPU đủ: Openverse + Wikimedia Commons -> auto_urls.txt
#   bash scripts/vifood54/colab/crawl_d2.sh pages    # CPU đủ: trang món ăn (Điện máy XANH, Foody, Cookpad + pages*.txt người dán)
#   bash scripts/vifood54/colab/crawl_d2.sh fetch    # tải ảnh (auto_urls.txt + urls.txt), ghi nguồn + giấy phép
#   bash scripts/vifood54/colab/crawl_d2.sh clean    # lọc hỏng/nhỏ/xám + trùng ViFood-54 + trùng nội bộ
#   bash scripts/vifood54/colab/crawl_d2.sh screen   # GPU (L4/A100): Qwen3-VL-8B sàng lọc -> trang duyệt review_*.html
#   bash scripts/vifood54/colab/crawl_d2.sh review   # chỉ sinh lại trang duyệt (CAP=260 ảnh/món, PER_PAGE=3 ảnh/trang nguồn)
#   bash scripts/vifood54/colab/crawl_d2.sh apply    # chốt D2 từ quyết định duyệt tay -> d2_final.jsonl, GATE_G41_final.md
#   bash scripts/vifood54/colab/crawl_d2.sh annot-export            # gói 100 ảnh gán box (sau apply)
#   PER_CLASS=15 bash scripts/vifood54/colab/crawl_d2.sh annot-export  # gán box TRƯỚC khi duyệt xong: rút từ nhóm duyệt
#   COCO=<file> bash scripts/vifood54/colab/crawl_d2.sh annot-import  # nhập file COCO từ CVAT/Label Studio
#   bash scripts/vifood54/colab/crawl_d2.sh status
# Mọi bước chạy lại an toàn (bỏ qua phần đã làm). Token Openverse (không bắt buộc): Colab Secrets
# OPENVERSE_CLIENT_ID / OPENVERSE_CLIENT_SECRET, nạp bằng userdata.get rồi export trong ô code.
set -euo pipefail
MODE=${1:-status}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
VDRIVE=${VDRIVE:-/content/drive/MyDrive/vifood}
C=scripts/vifood54/crawl
D2=grounding_data/vifood54/crawl_d2

link_dirs() {  # để đường dẫn trong manifest giữ dạng tương đối với repo dù dữ liệu nằm trên Drive
  [ -d "$VDRIVE" ] || { echo "!! chưa mount Drive ($VDRIVE)"; exit 1; }
  mkdir -p "$VDRIVE/crawl_raw" "$VDRIVE/crawl_d2" grounding_data/vifood54
  local pair src dst
  for pair in "crawl_raw:$VDRIVE/crawl_raw" "$D2:$VDRIVE/crawl_d2"; do
    dst=${pair%%:*}; src=${pair#*:}
    if [ -L "$dst" ]; then continue; fi
    if [ -e "$dst" ]; then echo "!! $dst là thư mục thật trong repo: chuyển đi rồi chạy lại"; exit 1; fi
    ln -s "$src" "$dst"
  done
}

count_vifood() {
  local n=0 d
  for d in grounding_data/vifood54/images vifood_2999_extracted vietnamese-food-dataset/data/raw; do
    [ -d "$d" ] && n=$((n + $(find "$d" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.webp' \) | wc -l)))
  done
  echo "$n"
}

ensure_vifood() {  # clean_crawl cần đủ 3.956 ảnh train+val+test để chặn rò ảnh đánh giá vào D2
  [ "$(count_vifood)" -ge 3900 ] && return 0
  local z=$VDRIVE/data/vifood54_dataset.zip
  [ -f "$z" ] || { echo "!! thiếu $z"; exit 1; }
  cp -n "$z" /content/ && unzip -q -n /content/vifood54_dataset.zip -d "$ROOT"
  local n; n=$(count_vifood)
  [ "$n" -ge 3900 ] || { echo "!! chỉ có $n ảnh ViFood-54 sau giải nén (cần ≥ 3.956)"; exit 1; }
  echo "ảnh ViFood-54: $n"
}

case $MODE in
  collect) link_dirs; python3 $C/auto_collect.py --raw crawl_raw ;;
  pages)   link_dirs; python3 $C/page_crawl.py --raw crawl_raw ;;
  fetch)   link_dirs; python3 $C/fetch_urls.py --raw crawl_raw --workers "${WORKERS:-8}" ;;
  clean)   link_dirs; ensure_vifood; python3 $C/clean_crawl.py --raw crawl_raw --out "$D2" --overwrite ;;
  screen)
    link_dirs
    [ -f "$D2/manifest.jsonl" ] || { echo "!! chạy clean trước"; exit 1; }
    ALLOW_8B=1 MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct} bash scripts/vifood54/colab/caption_qwen.sh serve
    python3 $C/vlm_screen.py --manifest "$D2/manifest.jsonl" --out "$D2/screen.jsonl" --workers "${WORKERS:-24}"
    python3 $C/make_review.py --d2 "$D2" --cap "${CAP:-260}" --per-page "${PER_PAGE:-3}" ;;
  review)  link_dirs; python3 $C/make_review.py --d2 "$D2" --cap "${CAP:-260}" --per-page "${PER_PAGE:-3}" ;;
  apply)   link_dirs; mkdir -p "$D2/review/decisions"; python3 $C/apply_review.py --d2 "$D2" ;;
  annot-export) link_dirs; python3 $C/annot100.py export --d2 "$D2" ${PER_CLASS:+--pool-per-class $PER_CLASS} ;;
  holdout-export) link_dirs; python3 $C/annot100.py export --d2 "$D2" --holdout-per-class "${PER_CLASS:-6}" --seed 1 ;;
  holdout-import) link_dirs; python3 $C/annot100.py import --d2 "$D2" --pack annot_holdout --coco "${COCO:?đặt COCO=<file COCO>}" ;;
  annot-import) link_dirs; python3 $C/annot100.py import --d2 "$D2" --coco "${COCO:?đặt COCO=<file COCO>}" ;;
  status)
    link_dirs
    python3 - <<'PY'
import json, os, glob
from collections import Counter
raw, d2 = 'crawl_raw', 'grounding_data/vifood54/crawl_d2'
cls = sorted(d for d in os.listdir(raw) if os.path.isdir(os.path.join(raw, d)))
def jl(p): return [json.loads(x) for x in open(p, encoding='utf-8') if x.strip()] if os.path.exists(p) else []
man, scr = Counter(r['class_dir'] for r in jl(f'{d2}/manifest.jsonl')), Counter(r['class_dir'] for r in jl(f'{d2}/screen.jsonl'))
fin = Counter(r['class_dir'] for r in jl(f'{d2}/d2_final.jsonl'))
dec = Counter(os.path.basename(p).split('__')[0][7:] for p in glob.glob(f'{d2}/review/decisions/*.json'))
print(f"{'lớp':10s} {'ảnh thô':>8s} {'sau lọc':>8s} {'đã VLM':>7s} {'file duyệt':>10s} {'D2 cuối':>8s}")
for c in cls:
    n = sum(f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')) for f in os.listdir(os.path.join(raw, c)))
    print(f'{c:10s} {n:8d} {man[c]:8d} {scr[c]:7d} {dec[c]:10d} {fin[c]:8d}')
PY
    ;;
  *) echo "MODE: collect | pages | fetch | clean | screen | review | apply | annot-export | annot-import | holdout-export | holdout-import | status"; exit 1 ;;
esac
