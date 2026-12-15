#!/usr/bin/env bash
# Sinh caption mức ảnh bằng Qwen3-VL trên Colab (A100). Dùng RUNTIME RIÊNG: vLLM cài torch của nó,
# không chạy chung runtime với setup_colab.sh (mmcv) — muốn train thì ngắt và mở runtime mới.
#   bash scripts/vifood54/colab/caption_qwen.sh pilot        # 100 ảnh x biến thể A, B + báo cáo
#   VARIANT=A bash scripts/vifood54/colab/caption_qwen.sh full   # cả 3.138 ảnh train
#   bash scripts/vifood54/colab/caption_qwen.sh report | serve | d2 | stop   (d2: VARIANT=B mặc định)
# Biến: VDRIVE (mặc định /content/drive/MyDrive/vifood), MODEL (tự chọn theo VRAM), WORKERS (32)
set -euo pipefail
MODE=${1:-pilot}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
VDRIVE=${VDRIVE:-/content/drive/MyDrive/vifood}
OUT_BASE=${OUT_BASE:-$VDRIVE/captions_imgonly}  # ghi thẳng lên Drive: đứt phiên không mất, chạy lại tự nối tiếp
P=scripts/vifood54/captions/gen_caption_imgonly.py
export WS=/content/ws HF_HOME=/content/hf HF_HUB_DISABLE_XET=0
source scripts/vifood54/captions/vast/serve.sh

ensure_data() {
  [ -f grounding_data/vifood54/annotations_en/train_od.jsonl ] && [ -d vifood_2999_extracted ] && return 0
  local z=$VDRIVE/data/vifood54_train_for_caption.zip
  if [ -f "$z" ]; then
    cp -n "$z" /content/ && unzip -q -n /content/vifood54_train_for_caption.zip 'grounding_data/*' 'vifood_2999_extracted/*' -d "$ROOT"
  else  # không có gói riêng: lấy ảnh từ vifood54_dataset.zip, train_od.jsonl từ zip handoff (như setup_colab / data2)
    local d=$VDRIVE/data/vifood54_dataset.zip h=$VDRIVE/data/vifood54_handoff_data_and_preds.zip
    [ -f "$d" ] || { echo "!! thiếu $d"; exit 1; }
    cp -n "$d" /content/ && unzip -q -n /content/vifood54_dataset.zip -d "$ROOT"
    if [ ! -f grounding_data/vifood54/annotations_en/train_od.jsonl ] && [ -f "$h" ]; then
      python3 - "$h" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
for i in z.infolist():
    if i.filename.startswith('grounding_data/vifood54/annotations_en/') and not i.is_dir():
        z.extract(i, '.')
PY
    fi
  fi
  [ -f grounding_data/vifood54/annotations_en/train_od.jsonl ] || { echo "!! không tìm thấy annotations_en/train_od.jsonl"; exit 1; }
  python3 - <<'PY'
import json, os
rows = [json.loads(l) for l in open('grounding_data/vifood54/annotations_en/train_od.jsonl', encoding='utf-8')]
miss = [r['filename'] for r in rows if not os.path.exists(r['filename'])]
print(f'ảnh train: {len(rows)} dòng, thiếu file {len(miss)}', miss[:3])
assert not miss, 'thiếu ảnh train'
PY
}

ensure_vllm() {
  python3 -c "import vllm" 2>/dev/null || pip install -q "vllm>=0.11.0"
  python3 -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
}

ensure_server() {
  curl -sf http://localhost:8000/v1/models > /dev/null && return 0
  local mem; mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  if [ -z "${MODEL:-}" ]; then
    if [ "$mem" -ge 70000 ]; then MODEL=Qwen/Qwen3-VL-32B-Instruct   # 80-96 GB (A100-80, H100, G4): BF16 ~66 GB
    elif [ "${ALLOW_8B:-0}" = 1 ]; then  # dự phòng (L4 24GB / A100 40GB), chất lượng thấp hơn: ghi rõ trong báo cáo
      cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
      if awk "BEGIN{exit !($cc >= 8.9)}"; then MODEL=Qwen/Qwen3-VL-8B-Instruct-FP8  # L4/Ada có FP8 thật: ~10 GB, dư KV cache
      else MODEL=Qwen/Qwen3-VL-8B-Instruct; fi                                      # A100/T4: BF16 ~17 GB
      export MAX_SEQS=${MAX_SEQS:-24}
    else
      echo "!! GPU ${mem} MiB không đủ cho Qwen3-VL-32B BF16 (cần ~80 GB). Đổi runtime sang G4 / A100 80GB,"
      echo "   hoặc chạy lại với ALLOW_8B=1 (Qwen3-VL-8B), hoặc tự đặt MODEL=<bản lượng tử hóa>"; exit 1
    fi
  fi
  echo "GPU ${mem} MiB -> $MODEL"
  echo "$MODEL" > /content/ws/model.txt
  MAX_LEN=${MAX_LEN:-6144} GPU_UTIL=${GPU_UTIL:-0.93} start_vllm "$MODEL" 8000
}

mkdir -p /content/ws
pick_out() {  # thư mục kết quả theo mô hình đang phục vụ
  local m; m=$(curl -sf http://localhost:8000/v1/models | python3 -c "import sys,json;print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || cat /content/ws/model.txt 2>/dev/null || echo unknown)
  OUT=$OUT_BASE/$(basename "$m"); mkdir -p "$OUT"; echo "kết quả -> $OUT"
}

case $MODE in
  pilot)
    ensure_data; ensure_vllm; ensure_server; pick_out
    [ -f "$OUT/pilot_files.txt" ] || python3 $P sample --n 100 --out "$OUT/pilot_files.txt"
    for v in A B; do python3 $P run --variant $v --files "$OUT/pilot_files.txt" --out "$OUT/pilot_$v.jsonl" --workers "${WORKERS:-32}"; done
    python3 $P report --inputs "$OUT/pilot_A.jsonl" "$OUT/pilot_B.jsonl" --md "$OUT/PILOT_REPORT.md" ;;
  full)
    : "${VARIANT:?đặt VARIANT=A hoặc B theo kết quả pilot}"
    ensure_data; ensure_vllm; ensure_server; pick_out
    python3 $P run --variant "$VARIANT" --out "$OUT/train_$VARIANT.jsonl" --workers "${WORKERS:-32}" ;;
  report)
    pick_out
    python3 $P report --inputs "$OUT"/pilot_*.jsonl --md "$OUT/PILOT_REPORT.md" ;;
  data) ensure_data ;;                  # chỉ chuẩn bị ảnh train D1 (verify_phrases.sh dùng)
  serve) ensure_vllm; ensure_server ;;  # chỉ dựng server (crawl_d2.sh screen dùng)
  d2)  # caption ảnh D2 đã duyệt (crawl_d2/d2_final.jsonl), CÙNG mô hình + biến thể với D1 (mục 9.2, 9.3)
    : "${VARIANT:=B}"
    bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null  # tạo symlink crawl_d2 -> Drive
    [ -f grounding_data/vifood54/crawl_d2/d2_final.jsonl ] || { echo "!! chưa có d2_final.jsonl (crawl_d2.sh apply)"; exit 1; }
    ensure_vllm; ensure_server; pick_out
    python3 $P run --ann grounding_data/vifood54/crawl_d2/d2_final.jsonl --variant "$VARIANT" \
      --out "$OUT/d2_$VARIANT.jsonl" --workers "${WORKERS:-32}"
    python3 $P report --inputs "$OUT/d2_$VARIANT.jsonl" --md "$OUT/D2_REPORT_$VARIANT.md" ;;
  stop) stop_vllm 8000 ;;
  *) echo "MODE: pilot | full | report | data | serve | d2 | stop"; exit 1 ;;
esac
