#!/usr/bin/env bash
# G4 p4g trên Colab: tách cụm (CPU) + Gemma kiểm chứng (GPU) cho caption D1 (train_B) và D2 (d2_B). Runtime RIÊNG
# (không setup_colab.sh). L4 24 GB: Gemma-4-12B lượng tử FP8 khi tải (plan 9.6); GPU ≥ 40 GB: BF16.
#   bash scripts/vifood54/colab/verify_phrases.sh extract    # CPU, vài phút
#   bash scripts/vifood54/colab/verify_phrases.sh verify     # GPU: D1 rồi D2 (chạy lại tự nối tiếp)
#   bash scripts/vifood54/colab/verify_phrases.sh finalize   # CPU -> phrases_final_D1/D2.jsonl + VERIFY_REPORT.md
#   bash scripts/vifood54/colab/verify_phrases.sh all | stop
# Cần: os.environ['HF_TOKEN'] (Colab Secrets) và đã chấp nhận điều khoản $VERIFIER trên Hugging Face.
set -euo pipefail
MODE=${1:-all}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
VDRIVE=${VDRIVE:-/content/drive/MyDrive/vifood}
CAP=$VDRIVE/captions_imgonly/Qwen3-VL-8B-Instruct
OUT=${OUT:-$VDRIVE/phrases_v1}
VERIFIER=${VERIFIER:-google/gemma-4-12B-it}
P=scripts/vifood54/captions/verify_phrases.py
export WS=/content/ws HF_HOME=/content/hf HF_HUB_DISABLE_XET=0
mkdir -p "$WS" "$OUT"
source scripts/vifood54/captions/vast/serve.sh

need() { [ -f "$1" ] || { echo "!! thiếu $1"; exit 1; }; }

extract() {
  need "$CAP/train_B.jsonl"; need "$CAP/d2_B.jsonl"
  python3 -c "import spacy" 2>/dev/null || pip install -q spacy || echo "!! không cài được spaCy -> chỉ dùng cụm dishes/components"
  python3 $P extract --set D1 --captions "$CAP/train_B.jsonl" --out "$OUT"
  python3 $P extract --set D2 --captions "$CAP/d2_B.jsonl" --out "$OUT"
}

serve() {
  curl -sf http://localhost:8001/v1/models > /dev/null && return 0
  [ -n "${HF_TOKEN:-}" ] || { echo "!! chưa có HF_TOKEN (Colab Secrets -> os.environ)"; exit 1; }
  python3 -c "import vllm" 2>/dev/null || pip install -q "vllm>=0.11.0"
  local mem; mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  local extra=""
  [ "$mem" -lt 40000 ] && extra="--quantization fp8"   # L4: 12B BF16 (~24 GB) không vừa -> FP8 (~13 GB)
  echo "GPU ${mem} MiB -> $VERIFIER ${extra:-BF16}"
  MAX_LEN=${MAX_LEN:-4096} GPU_UTIL=${GPU_UTIL:-0.92} MAX_SEQS=${MAX_SEQS:-64} VLLM_EXTRA="$extra" start_vllm "$VERIFIER" 8001
}

verify() {
  bash scripts/vifood54/colab/caption_qwen.sh data          # ảnh train D1
  bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null  # symlink ảnh D2 -> Drive
  serve
  python3 $P verify --set D1 --out "$OUT" --workers "${WORKERS:-48}"
  python3 $P verify --set D2 --out "$OUT" --workers "${WORKERS:-48}"
}

case $MODE in
  extract) extract ;;
  verify) verify ;;
  finalize) python3 $P finalize --out "$OUT" ;;
  all) extract; verify; python3 $P finalize --out "$OUT" ;;
  stop) stop_vllm 8001 ;;
  *) echo "MODE: extract | verify | finalize | all | stop"; exit 1 ;;
esac
