#!/usr/bin/env bash
# Sinh caption tiếng Anh cho VinaFood21 (bước 0, sessions/2026-11-21_vinafood21_step0.md) rồi zip bàn giao.
#   tmux new-window -t =training -n vf21 'bash scripts/vifood54/run_vinafood21_caption.sh'
# Dừng / chạy lại được: caption bỏ qua ảnh đã có trong captions_en.jsonl. OOM (GPU dùng chung) -> chờ rồi chạy tiếp.
set -uo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
PY=${PY:-/home/atin/miniconda/envs/gemma_env/bin/python}
M1=${M1:-$ROOT/huggingface/llava-onevision-qwen2-7b-ov-hf}
S=$ROOT/scripts/vifood54/captions/vinafood21_captions.py
LOG=$ROOT/llmdet_vietnamese_food/work_dirs/vinafood21_caption.log
export PYTORCH_ALLOC_CONF=expandable_segments:True
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
for try in 1 2 3 4 5 6 7 8; do
  until [ "$(free_mb)" -ge 9000 ]; do echo "$(date '+%F %H:%M') chờ GPU: trống $(free_mb) MiB" >>"$LOG"; sleep 300; done
  echo "$(date '+%F %H:%M') BẮT ĐẦU caption (lần $try)" | tee -a "$LOG"
  if "$PY" -u "$S" caption --model "$M1" --load-4bit --batch "${BATCH:-8}" 2>&1 \
      | grep --line-buffered -v -i 'warn\|Loading weights' | tee -a "$LOG"; then
    echo "$(date '+%F %H:%M') XONG caption" | tee -a "$LOG"
    "$PY" "$S" stats | tee -a "$LOG"
    "$PY" "$S" pack | tee -a "$LOG"
    echo "$(date '+%F %H:%M') VF21_DONE" | tee -a "$LOG"; exit 0
  fi
  echo "$(date '+%F %H:%M') LỖI lần $try, chạy lại sau 5 phút" | tee -a "$LOG"; sleep 300
done
echo "$(date '+%F %H:%M') DỪNG: lỗi 8 lần" | tee -a "$LOG"; exit 1
