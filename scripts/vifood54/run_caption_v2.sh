#!/usr/bin/env bash
# Caption v3 cho tập train (loss LLM B5 / OV-W), quy trình chọn sau audit 150 ảnh (sessions/2026-11-16_caption_v3.md):
#   describe  LLaVA-OV 7B mô tả từng món (màu, thành phần, hình thức, topping, cách bày) + bối cảnh, prompt không có ví dụ
#             chép được vào ảnh
#   verify    Gemma 12B (model KHÁC) chấm P(yes) TỪNG cụm, có tên món làm ngữ cảnh; ngưỡng áp ở compose
#   compose   ghép câu theo mẫu từ nhãn (tên, số lượng, vị trí) + cụm qua kiểm chứng
#   rewrite   Gemma chỉ đọc văn bản, viết lại thành đoạn tự nhiên; bản không qua kiểm tra (thêm từ, rơi chi tiết, sai tên món)
#             giữ caption mẫu
#   translate --skip: chép sang annotations_en/vlm_captions.jsonl (train chỉ dùng bản Anh)
# Chạy nửa đầu (N_HALF ảnh) trọn vẹn trước -> dùng được ngay; rồi mới mô tả/kiểm chứng phần còn lại. Mỗi bước bỏ qua ảnh đã
# xong nên dừng / chạy tiếp được. Model 4-bit vì GPU dùng chung: chờ GPU trống trước mỗi bước, lỗi (vd. OOM) thì chạy lại.
#   tmux new -d -s training -n capv3 'bash scripts/vifood54/run_caption_v2.sh'
#   ONLY_HALF=1 bash scripts/vifood54/run_caption_v2.sh      # dừng sau nửa đầu
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096  # CIFS: "Too many open files"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
PY=${PY:-/home/atin/miniconda/envs/gemma_env/bin/python}
M1=${M1:-$ROOT/huggingface/llava-onevision-qwen2-7b-ov-hf}   # mô tả
M2=${M2:-$ROOT/huggingface/gemma-4-12B-it}                   # kiểm chứng + viết lại (phải khác M1)
N_HALF=${N_HALF:-1569}
LOG=$ROOT/llmdet_vietnamese_food/work_dirs/vifood54_caption_v3.log
CAP=$ROOT/scripts/vifood54/captions/caption_v2.py
RAW=$ROOT/grounding_data/vifood54/annotations_en/vlm_captions.jsonl
export PYTORCH_ALLOC_CONF=expandable_segments:True
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
wait_gpu() {  # GPU dùng chung: chờ tới khi trống >= $1 MiB (không giới hạn thời gian, báo mỗi 30 phút)
  local m=0
  until [ "$(free_mb)" -ge "$1" ]; do
    [ $((m % 30)) = 0 ] && echo "$(date '+%F %H:%M') chờ GPU: trống $(free_mb) MiB, cần $1 MiB" | tee -a "$LOG"
    sleep 60; m=$((m + 1))
  done
}
step() {  # step <tên> <MiB cần> <lệnh...>: chờ GPU, chạy; lỗi (vd. OOM khi người khác chiếm GPU) thì chờ rồi chạy tiếp
  local name=$1 need=$2; shift 2
  local t0=$(date +%s)
  for try in 1 2 3 4 5 6; do
    [ "$need" -gt 0 ] && wait_gpu "$need"
    echo "$(date '+%F %H:%M') BẮT ĐẦU $name (lần $try)" | tee -a "$LOG"
    if "$@" 2>&1 | grep --line-buffered -v -i 'warn\|Loading weights' | tee -a "$LOG"; then
      echo "$(date '+%F %H:%M') XONG $name sau $(( $(date +%s) - t0 ))s" | tee -a "$LOG"
      return 0
    fi
    echo "$(date '+%F %H:%M') LỖI $name lần $try, chạy tiếp sau 5 phút" | tee -a "$LOG"
    sleep 300
  done
  echo "$(date '+%F %H:%M') DỪNG: $name lỗi 6 lần" | tee -a "$LOG"; exit 1
}
DESC_MB=7800; VER_MB=12000

finish() {  # compose + rewrite + chép sang vlm_captions.jsonl cho mọi ảnh đã kiểm chứng
  step "compose ($1)" 0 "$PY" -u "$CAP" compose
  step "rewrite ($1)" $VER_MB "$PY" -u "$CAP" rewrite --model "$M2" --load-4bit
  rm -f "$RAW"  # translate --skip bỏ qua ảnh đã có trong RAW -> xóa để lấy bản mới nhất
  step "translate --skip ($1)" 0 "$PY" -u "$CAP" translate --skip
  "$PY" "$CAP" audit | tee -a "$LOG" >/dev/null
  "$PY" "$CAP" stats | tee -a "$LOG"
}

step "describe nửa đầu" $DESC_MB "$PY" -u "$CAP" describe --model "$M1" --load-4bit --upto "$N_HALF"
step "verify nửa đầu"   $VER_MB  "$PY" -u "$CAP" verify   --model "$M2" --load-4bit
finish "nửa đầu"
echo "$(date '+%F %H:%M') CAPV3_HALF_DONE" | tee -a "$LOG"
[ "${ONLY_HALF:-0}" = 1 ] && exit 0

step "describe nửa sau" $DESC_MB "$PY" -u "$CAP" describe --model "$M1" --load-4bit
step "verify nửa sau"   $VER_MB  "$PY" -u "$CAP" verify   --model "$M2" --load-4bit
finish "cả tập"
echo "$(date '+%F %H:%M') CAPV3_DONE" | tee -a "$LOG"
