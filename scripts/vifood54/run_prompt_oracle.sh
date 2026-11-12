#!/usr/bin/env bash
# Trần của việc chọn prompt (không gọi VLM, không cần API): mAP test của detector với prompt đủ 54 tên (full54) so với
# prompt chỉ gồm các lớp có trong GT của ảnh (oracle). Hiệu oracle − full54 = phần mAP tối đa mà bước "VLM tự khám phá
# món" có thể đem lại. Hàng `vlm` trong file ra trùng full54 vì chưa có kết quả VLM (xem eval_vlm_prompt.py, việc T9).
#   tmux new-window -t =training -n oracle 'bash scripts/vifood54/run_prompt_oracle.sh'
#   WAIT_FREE_MB=0 bash scripts/vifood54/run_prompt_oracle.sh        # không chờ GPU
# GPU dùng chung: chờ tới khi còn trống >= WAIT_FREE_MB (mặc định 6000 MiB, kiểm tra mỗi phút, tối đa WAIT_MAX_MIN phút).
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096  # CIFS: "Too many open files"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LOG=$ROOT/llmdet_vietnamese_food/work_dirs/vifood54_en_prompt_oracle.log
NEED=${WAIT_FREE_MB:-6000}
MAX_MIN=${WAIT_MAX_MIN:-600}
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
for ((m = 0; ; m++)); do
  F=$(free_mb)
  [ "$F" -ge "$NEED" ] && break
  [ "$m" -ge "$MAX_MIN" ] && { echo "HẾT GIỜ CHỜ: GPU chỉ còn trống $F MiB sau $MAX_MIN phút" | tee -a "$LOG"; exit 1; }
  [ $((m % 10)) = 0 ] && echo "$(date +%H:%M) chờ GPU: trống $F MiB, cần $NEED MiB" | tee -a "$LOG"
  sleep 60
done
echo "$(date +%H:%M) bắt đầu: GPU trống $(free_mb) MiB" | tee -a "$LOG"
cd "$ROOT/llmdet_vietnamese_food"
PYTHONPATH=. python ../scripts/vifood54/eval_vlm_prompt.py --no-vlm-call ${LIMIT:+--limit "$LIMIT"} \
  --out "$ROOT/grounding_data/vifood54/EVAL_PROMPT_ORACLE.md" 2>&1 | tee -a "$LOG"
echo "ORACLE_DONE" | tee -a "$LOG"
