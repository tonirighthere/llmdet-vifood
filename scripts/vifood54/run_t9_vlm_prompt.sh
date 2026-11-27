#!/usr/bin/env bash
# T9 — end-to-end: prompt do VLM (Gemini) chọn so với prompt đủ 54 tên và prompt oracle trên 414 ảnh test.
# Gemini hay trả 503/504 thoáng qua, và eval_vlm_prompt.py chỉ lưu kết quả VLM không lỗi, nên chạy nhiều lượt cho tới khi
# đủ ảnh (ảnh đã có kết quả không gọi lại), rồi chạy lượt cuối KHÔNG gọi API để mọi số trong file ra lấy từ cùng một bộ
# kết quả VLM đã lưu (grounding_data/vifood54/vlm_prompt_test.jsonl).
# LƯU Ý: ảnh test được gửi lên Gemini API (rời khỏi máy). Cần API key (vifood54_vlm.load_api_key) và ~2 GB VRAM.
#   tmux new -d -s training 'bash scripts/vifood54/run_t9_vlm_prompt.sh'
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096  # CIFS: "Too many open files"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CACHE=$ROOT/grounding_data/vifood54/vlm_prompt_test.jsonl
LOG=$ROOT/llmdet_vietnamese_food/work_dirs/vifood54_en_t9_vlm_prompt.log
N_IMG=${N_IMG:-414}
export GEMINI_TIMEOUT_S=${GEMINI_TIMEOUT_S:-25} GEMINI_BUDGET_S=${GEMINI_BUDGET_S:-50}
n_ok() {  # số ảnh đã có kết quả VLM không lỗi
  [ -f "$CACHE" ] || { echo 0; return; }
  python -c "
import json, sys
print(len({r['file_name'] for r in map(json.loads, open(sys.argv[1], encoding='utf-8')) if not r.get('error')}))" "$CACHE"
}
cd "$ROOT/llmdet_vietnamese_food"
for pass in 1 2 3 4 5; do
  echo "$(date +%H:%M) lượt $pass: đã có $(n_ok)/$N_IMG ảnh" | tee -a "$LOG"
  PYTHONPATH=. python -u ../scripts/vifood54/eval_vlm_prompt.py --out "/tmp/EVAL_VLM_PROMPT_pass$pass.md" 2>&1 \
    | grep --line-buffered -v 'Warning\|warnings.warn' | grep --line-buffered '^\[vifood54_vlm\]\|^[0-9]*/[0-9]*$' >> "$LOG" || true
  [ "$(n_ok)" -ge "$N_IMG" ] && break
  sleep 60
done
echo "$(date +%H:%M) lượt cuối (không gọi API): $(n_ok)/$N_IMG ảnh có kết quả VLM" | tee -a "$LOG"
PYTHONPATH=. python -u ../scripts/vifood54/eval_vlm_prompt.py --no-vlm-call \
  --out "$ROOT/grounding_data/vifood54/EVAL_VLM_PROMPT.md" 2>&1 | grep --line-buffered -v 'Warning\|warnings.warn' | tail -20 | tee -a "$LOG"
echo "T9_DONE" | tee -a "$LOG"
