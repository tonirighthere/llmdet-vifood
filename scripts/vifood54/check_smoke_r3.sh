#!/usr/bin/env bash
# Kiểm smoke R3 (B5b khóa LoRA + lr đúng, 40 iter mỗi bước) theo sessions/PLAN_LLM_RETEST.md mục 4.2:
#   - bước căn chỉnh in "freeze_lora: khóa ...M tham số LoRA";
#   - cả 2 bước chạy tới iter 40, không loss nào (loss, loss_lmm_image, d1.loss_lmm_region...) là nan/inf
#     (grad_norm nan ở vài iter đầu là bình thường với AMP, không tính);
#   - memory < 23000 MB.
# Đạt -> tạo file đánh dấu work_dirs/r3_smoke_ok (R3a/R3b trong hàng đợi chỉ chạy khi có file này).
# Không đạt -> exit 1, KHÔNG tự hạ lr (theo plan LLM), báo Trường.
#   bash scripts/vifood54/check_smoke_r3.sh [log stdout của smoke]
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
W=${CHECK_W:-$ROOT/llmdet_vietnamese_food/work_dirs}   # CHECK_W: chỉ dùng khi thử script
OUT=${1:-$W/llm_retest_smoke.log}
MARK=$W/r3_smoke_ok
rm -f "$MARK"
fail() { echo "SMOKE R3 KHÔNG ĐẠT: $*"; exit 1; }

grep -q "freeze_lora: khóa" "$OUT" 2>/dev/null || fail "không thấy dòng 'freeze_lora: khóa' trong $OUT"
for d in vifood54_b5_align_en_frozenlora_lrfix_smoke vifood54_b5_lmm_en_v2b_frozenlora_lrfix_smoke; do
  L=$(ls -t "$W/$d"/2*/2*.log 2>/dev/null | head -1)
  [ -n "$L" ] || fail "không có log trong $W/$d"
  grep -Eq "Iter\(train\) \[ *40/40\]" "$L" || fail "$d chưa chạy tới iter 40"
  bad=$(grep "Iter(train)" "$L" | grep -oE "[A-Za-z0-9_.]*loss[A-Za-z0-9_.]*: (nan|inf|-inf)" | sort -u | head -5)
  [ -z "$bad" ] || fail "$d có loss không hữu hạn: $bad"
  mem=$(grep "Iter(train)" "$L" | grep -oE "memory: [0-9]+" | awk '{print $2}' | sort -n | tail -1)
  [ -n "$mem" ] && [ "$mem" -lt 23000 ] || fail "$d memory ${mem:-?} MB (cần < 23000)"
  echo "ok  $d: iter 40, loss hữu hạn, memory tối đa $mem MB"
done
grep -o "freeze_lora: khóa[^\n]*" "$OUT" | head -1
date '+%F %T' > "$MARK"
echo "SMOKE R3 ĐẠT -> $MARK"
