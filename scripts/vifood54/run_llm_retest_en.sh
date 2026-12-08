#!/usr/bin/env bash
# Kiểm tra lại nhánh LLM của LLMDet trên ViFood-54 (tiếng Anh), chạy được trên 1 × RTX 3090 24 GB.
# Kế hoạch, dự đoán, quy tắc quyết định: sessions/PLAN_LLM_RETEST.md
#
#   bash scripts/vifood54/run_llm_retest_en.sh check   # kiểm tra file cần có (không dùng GPU)
#   bash scripts/vifood54/run_llm_retest_en.sh b0      # R1: zero-shot MM-GDINO vs LLMDet, 54 tên EN (~30 phút)
#   bash scripts/vifood54/run_llm_retest_en.sh b1l     # R2: B1-L-EN = B1-EN khởi tạo từ LLMDet (~3,5-4 giờ)
#   bash scripts/vifood54/run_llm_retest_en.sh smoke   # 40 iter B5b_fl_lr: VRAM + loss không NaN với lr cao (~10 phút)
#   bash scripts/vifood54/run_llm_retest_en.sh b1lr    # F: B1-EN y hệt nhưng tắt auto_scale_lr (lr đúng dự định) (~8,5 giờ trên 191)
#   bash scripts/vifood54/run_llm_retest_en.sh ctl     # R3a: đối chứng B3b-EN, lr đúng, KHÔNG LLM (~3 giờ)
#   bash scripts/vifood54/run_llm_retest_en.sh b5      # R3b: B5b, căn chỉnh khóa LoRA + lr đúng (~5-6 giờ)
#   bash scripts/vifood54/run_llm_retest_en.sh b5fl    # R4 (tùy chọn): B5b khóa LoRA, lr cũ -> tách tác dụng của riêng bước căn chỉnh
#   bash scripts/vifood54/run_llm_retest_en.sh eval    # gộp bảng: EVAL_LLM_RETEST_EN.md
#   bash scripts/vifood54/run_llm_retest_en.sh all     # check -> b0 -> b1l -> smoke -> ctl -> b5 -> eval
# Mọi bước bỏ qua phần đã có kết quả, chạy lại được sau khi bị ngắt. Gợi ý:
#   tmux new -d -s retest 'bash scripts/vifood54/run_llm_retest_en.sh all 2>&1 | tee llmdet_vietnamese_food/work_dirs/llm_retest.log'
set -euo pipefail
ulimit -n 65535 2>/dev/null || ulimit -n 4096
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
S=$ROOT/scripts/vifood54
A=$ROOT/grounding_data/vifood54/annotations_en
L=$ROOT/llmdet_vietnamese_food
W=work_dirs
export PYTORCH_ALLOC_CONF=expandable_segments:True
best() { ls "$1"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1; }

check() {
  local miss=0 f
  for f in "$A/instances_test.json" "$A/instances_val.json" "$A/label_map.json" \
           "$A/train_od_rfs.jsonl" "$A/train_vg_cap_rfs.jsonl" "$A/val_vg_cap.jsonl" "$A/test_vg_cap.jsonl" \
           "$A/train_od_rfs_lmm.jsonl" "$A/train_vg_cap_rfs_lmm.jsonl" \
           "$A/train_od_rfs_lmm_v2.jsonl" "$A/train_vg_cap_rfs_lmm_v2.jsonl" \
           "$ROOT/huggingface/bert-base-uncased/config.json" \
           "$ROOT/huggingface/my_llava-onevision-qwen2-0.5b-ov-2/config.json" \
           "$ROOT/huggingface/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth" \
           "$L/$W/vifood54_b1_od_en/best_coco_bbox_mAP_iter_16000.pth" \
           "$L/$W/vifood54_en_test_b1/preds.pkl" "$L/$W/vifood54_en_test_b3b/preds.pkl"; do
    if [ -e "$f" ]; then echo "  ok    ${f#$ROOT/}"; else echo "  THIẾU ${f#$ROOT/}"; miss=1; fi
  done
  if [ -n "$(best "$L/$W/vifood54_b3b_ft_en")" ]; then echo "  ok    checkpoint B3b-EN"; else echo "  THIẾU checkpoint B3b-EN ($W/vifood54_b3b_ft_en)"; miss=1; fi
  if [ -e "$ROOT/huggingface/llmdet/llmdet_swin_t_det.pth" ] || [ -e "$ROOT/huggingface/llmdet/tiny.pth" ]; then
    echo "  ok    checkpoint LLMDet"
  else
    echo "  THIẾU huggingface/llmdet/tiny.pth  -> huggingface-cli download fushh7/LLMDet tiny.pth --local-dir huggingface/llmdet"
    miss=1
  fi
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "  (không đọc được nvidia-smi)"
  [ $miss = 0 ] && echo "check: đủ file" || { echo "check: còn thiếu file, xem sessions/PLAN_LLM_RETEST.md mục 2"; return 1; }
}

b0()  { ONLY_B0=1 bash "$S/run_llmdet_base_en.sh"; }
b1l() { bash "$S/run_llmdet_base_en.sh"; }
smoke() { SMOKE=1 ALIGN_FREEZE_LORA=1 LR_FIX=1 bash "$S/run_b5_v2_en.sh" b; }
b5()   { ALIGN_FREEZE_LORA=1 LR_FIX=1 bash "$S/run_b5_v2_en.sh" b; }
b5fl() { ALIGN_FREEZE_LORA=1 bash "$S/run_b5_v2_en.sh" b; }

b1lr() {  # F: công thức B1-EN (MM-GDINO, 16k iter) với lr hiệu dụng = lr danh nghĩa 5e-5 (thay vì 6,25e-6)
  cd "$L"
  local cfg=configs/grounding_dino_swin_t_vifood54_b1_od_en.py
  local wd=$W/vifood54_b1_od_en_lrfix${SEED:+_s$SEED} out=$W/vifood54_en_test_b1_lrfix${SEED:+_s$SEED}
  local opt=(auto_scale_lr.enable=False); [ -n "${SEED:-}" ] && opt+=(randomness.seed="$SEED")
  [ "${LEAN_CKPT:-0}" = 1 ] && opt+=(default_hooks.checkpoint.save_optimizer=False)
  [ -f "$wd/iter_16000.pth" ] || python mmdet_train.py "$cfg" --work-dir "$wd" --amp --cfg-options "${opt[@]}" \
    || echo "!! b1lr: train dừng sớm, dùng checkpoint đã lưu"
  local bst; bst=$(best "$wd"); [ -n "$bst" ] || { echo "không có checkpoint B1-EN-lr"; return 1; }
  [ -f "$out/preds.pkl" ] || python mmdet_test.py "$cfg" "$bst" --work-dir "$out" --out "$out/preds.pkl"
  cd "$ROOT"
}

ctl() {  # B3b-EN y hệt (khởi tạo B1-EN, 8.000 iter, cùng dữ liệu) nhưng tắt auto_scale_lr; ${SEED} tùy chọn
  cd "$L"
  local cfg=configs/grounding_dino_swin_t_vifood54_b3b_ft_en.py tcfg=configs/grounding_dino_swin_t_vifood54_b1_od_en.py
  local b1=$W/vifood54_b1_od_en/best_coco_bbox_mAP_iter_16000.pth
  local wd=$W/vifood54_b3b_ft_en_lrfix${SEED:+_s$SEED} out=$W/vifood54_en_test_b3b_lrfix${SEED:+_s$SEED}
  local opt=(load_from="$b1" auto_scale_lr.enable=False)
  [ -n "${SEED:-}" ] && opt+=(randomness.seed="$SEED")
  [ "${LEAN_CKPT:-0}" = 1 ] && opt+=(default_hooks.checkpoint.save_optimizer=False)
  [ -f "$wd/iter_8000.pth" ] || python mmdet_train.py "$cfg" --work-dir "$wd" --amp --cfg-options "${opt[@]}" \
    || echo "!! ctl: train dừng sớm, dùng checkpoint đã lưu"
  local bst; bst=$(best "$wd"); [ -n "$bst" ] || { echo "không có checkpoint đối chứng"; return 1; }
  [ -f "$out/preds.pkl" ] || python mmdet_test.py "$tcfg" "$bst" --work-dir "$out" --out "$out/preds.pkl"
  local last; last=$(ls -t "$wd"/iter_*.pth | head -1)
  [ -f "${out}_last/preds.pkl" ] || python mmdet_test.py "$tcfg" "$last" --work-dir "${out}_last" --out "${out}_last/preds.pkl"
  cd "$ROOT"
}

evalall() {
  cd "$ROOT"
  local P=llmdet_vietnamese_food/$W ARGS=() x
  for x in "B1_EN vifood54_en_test_b1" "B0_MMGDINO_EN vifood54_en_test_b0_mmgdino" "B0_LLMDet_EN vifood54_en_test_b0_llmdet" \
           "B1_L_EN vifood54_en_test_b1_llmdet" "B1_EN_lr vifood54_en_test_b1_lrfix" "B3b_EN vifood54_en_test_b3b" "B5b_best vifood54_en_test_b5v2b_best" \
           "B3b_EN_lr vifood54_en_test_b3b_lrfix" "B3b_EN_lr_last vifood54_en_test_b3b_lrfix_last" \
           "B5b_fl_lr_best vifood54_en_test_b5v2bfllr_best" "B5b_fl_lr_last vifood54_en_test_b5v2bfllr_last" \
           "B5b_fl_best vifood54_en_test_b5v2bfl_best" "B5b_fl_last vifood54_en_test_b5v2bfl_last"; do
    set -- $x
    [ -f "$P/$2/preds.pkl" ] && ARGS+=(--pred "$1=$P/$2/preds.pkl") || true
  done
  [ ${#ARGS[@]} -gt 0 ] || { echo "chưa có preds nào"; return 1; }
  # mỗi cặp cần so: R2 = B1_L_EN vs B1_EN ; R3 = B5b_fl_lr_best vs B3b_EN_lr ; R4 = B5b_fl_best vs B3b_EN
  local bl
  for bl in B1_EN B3b_EN B3b_EN_lr; do
    if printf '%s\n' "${ARGS[@]}" | grep -q "^$bl="; then
      python scripts/vifood54/analyze_eval.py --gt "$A/instances_test.json" "${ARGS[@]}" --baseline "$bl" \
        --bootstrap "${BOOT:-1000}" --out "grounding_data/vifood54/EVAL_LLM_RETEST_EN_vs_${bl}.md"
    fi
  done
  echo "XONG: grounding_data/vifood54/EVAL_LLM_RETEST_EN_vs_*.md (+ EVAL_EN_B5V2BFLLR.md, EVAL_GROUNDING_EN_B5V2BFLLR.md từ bước b5)"
}

case "${1:-}" in
  check) check ;;  b0) b0 ;;  b1l) b1l ;;  b1lr) b1lr ;;  smoke) smoke ;;  ctl) ctl ;;  b5) b5 ;;  b5fl) b5fl ;;  eval) evalall ;;
  all) check && b0 && b1l && smoke && ctl && b5 && evalall ;;
  *) sed -n 2,18p "$0"; exit 1 ;;
esac
