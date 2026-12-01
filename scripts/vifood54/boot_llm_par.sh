#!/bin/bash
# Bootstrap ghép cặp LLM, 3 baseline chạy song song, mỗi cái nhiều tiến trình (kết quả giống bản 1 nhân, cùng seed).
# Dùng: BOOT=1000 WORKERS=5 bash scripts/vifood54/boot_llm_par.sh
cd "$(dirname "$0")/../.."
P=llmdet_vietnamese_food/work_dirs A=grounding_data/vifood54/annotations_en ARGS=()
for x in "B1_EN vifood54_en_test_b1" "B0_MMGDINO_EN vifood54_en_test_b0_mmgdino" "B0_LLMDet_EN vifood54_en_test_b0_llmdet" \
         "B1_L_EN vifood54_en_test_b1_llmdet" "B3b_EN vifood54_en_test_b3b" "B5b_best vifood54_en_test_b5v2b_best" \
         "B3b_EN_lr vifood54_en_test_b3b_lrfix" "B3b_EN_lr_last vifood54_en_test_b3b_lrfix_last" \
         "B5b_fl_lr_best vifood54_en_test_b5v2bfllr_best" "B5b_fl_lr_last vifood54_en_test_b5v2bfllr_last" \
         "B5b_fl_best vifood54_en_test_b5v2bfl_best" "B5b_fl_last vifood54_en_test_b5v2bfl_last"; do
  set -- $x; [ -f "$P/$2/preds.pkl" ] && ARGS+=(--pred "$1=$P/$2/preds.pkl")
done
for bl in B1_EN B3b_EN B3b_EN_lr; do
  python scripts/vifood54/analyze_eval.py --gt "$A/instances_test.json" "${ARGS[@]}" --baseline "$bl" \
    --bootstrap "${BOOT:-1000}" --workers "${WORKERS:-5}" \
    --out "grounding_data/vifood54/EVAL_LLM_RETEST_EN_vs_${bl}.md" > "$P/boot_par_${bl}.log" 2>&1 &
done
wait; echo BOOT_PAR_DONE
