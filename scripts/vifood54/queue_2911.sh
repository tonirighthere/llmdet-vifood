#!/usr/bin/env bash
# Hàng đợi GPU thứ hai (lập 29/11 00:20, sessions/PLAN_CUOI_2026-11-28.md mục 5): chạy SAU hàng đợi q2811 (R2 -> A),
# qua bộ điều phối nhường GPU (rảnh thì chạy, có người cần thì tự dừng rồi train tiếp).
#   tmux new-window -t =training -n polite2 -c /mnt/atin_t2/tuan/SoPSoP 'bash scripts/vifood54/queue_2911.sh'
# Thứ tự: chờ q2811 xong -> R3 smoke + kiểm -> R3a ctl -> R3b b5 (chỉ khi smoke đạt) -> OV-S1P-EN seed 2
#         -> preds val B3b-EN (cho mục C) -> bootstrap LLM (CPU) -> bootstrap OV (CPU).
# Mọi job đặt BOOT=0 / BOOTSTRAP=0; bootstrap chạy ở 2 lệnh cuối (CPU, không cần nhường GPU).
set -uo pipefail
cd "$(dirname "$0")/../.."
L=llmdet_vietnamese_food/work_dirs
exec python scripts/vifood54/gpu_polite.py --name q2911 -- \
  "until grep -q XONG $L/gpu_polite_q2811.status 2>/dev/null; do sleep 60; done" \
  "BOOT=0 BOOTSTRAP=0 bash scripts/vifood54/run_llm_retest_en.sh smoke > $L/llm_retest_smoke.log 2>&1; bash scripts/vifood54/check_smoke_r3.sh > $L/llm_retest_smoke.check 2>&1" \
  "BOOT=0 bash scripts/vifood54/run_llm_retest_en.sh ctl >> $L/llm_retest_ctl.log 2>&1" \
  "[ -f $L/r3_smoke_ok ] && BOOT=0 BOOTSTRAP=0 bash scripts/vifood54/run_llm_retest_en.sh b5 >> $L/llm_retest_b5.log 2>&1" \
  "bash scripts/vifood54/run_ov_s1p_seed.sh 2 >> $L/ov_s1p_s2.log 2>&1" \
  "cd llmdet_vietnamese_food && V=../grounding_data/vifood54/annotations_en/instances_val.json && { [ -f work_dirs/vifood54_en_val_b3b/preds.pkl ] || python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py work_dirs/vifood54_b3b_ft_en/best_coco_bbox_mAP_iter_7000.pth --work-dir work_dirs/vifood54_en_val_b3b --out work_dirs/vifood54_en_val_b3b/preds.pkl --cfg-options test_dataloader.dataset.ann_file=\$V test_evaluator.ann_file=\$V; } >> work_dirs/b3b_val_preds.log 2>&1" \
  "BOOT=1000 bash scripts/vifood54/run_llm_retest_en.sh eval >> $L/llm_retest_eval.log 2>&1" \
  "BOOT=300 bash scripts/vifood54/eval_ov_night.sh >> grounding_data/vifood54/ov_night/eval_ov_night.log 2>&1"
