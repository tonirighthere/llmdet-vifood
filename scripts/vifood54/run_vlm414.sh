#!/bin/bash
# Đánh giá mục chọn prompt bằng VLM trên đủ 414 ảnh test (kết quả Gemini: vlm_prompt_test_full.jsonl).
cd "$(dirname "$0")/../../llmdet_vietnamese_food"
C=../grounding_data/vifood54/vlm_prompt_test_full.jsonl; O=../grounding_data/vifood54
run() { [ -f "$O/EVAL_VLM_PROMPT_VARIANTS_414_$2.md" ] || python3 ../scripts/vifood54/eval_vlm_prompt_variants.py --model "$1" \
  --vlm-cache $C --dets work_dirs/vifood54_vlm_414/$2.pkl --out "$O/EVAL_VLM_PROMPT_VARIANTS_414_$2.md"; }
run 'B3b-EN-lr: OD + caption, tìm món theo câu tốt nhất (mặc định)' b3blr
run 'B3b-EN (learning rate cũ)' b3ben
run 'B1-EN-lr: chỉ OD, mAP cao nhất khi prompt là tên món' b1lr10k
echo XONG_VLM414
