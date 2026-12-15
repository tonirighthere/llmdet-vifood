#!/bin/bash
# Đánh giá sau các run GPU đợt 2: grounding câu (L1/L2) cho cặp đối chứng caption, và mục VLM trên 414 ảnh.
cd "$(dirname "$0")/../../llmdet_vietnamese_food"
W=work_dirs; A=../grounding_data/vifood54/annotations_en; G=../grounding_data/vifood54
best() { ls "$1"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | sort -V | tail -1; }
CAP=$(best $W/vifood54_b3b_ft_en_fromb1lr); OD=$(best $W/vifood54_b1ft_od_en_fromb1lr)
B1=$W/vifood54_b1_od_en_lr/best_coco_bbox_mAP_iter_10000.pth; B3=$(best $W/vifood54_b3b_ft_en_lrfix)
if [ -n "$CAP" ] && [ -n "$OD" ] && [ ! -f $G/EVAL_GROUNDING_GVHD2.md ]; then
  PYTHONPATH=. python ../scripts/vifood54/eval_grounding.py --lang en --config configs/grounding_dino_swin_t_vifood54_b1_od_en.py \
    --ann $A/test_vg_cap.jsonl --model "B1-EN-lr@10k=$B1" --model "B1ft-EN-lr=$OD" --model "B3b-từ-B1-EN-lr=$CAP" --model "B3b-EN-lr=$B3" \
    --out $G/EVAL_GROUNDING_GVHD2.md --dump $G/grounding_gvhd2_dump.jsonl
fi
bash ../scripts/vifood54/run_vlm414.sh
# CPU: điểm + KTC (theo ảnh và theo nhóm ảnh gốc) cho các run mới
cd ..
P=llmdet_vietnamese_food/work_dirs
[ -f grounding_data/vifood54/EVAL_GVHD2.md ] || python scripts/vifood54/cluster_boot.py --n 1000 --check 0 --workers 6 --only-extra \
  --extra "B1ft-EN-lr=$P/gvhd2_test_odft/preds.pkl" --extra "B3b2-EN-lr=$P/gvhd2_test_capft/preds.pkl" \
  --extra "B1ft-EN-lr (vòng cuối)=$P/gvhd2_test_odft_last/preds.pkl" --extra "B3b2-EN-lr (vòng cuối)=$P/gvhd2_test_capft_last/preds.pkl" \
  --extra "OV-S1P-EN-lr s2=$P/gvhd2_test_s1p2/preds.pkl" --extra "OV-S1P-gốc-EN-lr s2=$P/gvhd2_test_goc2/preds.pkl" \
  --comp "Caption, cùng khởi tạo và ngân sách|B3b2-EN-lr|B1ft-EN-lr|map" \
  --comp "Caption, vòng cuối|B3b2-EN-lr (vòng cuối)|B1ft-EN-lr (vòng cuối)|map" \
  --comp "Huấn luyện tiếp chỉ OD|B1ft-EN-lr|B1-EN-lr@10k|map" \
  --comp "Caption so với điểm xuất phát|B3b2-EN-lr|B1-EN-lr@10k|map" \
  --comp "Seed 2: pseudo-box lr đúng|OV-S1P-EN-lr s2|OV-S1-EN-lr|novel" \
  --comp "Seed 2: pseudo-box lr đúng|OV-S1P-EN-lr s2|OV-S1-EN-lr|base" \
  --comp "Seed 2: lọc SigLIP lr đúng|OV-S1P-EN-lr s2|OV-S1P-gốc-EN-lr s2|novel" \
  --comp "Seed 2: lọc SigLIP lr đúng, bỏ cơm tấm|OV-S1P-EN-lr s2|OV-S1P-gốc-EN-lr s2|novel7" \
  --comp "Seed 2: lọc SigLIP lr đúng|OV-S1P-EN-lr s2|OV-S1P-gốc-EN-lr s2|base" \
  --comp "Hai seed: OV-S1P-EN-lr|OV-S1P-EN-lr s2|OV-S1P-EN-lr|novel" \
  --comp "Lọc SigLIP lr cũ, bỏ cơm tấm|OV-S1P-gốc-EN|OV-S1P-EN|novel7" \
  --out grounding_data/vifood54/EVAL_GVHD2.md --dump grounding_data/vifood54/EVAL_GVHD2.json
echo XONG_GVHD2_EVAL
