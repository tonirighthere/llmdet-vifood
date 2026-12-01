#!/usr/bin/env bash
# CI ghép cặp cho các dòng SigLIP chấm lại tên (v3, name_def): 0,414 (OV-S1-EN) và 0,564 (OV-S1P-EN).
# Cần trước: ov_siglip_rescore.py --save v3:ov_night/siglip_v3_namedef_{s1,s1p}.json (đọc cache SigLIP, không cần GPU).
cd "$(dirname "$0")/../.."
W=llmdet_vietnamese_food/work_dirs G=grounding_data/vifood54
P="--pred OV_S1_EN=$W/vifood54_ov_en_test_s1/preds.pkl --pred OV_S1_EN_SigLIP=$G/ov_night/siglip_v3_namedef_s1.json"
P="$P --pred OV_S1P_EN=$W/vifood54_ov_en_test_s1p/preds.pkl --pred OV_S1P_EN_SigLIP=$G/ov_night/siglip_v3_namedef_s1p.json"
for bl in OV_S1_EN OV_S1P_EN; do
  python scripts/vifood54/eval_ov.py --gt $G/annotations_en/instances_test.json --ov $G/annotations_ov_en/ov_classes.json \
    $P --bootstrap ${BOOT:-300} --baseline $bl --out $G/ov_night/EVAL_OV_SIGLIP_vs_$bl.md > $G/ov_night/boot_siglip_$bl.log 2>&1 &
done
wait; echo BOOT_SIGLIP_DONE
