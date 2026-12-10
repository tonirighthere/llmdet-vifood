#!/usr/bin/env bash
# Giai đoạn 2 góp ý GVHD trên server 191 (RTX 3090, GPU dùng chung) — xem sessions/PLAN_191_1012.md.
#   tmux new-window -t =training -n gvhd -c <repo> 'bash scripts/vifood54/run_gvhd_191.sh queue'   # cả đêm, nhường GPU
#   bash scripts/vifood54/run_gvhd_191.sh siglip | grounding | ci | pack   # từng bước (queue gọi lần lượt)
# Mọi bước bỏ qua phần đã có kết quả -> chạy lại an toàn (gpu_polite dừng/chạy lại nguyên lệnh).
set -uo pipefail
MODE=${1:?queue | siglip | grounding | ci | pack}
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
W=llmdet_vietnamese_food/work_dirs
G=grounding_data/vifood54
A=$G/annotations_en
OVC=$G/annotations_ov_en/ov_classes.json
OUT=$G/gvhd_191; mkdir -p "$OUT" "$W/gvhd_dumps"
S=scripts/vifood54
CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py
log() { echo "== $(date '+%d/%m %H:%M') $*" | tee -a "$OUT/STATUS.txt"; }
best() { ls "$W"/$1/$2 2>/dev/null | sort -V | tail -1; }   # $1 thư mục, $2 mẫu tên checkpoint

# TÊN | thư mục checkpoint | mẫu | thư mục preds test   (mô hình tập đóng, dùng cho grounding + CI)
CLOSED="
B1_EN_lr|vifood54_b1_od_en_lr|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b1_lr
B3b_EN_lr|vifood54_b3b_ft_en_lrfix|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b3b_lrfix
B5b_fl_lr|vifood54_b5_lmm_en_v2b_frozenlora_lrfix|best_det.pth|vifood54_en_test_b5v2bfllr_best
B1_L_EN|vifood54_b1_llmdet_en|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b1_llmdet
B5ft_EN|vifood54_b5ft_lmm_en|best_det.pth|vifood54_en_test_b5ft
B1_EN|vifood54_b1_od_en|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b1
B3b_EN|vifood54_b3b_ft_en|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b3b
B5b|vifood54_b5_lmm_en_v2b|best_det.pth|vifood54_en_test_b5v2b_best
"

case $MODE in
  queue)
    L=$W/gvhd191
    exec python $S/gpu_polite.py --name gvhd191 -- \
      "bash $S/run_ov_lr.sh b1 >> $L.b1.log 2>&1" \
      "bash $S/run_ov_lr.sh goc >> $L.goc.log 2>&1" \
      "bash $S/run_gvhd_191.sh siglip >> $L.siglip.log 2>&1" \
      "bash $S/run_gvhd_191.sh grounding >> $L.grounding.log 2>&1" \
      "bash $S/run_gvhd_191.sh ci >> $L.ci.log 2>&1" \
      "bash $S/run_gvhd_191.sh pack >> $L.pack.log 2>&1" ;;

  siglip)   # mục 5: v3 + name_def (đã chốt trên val) và name (hàng phụ), OV ở lr đúng
    for t in s1 s1p goc; do
      P=$W/vifood54_ov_en_test_${t}_lr/preds.pkl
      [ -f "$P" ] || { log "siglip: chưa có $P, bỏ qua"; continue; }
      for txt in name_def name; do
        J=$OUT/siglip_v3_${txt}_${t}_lr.json; [ -f "$J" ] && continue
        log "siglip $t-lr ($txt)"; T0=$(date +%s)
        python $S/ov_siglip_rescore.py --name "OV_${t}_lr" --pred "$P" --gt $A/instances_test.json --ov $OVC \
          --text $txt --save "v3:$J" --out "$OUT/EVAL_OV_SIGLIP_EN_lr.md"
        echo "$t-lr $txt: $(( $(date +%s) - T0 )) s / 414 ảnh (lần đầu gồm tính SigLIP; có cache thì gần 0)" >> "$OUT/siglip_time.txt"
      done
    done
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv >> "$OUT/siglip_time.txt" ;;

  grounding)   # mục 7: --dump trên test cho mọi mô hình tập đóng; thêm VAL cho 2 ứng viên app (mục 6)
    while IFS='|' read -r name dir pat _; do
      [ -z "$name" ] && continue
      ck=$(best "$dir" "$pat"); [ -z "$ck" ] && { log "grounding: không có checkpoint $dir"; continue; }
      [ "$name" = B1_EN_lr ] && [ ! -f "$W/$dir/iter_16000.pth" ] && { log "grounding: B1_EN_lr chưa đủ 16k, bỏ qua"; continue; }
      for sp in test val; do
        [ $sp = val ] && [ "$name" != B1_EN_lr ] && [ "$name" != B3b_EN_lr ] && continue
        D=$W/gvhd_dumps/g_${sp}_$name.jsonl; [ -s "$D" ] && continue
        log "grounding $sp $name <- $ck"
        (cd llmdet_vietnamese_food && PYTHONPATH=. python ../$S/eval_grounding.py --lang en --config $CFG \
          --ann ../$A/${sp}_vg_cap.jsonl --model "$name=${ck#llmdet_vietnamese_food/}" --dump "../$D.part" \
          --out "../$OUT/EVAL_GROUNDING_${sp}_$name.md") && mv "$D.part" "$D" || log "!! grounding $sp $name lỗi"
      done
    done <<< "$CLOSED" ;;

  ci)   # mục 7: CI 1.000 mẫu, Δ thực tế (CPU, ~30-60 phút)
    ARGS=()
    while IFS='|' read -r name _ _ out; do
      [ -n "$name" ] && [ -f "$W/$out/preds.pkl" ] && ARGS+=(--pred "$name=$W/$out/preds.pkl")
    done <<< "$CLOSED"
    for x in "B3b_EN_lr_last vifood54_en_test_b3b_lrfix_last" "B5b_fl_lr_last vifood54_en_test_b5v2bfllr_last" \
             "B5b_last vifood54_en_test_b5v2b_last" "B1_EN_lr10k vifood54_en_test_b1_lr_iter10000"; do
      set -- $x; [ -f "$W/$2/preds.pkl" ] && ARGS+=(--pred "$1=$W/$2/preds.pkl")
    done
    log "CI tập đóng (${#ARGS[@]} tham số)"
    python $S/analyze_eval.py --gt $A/instances_test.json "${ARGS[@]}" --baseline B1_EN_lr,B3b_EN_lr,B1_EN,B3b_EN \
      --bootstrap 1000 --out "$OUT/EVAL_CI_CLOSED_EN.md" > "$OUT/ci_closed.log" 2>&1 &
    # OV lr đúng (+ SigLIP), trần B1-EN-lr*; và OV lr cũ (sửa Δ thực tế cho bảng 5.6 / 5.6.1 / 5.6.3)
    OV=(); for t in s1 s1p goc; do P=$W/vifood54_ov_en_test_${t}_lr/preds.pkl; [ -f $P ] && OV+=(--pred "OV_${t}_lr=$P")
      J=$OUT/siglip_v3_name_def_${t}_lr.json; [ -f $J ] && OV+=(--pred "OV_${t}_lr+SigLIP=$J"); done
    OV+=(--pred "B1_EN_lr*=$W/vifood54_en_test_b1_lr/preds.pkl" --pred "B3b_EN_lr*=$W/vifood54_en_test_b3b_lrfix/preds.pkl")
    BL=$(for b in OV_s1_lr OV_s1p_lr OV_goc_lr; do printf '%s\n' "${OV[@]}" | grep -q "^$b=" && echo -n "$b,"; done); BL=${BL%,}
    log "CI OV lr đúng (mốc $BL)"
    python $S/eval_ov.py --gt $A/instances_test.json --ov $OVC "${OV[@]}" --baseline "$BL" --bootstrap 1000 \
      --out "$OUT/EVAL_OV_EN_lr_CI.md" > "$OUT/ci_ov_lr.log" 2>&1 &
    OO=(); for d in "$W"/vifood54_ov_en_test_*/preds.pkl; do s=$(basename "$(dirname "$d")"); s=${s#vifood54_ov_en_test_}
      case $s in *_lr) continue ;; esac; OO+=(--pred "OV_$s=$d"); done
    for j in "$G"/ov_night/siglip_v3_namedef_s1.json "$G"/ov_night/siglip_v3_namedef_s1p.json; do
      [ -f "$j" ] && OO+=(--pred "OV_$(basename "$j" .json | sed 's/siglip_v3_namedef_//')+SigLIP=$j"); done
    OO+=(--pred "B3b_EN*=$W/vifood54_en_test_b3b/preds.pkl")
    log "CI OV lr cũ"
    python $S/eval_ov.py --gt $A/instances_test.json --ov $OVC "${OO[@]}" --baseline OV_s1,OV_s1p --bootstrap 1000 \
      --out "$OUT/EVAL_OV_EN_old_CI.md" > "$OUT/ci_ov_old.log" 2>&1 &
    GD=(); for f in "$W"/gvhd_dumps/g_test_*.jsonl; do [ -s "$f" ] && GD+=(--dump "$f"); done
    [ ${#GD[@]} -gt 0 ] && python $S/grounding_ci.py "${GD[@]}" --baseline B1_EN_lr --out "$OUT/EVAL_GROUNDING_CI_test.md" \
      > "$OUT/ci_grounding.log" 2>&1
    GV=(); for f in "$W"/gvhd_dumps/g_val_*.jsonl; do [ -s "$f" ] && GV+=(--dump "$f"); done
    [ ${#GV[@]} -gt 1 ] && python $S/grounding_ci.py "${GV[@]}" --baseline B3b_EN_lr --out "$OUT/EVAL_GROUNDING_CI_val.md" \
      > "$OUT/ci_grounding_val.log" 2>&1
    wait; log "XONG ci: $(ls $OUT/*.md | wc -l) file md" ;;

  pack)   # gói nhỏ để gửi: md, log, json SigLIP, dump grounding, đường val B1 (không có .pth / preds.pkl)
    Z=$ROOT/gvhd191_results_$(date +%d%m_%H%M).zip
    grep -h "coco/bbox_mAP:" $W/vifood54_b1_od_en_lr/2026*/*.log 2>/dev/null | tail -10 > "$OUT/b1_val_curve.txt" || true
    grep -h "coco/bbox_mAP:" $W/vifood54_ov_goc_od_en_lr/2026*/*.log 2>/dev/null | tail -10 > "$OUT/goc_val_curve.txt" || true
    ls $W/vifood54_b1_od_en_lr/best_* $W/vifood54_ov_goc_od_en_lr/best_* 2>/dev/null > "$OUT/best_ckpts.txt"
    zip -qr "$Z" "$OUT" $W/gvhd_dumps $W/gvhd191.*.log $W/gpu_polite_gvhd191.* 2>/dev/null
    log "đã gói $Z ($(du -h "$Z" | cut -f1)) -> tải lên Drive / gửi Trường" ;;
  *) echo "MODE: queue | siglip | grounding | ci | pack"; exit 1 ;;
esac
