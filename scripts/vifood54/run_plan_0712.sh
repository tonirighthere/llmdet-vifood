#!/usr/bin/env bash
# Lịch GPU tới ngày đóng băng 7/12 (server 191, RTX 3090). Kế hoạch đầy đủ: sessions/PLAN_0712.md
# Mỗi việc = 1 lệnh; chạy lại được (bỏ qua phần đã có kết quả).
#   bash scripts/vifood54/run_plan_0712.sh status   # việc nào đã có kết quả
#   bash scripts/vifood54/run_plan_0712.sh A        # đêm 28/11: OV-S1P-EN-goc (pseudo-box bản gốc, không C1-C3)
#   bash scripts/vifood54/run_plan_0712.sh G1       # 29/11: B0-LLMDet zero-shot (~10 phút)
#   bash scripts/vifood54/run_plan_0712.sh B        # 29/11: CI cho các hàng +SigLIP, phân rã lỗi (SigLIP, ít GPU)
#   bash scripts/vifood54/run_plan_0712.sh C        # 29/11: B3b-EN + SigLIP tập đóng, chọn trên val (~1 giờ)
#   bash scripts/vifood54/run_plan_0712.sh D1       # 29/11: pseudo-box vòng 2 (proposer = OV-S1P-EN) + cổng chất lượng
#   bash scripts/vifood54/run_plan_0712.sh G2       # đêm 29/11: B1-L-EN
#   bash scripts/vifood54/run_plan_0712.sh D2       # đêm 30/11: OV-S1P2-EN (chỉ khi D1 qua cổng; không thì chạy F)
#   bash scripts/vifood54/run_plan_0712.sh F        # đêm 1/12: B1-EN với lr đúng dự định
#   bash scripts/vifood54/run_plan_0712.sh G4       # đêm 2/12: B5b, bước căn chỉnh khóa LoRA (đúng paper)
#   bash scripts/vifood54/run_plan_0712.sh seed2    # dự phòng: OV-S1P-EN seed 2 (PTAG=seed2)
#   bash scripts/vifood54/run_plan_0712.sh S1L      # dự phòng (nếu G2 thắng): OV-S1-L-EN
# Chạy đêm: tmux new -d -s plan 'bash scripts/vifood54/run_plan_0712.sh A 2>&1 | tee -a llmdet_vietnamese_food/work_dirs/plan_A.log'
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
S=scripts/vifood54
D=grounding_data/vifood54
EN=$D/annotations_en; OV=$D/annotations_ov_en
W=llmdet_vietnamese_food/work_dirs
OUT=$D/plan_0712; mkdir -p "$OUT"
TEST_CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py
best() { ls "$1"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | head -1; }
export LEAN_CKPT=${LEAN_CKPT:-1}   # mặc định: checkpoint không kèm optimizer (ổ / trên 191 chỉ còn ~6,5 GB)
SIG="--siglip --drop-unlabeled"   # C1-C3 (bản đã train OV-S1P-EN)

task_A() { PTAG=goc PSEUDO_ARGS="" BOOT=1000 bash $S/run_ov_en.sh pseudo; }

task_G1() { bash $S/run_llm_retest_en.sh b0; }

rescore_save() {  # <tên> <preds.pkl> <gt> <text> <md> <biến thể> <json>  (+ lưu cả 'goc' cạnh json)
  python $S/ov_siglip_rescore.py --name "$1" --pred "$2" --gt "$3" --ov "$OV/ov_classes.json" --text "$4" --out "$5" \
    --save "$6:$7" --save "goc:${7%.json}_goc.json"
}

task_B() {  # CI ghép cặp cho mọi hàng +SigLIP (biến thể đã chốt trên val ở đêm 26-27/11), phân rã lỗi novel
  local var; var=$(grep -o 'Biến thể chốt trên val[^*]*\*\*[a-z0-9]*' $D/EVAL_OV_SIGLIP_EN.md 2>/dev/null | grep -o '[a-z0-9]*$' | tail -1)
  var=${var:-v2}; echo "biến thể SigLIP (chốt trên val): $var"
  local ARGS=() rows=$OUT/B_siglip_rows.md m tag t p j
  for m in "OV_S1_EN s1" "OV_S1P_EN s1p" "OV_S1P_EN_goc s1p_goc" "OV_S1P2_EN s1p_r2" "OV_S1P_EN_seed2 s1p_seed2"; do
    set -- $m; p=$W/vifood54_ov_en_test_$2/preds.pkl
    [ -f "$p" ] || continue
    ARGS+=(--pred "$1=$p")
    for t in name name_def; do
      j=$OUT/B_${2}_${t}_${var}.json
      [ -f "$j" ] || rescore_save "$1" "$p" "$EN/instances_test.json" $t "$rows" "$var" "$j"
      ARGS+=(--pred "$1+SigLIP_$t=$j")
    done
    python $S/ov_decompose_novel.py "$EN/instances_test.json" "$p" "$OV/ov_classes.json" > "$OUT/decompose_$2.txt" 2>&1 \
      || echo "!! decompose $2 lỗi (bỏ qua)"
  done
  [ -f $W/vifood54_en_test_b3b/preds.pkl ] && ARGS+=(--pred "B3b_EN*=$W/vifood54_en_test_b3b/preds.pkl")
  python $S/eval_ov.py --gt "$EN/instances_test.json" --ov "$OV/ov_classes.json" "${ARGS[@]}" \
    --bootstrap "${BOOT:-1000}" --baseline OV_S1_EN --out "$OUT/EVAL_OV_EN_CI.md"
  echo "XONG B: $OUT/EVAL_OV_EN_CI.md (hàng chính = SigLIP_name; name_def chỉ là phụ vì không chọn được trên val)"
}

task_C() {  # B3b-EN + SigLIP, tập đóng 54 lớp: chọn (văn bản, biến thể) trên VAL theo mAP54, rồi chấm test 1 lần
  local B3; B3=$(best $W/vifood54_b3b_ft_en); [ -n "$B3" ] || { echo "thiếu checkpoint B3b-EN"; return 1; }
  local vdir=vifood54_en_val_b3b ann=../$EN/instances_val.json
  [ -f "$W/$vdir/preds.pkl" ] || ( cd llmdet_vietnamese_food && python mmdet_test.py "$TEST_CFG" "../$B3" \
      --work-dir "work_dirs/$vdir" --out "work_dirs/$vdir/preds.pkl" \
      --cfg-options test_dataloader.dataset.ann_file=$ann test_evaluator.ann_file=$ann )
  local vmd=$OUT/C_VAL_SIGLIP_CLOSED.md t
  if [ ! -f "$OUT/.C_val_done" ]; then
    rm -f "$vmd"
    for t in name name_def; do
      python $S/ov_siglip_rescore.py --name B3b_EN_val --pred "$W/$vdir/preds.pkl" --gt "$EN/instances_val.json" \
        --ov "$OV/ov_classes.json" --text $t --out "$vmd"
    done
    touch "$OUT/.C_val_done"
  fi
  # quy tắc ghi trước: (text, biến thể) có mAP54 val cao nhất trong v1/v2/v3; nếu không hơn 'goc' quá 0,005 -> ghi "SigLIP không giúp"
  read -r CT CV <<<"$(python - "$vmd" <<'PY'
import sys
r = {}
for l in open(sys.argv[1], encoding='utf-8'):
    if l.startswith('| B3b_EN_val'):
        c = [x.strip() for x in l.split('|')]
        r[(c[2], c[3])] = float(c[6])
goc = max(v for (t, k), v in r.items() if k == 'goc')
(t, k), v = max(((tk, v) for tk, v in r.items() if tk[1] != 'goc'), key=lambda x: x[1])
print(t, k)
print(f'val mAP54: goc={goc:.3f}  tốt nhất {t}/{k}={v:.3f}  -> {"SigLIP giúp" if v > goc + 0.005 else "SigLIP KHÔNG giúp (vẫn chấm test để báo cáo)"}',
      file=sys.stderr)
PY
)"
  [ -n "${CV:-}" ] || { echo "C: không chọn được biến thể từ $vmd"; return 1; }
  echo "C: chốt trên val: text=$CT biến thể=$CV" | tee "$OUT/C_choice.txt"
  local j=$OUT/C_b3b_${CT}_${CV}.json
  [ -f "$j" ] || rescore_save B3b_EN "$W/vifood54_en_test_b3b/preds.pkl" "$EN/instances_test.json" "$CT" "$OUT/C_TEST_SIGLIP_CLOSED.md" "$CV" "$j"
  python $S/analyze_eval.py --gt "$EN/instances_test.json" --pred "B3b_EN=$W/vifood54_en_test_b3b/preds.pkl" \
    --pred "B3b_EN_top40=${j%.json}_goc.json" --pred "B3b_EN+SigLIP=$j" --baseline B3b_EN \
    --bootstrap "${BOOT:-1000}" --out "$OUT/EVAL_EN_B3B_SIGLIP.md"
  echo "XONG C: $OUT/EVAL_EN_B3B_SIGLIP.md"
}

task_D1() {  # sinh pseudo-box vòng 2, KHÔNG train; cổng chất lượng ghi trước (xem PLAN_0712.md)
  local S1P; S1P=$(best $W/vifood54_ov_s1p_od_en); [ -n "$S1P" ] || { echo "thiếu OV-S1P-EN"; return 1; }
  PTAG=r2 PROPOSER="${S1P#llmdet_vietnamese_food/}" PSEUDO_ONLY=1 PSEUDO_ARGS="$SIG" bash $S/run_ov_en.sh pseudo
  python - "$D/PSEUDO_REPORT_siglip.md" "$D/PSEUDO_REPORT_r2.md" <<'PY' | tee "$OUT/D1_gate.txt"
import sys
def tot(p):
    l = [x for x in open(p, encoding='utf-8') if x.startswith('| **tổng**')][0].split('|')
    return float(l[6]), float(l[7])
(p1, r1), (p2, r2) = tot(sys.argv[1]), tot(sys.argv[2])
ok = p2 >= p1 - 0.02 and r2 >= r1 + 0.03
print(f'vòng 1: P={p1:.3f} R={r1:.3f} | vòng 2: P={p2:.3f} R={r2:.3f}')
print('CỔNG: QUA -> đêm 30/11 chạy D2' if ok else 'CỔNG: KHÔNG QUA -> đêm 30/11 chạy F, bỏ D2')
PY
}

task_G2() { bash $S/run_llm_retest_en.sh b1l; }

task_D2() {
  grep -q "QUA -> " "$OUT/D1_gate.txt" 2>/dev/null && ! grep -q "KHÔNG QUA" "$OUT/D1_gate.txt" \
    || { echo "D1 chưa qua cổng ($OUT/D1_gate.txt) -> chạy F thay cho D2"; return 1; }
  local S1P; S1P=$(best $W/vifood54_ov_s1p_od_en)
  PTAG=r2 PROPOSER="${S1P#llmdet_vietnamese_food/}" PSEUDO_ARGS="$SIG" BOOT=1000 bash $S/run_ov_en.sh pseudo
}

task_F()  { bash $S/run_llm_retest_en.sh b1lr && bash $S/run_llm_retest_en.sh eval; }
task_G4() { bash $S/run_llm_retest_en.sh b5fl && bash $S/run_llm_retest_en.sh eval; }
task_seed2() { PTAG=seed2 SEED=2 PSEUDO_ARGS="$SIG" BOOT=1000 bash $S/run_ov_en.sh pseudo; }
task_S1L() { BOOT=1000 bash $S/run_ov_en.sh s1l; }

task_status() {
  local x
  for x in "A $W/vifood54_ov_en_test_s1p_goc/preds.pkl" "G1 $W/vifood54_en_test_b0_llmdet/preds.pkl" \
           "B $OUT/EVAL_OV_EN_CI.md" "C $OUT/EVAL_EN_B3B_SIGLIP.md" "D1 $OUT/D1_gate.txt" \
           "G2 $W/vifood54_en_test_b1_llmdet/preds.pkl" "D2 $W/vifood54_ov_en_test_s1p_r2/preds.pkl" \
           "F $W/vifood54_en_test_b1_lrfix/preds.pkl" "G4 $W/vifood54_en_test_b5v2bfl_best/preds.pkl" \
           "seed2 $W/vifood54_ov_en_test_s1p_seed2/preds.pkl" "S1L $W/vifood54_ov_en_test_s1l/preds.pkl"; do
    set -- $x; [ -e "$2" ] && echo "  [x] $1  $2" || echo "  [ ] $1"
  done
  [ -f "$OUT/D1_gate.txt" ] && tail -1 "$OUT/D1_gate.txt"
  df -h / | tail -1
}

case "${1:-}" in
  A|G1|B|C|D1|G2|D2|F|G4|seed2|S1L|status) "task_$1" ;;
  *) sed -n 2,17p "$0"; exit 1 ;;
esac
