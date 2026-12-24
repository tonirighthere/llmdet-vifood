#!/usr/bin/env bash
# Giai đoạn 2 góp ý GVHD trên Colab (sau setup_colab.sh). Mọi kết quả nhỏ ghi lên Drive: $RES.
#   bash scripts/vifood54/colab/run_gvhd_colab.sh check      # kiểm checkpoint / dữ liệu có đủ chưa (vài giây)
#   bash scripts/vifood54/colab/run_gvhd_colab.sh infer      # mục 7: preds.pkl test cho các checkpoint (~3 phút/mô hình L4)
#   bash scripts/vifood54/colab/run_gvhd_colab.sh siglip     # mục 5: SigLIP v3 (name_def + name) cho OV-S1-EN-lr, OV-S1P-EN-lr
#   bash scripts/vifood54/colab/run_gvhd_colab.sh grounding  # mục 7: grounding có --dump (~20 phút/mô hình L4)
#   bash scripts/vifood54/colab/run_gvhd_colab.sh ci         # mục 7: CI 1.000 mẫu (CPU, ~30-40 phút)
#   bash scripts/vifood54/colab/run_gvhd_colab.sh b1         # mục 3: train tiếp B1-EN-lr 10k -> 16k (~3 h L4), test, grounding
# Đợt 2 (sau khi có vifood54_handoff_data_and_preds.zip):
#   data2   giải nén CHỈ phần cần (annotations_ov_en gồm pseudo_goc, preds OV/EN cũ, ov_night) từ zip 16 GB
#   goc     mục 4: OV-S1P-gốc-EN-lr 16k (~4,5 h L4) -> test -> dets; sau đó chạy 'siglip' rồi 'ci'
#   val     mục 6: grounding trên VAL cho B1-EN-lr16k và B3b-EN-lr (chọn mô hình cho app)
#   vlm57   mục 6: chạy lại mục 5.7 (prompt do VLM chọn) bằng cache Gemini cho 2 mô hình trên, không gọi API
#   ci_old  mục 7: CI 1.000 mẫu cho bảng OV lr cũ (OV-S1P 2 seed, gốc cũ, OV-W, SigLIP cũ)
#   app     chạy demo trên Colab, link công khai *.gradio.live (GEMINI_API_KEY lấy từ Colab Secrets trong notebook)
#   bench   kiểm tra demo không giao diện: checkpoint, độ trễ + VRAM detector / SigLIP, 6 ảnh ví dụ, dự phòng Gemini (~5 phút)
# Chạy lại một mode là an toàn: bước nào đã có kết quả thì bỏ qua.
set -euo pipefail
MODE=${1:?check | infer | siglip | grounding | ci | b1 | data2 | goc | val | vlm57 | ci_old | bench | app}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
VDRIVE=${VDRIVE:-/content/drive/MyDrive/vifood}
RES=${RES:-$VDRIVE/results_gvhd}
mkdir -p "$RES"/{dets,grounding,logs}
W=llmdet_vietnamese_food/work_dirs
G=grounding_data/vifood54
A=$G/annotations_en
OVC=$G/annotations_ov_en/ov_classes.json
CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py   # mọi mô hình test bằng config B1-EN (B5 đã bỏ nhánh LLM)
S=scripts/vifood54
log() { echo; echo "== $(date +%H:%M:%S) $*"; }

# TÊN | thư mục checkpoint (trong work_dirs) | mẫu tên file | thư mục test | nhóm (closed / ov)
MODELS="
B1_EN_lr10k|vifood54_b1_od_en_lr|best_coco_bbox_mAP_iter_10000.pth|vifood54_en_test_b1_lr_iter10000|closed
B3b_EN_lr|vifood54_b3b_ft_en_lrfix|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b3b_lrfix|closed
B5b_fl_lr|vifood54_b5_lmm_en_v2b_frozenlora_lrfix|best_det.pth|vifood54_en_test_b5v2bfllr_best|closed
B5ft_EN|vifood54_b5ft_lmm_en|best_det.pth|vifood54_en_test_b5ft|closed
B1_L_EN|vifood54_b1_llmdet_en|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b1_llmdet|closed
B1_EN|vifood54_b1_od_en|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b1|closed
B3b_EN|vifood54_b3b_ft_en|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b3b|closed
OV_S1_EN_lr|vifood54_ov_s1_od_en_lr|best_coco_bbox_mAP_iter_*.pth|vifood54_ov_en_test_s1_lr|ov
OV_S1P_EN_lr|vifood54_ov_s1p_od_en_lr|best_coco_bbox_mAP_iter_*.pth|vifood54_ov_en_test_s1p_lr|ov
B1_EN_lr16k|vifood54_b1_od_en_lr_16k|best_coco_bbox_mAP_iter_*.pth|vifood54_en_test_b1_lr|closed
"
# số đã báo cáo (để phát hiện checkpoint / config nhầm): mAP 54 lớp trên test
declare -A EXPECT=([B1_EN_lr10k]=0.520 [B3b_EN_lr]=0.438 [OV_S1_EN_lr]=0.460 [OV_S1P_EN_lr]=0.525 [B1_EN]=0.384 [B3b_EN]=0.387)

ckpt_of() {  # $1 thư mục, $2 mẫu -> đường dẫn tuyệt đối (rỗng nếu không có)
  local d=$ROOT/$W/$1
  [ "$1" = vifood54_b1_od_en_lr_16k ] && d=${LR_WD:-/content/runs/vifood54_b1_od_en_lr}
  ls $d/$2 2>/dev/null | sort -V | tail -1 || true   # nhiều best -> iter lớn nhất
}
each_model() {  # gọi "$@" NAME CKPT OUT GROUP cho mọi mô hình có checkpoint
  local line name dir pat out grp ck
  while IFS='|' read -r name dir pat out grp; do
    [ -z "$name" ] && continue
    ck=$(ckpt_of "$dir" "$pat")
    [ -z "$ck" ] && { echo "  (bỏ qua $name: không có checkpoint $dir/$pat)"; continue; }
    [ "$name" = B1_EN_lr16k ] && [ ! -f "$(dirname "$ck")/iter_16000.pth" ] && { echo "  (bỏ qua $name: chưa train xong)"; continue; }
    "$@" "$name" "$ck" "$out" "$grp"
  done <<< "$MODELS"
}

to_dets() {  # preds.pkl -> dets json gọn trên Drive (12 MB) + in mAP để so với số đã báo cáo
  python - "$1" "$2" "${EXPECT[$1]:-}" "$A/instances_test.json" "$RES/dets/$1.json" <<'PY'
import json, sys, contextlib, io
sys.path.insert(0, 'scripts/vifood54')
from analyze_eval import load_dets, coco_eval
from pycocotools.coco import COCO
name, pkl, exp, gt, out = sys.argv[1:]
d = load_dets(pkl)
for x in d:
    x['bbox'] = [round(v, 2) for v in x['bbox']]; x['score'] = round(x['score'], 5)
json.dump(d, open(out, 'w'))
with contextlib.redirect_stdout(io.StringIO()):
    g = COCO(gt)
m = coco_eval(g, d).stats[0]
msg = f'{name}: mAP54 test {m:.3f}'
if exp:
    msg += f' (báo cáo {exp})' + ('' if abs(m - float(exp)) <= 0.002 else '  !! LỆCH — kiểm tra checkpoint/config')
print(msg)
PY
}

infer_one() {
  local name=$1 ck=$2 out=$W/$3
  if [ ! -f "$out/preds.pkl" ]; then
    log "test $name <- $ck"
    (cd llmdet_vietnamese_food && python mmdet_test.py "$CFG" "$ck" --work-dir "../$out" --out "../$out/preds.pkl") \
      > "$RES/logs/test_$name.log" 2>&1 || { echo "!! test $name lỗi, xem $RES/logs/test_$name.log"; tail -5 "$RES/logs/test_$name.log"; return 0; }
  fi
  [ -f "$RES/dets/$name.json" ] || to_dets "$name" "$out/preds.pkl" | tee -a "$RES/logs/sanity.txt"
}

grounding_one() {
  local name=$1 ck=$2 grp=$4 dump=$RES/grounding/g_$1.jsonl
  [ "$grp" = closed ] || return 0
  [ -s "$dump" ] && { echo "  (đã có grounding $name)"; return 0; }
  log "grounding $name (~20 phút trên L4)"
  (cd llmdet_vietnamese_food && PYTHONPATH=. python ../$S/eval_grounding.py --lang en --config "$CFG" \
    --ann "../$A/test_vg_cap.jsonl" --model "$name=$ck" --dump "$dump.part" \
    --out "$RES/grounding/EVAL_GROUNDING_$name.md") > "$RES/logs/grounding_$name.log" 2>&1 \
    && mv "$dump.part" "$dump" || { echo "!! grounding $name lỗi"; tail -5 "$RES/logs/grounding_$name.log"; }
}

case $MODE in
  check)
    python -c "import torch;print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG CÓ')"
    for f in $A/instances_val.json $A/instances_test.json $A/test_vg_cap.jsonl $OVC \
             huggingface/bert-base-uncased/config.json; do
      [ -e "$f" ] && echo "  ok  $f" || echo "  !!  thiếu $f"
    done
    echo "  ảnh: $(find grounding_data/vifood54/images vifood_2999_extracted -name '*.jpg' 2>/dev/null | wc -l) (cần 3956)"
    each_model bash -c 'echo "  ok  $0 -> $1"'
    ;;
  infer) each_model infer_one; cat "$RES/logs/sanity.txt" ;;
  siglip)
    [ -f huggingface/siglip-so400m-patch14-384/model.safetensors ] || { echo "!! chạy setup với NEED_SIGLIP=1 trước"; exit 1; }
    for t in s1 s1p goc; do
      case $t in s1) N=OV_S1_EN_lr ;; s1p) N=OV_S1P_EN_lr ;; goc) N=OV_goc_EN_lr ;; esac
      P=$W/vifood54_ov_en_test_${t}_lr/preds.pkl
      [ -f "$P" ] || { echo "  (bỏ qua $N: chưa có $P)"; continue; }
      for txt in name_def name; do
        J=$RES/dets/${N}+SigLIP_$txt.json
        [ -f "$J" ] && continue
        log "SigLIP $N ($txt)"; T0=$(date +%s)
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /tmp/vram_$$.txt 2>/dev/null & VP=$!
        python $S/ov_siglip_rescore.py --name "$N" --pred "$P" --gt $A/instances_test.json --ov $OVC --text $txt \
          --save "v3:$J" --out "$RES/EVAL_OV_SIGLIP_EN_lr.md" 2>&1 | tail -4
        kill $VP 2>/dev/null; VMAX=$(sort -n /tmp/vram_$$.txt | tail -1)
        echo "$N $txt: $(( $(date +%s) - T0 )) s cho 414 ảnh, VRAM đỉnh ${VMAX:-?} MiB (lần đầu = gồm nạp SigLIP + tính; có cache thì gần 0)" | tee -a "$RES/logs/siglip_time.txt"
      done
    done
    nvidia-smi --query-gpu=memory.used --format=csv | tee -a "$RES/logs/siglip_time.txt" ;;
  grounding) each_model grounding_one; ls -la "$RES/grounding" ;;
  ci)
    [ -d "$RES/old_dets" ] || { [ -f "$VDRIVE/data/vifood54_old_dets.zip" ] && unzip -q -o "$VDRIVE/data/vifood54_old_dets.zip" -d "$RES/old_dets"; } || true
    D=$RES/dets; O=$RES/old_dets
    B1=B1_EN_lr10k; [ -f $D/B1_EN_lr16k.json ] && B1=B1_EN_lr16k
    ARGS=()
    for n in $B1 B3b_EN_lr B5b_fl_lr B5ft_EN B1_L_EN; do [ -f $D/$n.json ] && ARGS+=(--pred "$n=$D/$n.json"); done
    for n in B1_EN B3b_EN B5b_best B5b_last; do
      if [ -f $D/$n.json ]; then ARGS+=(--pred "$n=$D/$n.json"); elif [ -f $O/$n.json ]; then ARGS+=(--pred "$n=$O/$n.json"); fi
    done
    log "CI tập đóng (mốc $B1, B3b_EN_lr, B1_EN, B3b_EN)"
    python $S/analyze_eval.py --gt $A/instances_test.json "${ARGS[@]}" --baseline "$B1,B3b_EN_lr,B1_EN,B3b_EN" \
      --bootstrap 1000 --out "$RES/EVAL_CI_CLOSED_EN_all.md" > "$RES/logs/ci_closed.log" 2>&1 &
    OVA=()
    for n in OV_S1_EN_lr OV_S1P_EN_lr OV_goc_EN_lr OV_S1_EN_lr+SigLIP_name_def OV_S1P_EN_lr+SigLIP_name_def \
             OV_goc_EN_lr+SigLIP_name_def OV_S1_EN_lr+SigLIP_name OV_S1P_EN_lr+SigLIP_name OV_goc_EN_lr+SigLIP_name; do
      [ -f "$D/$n.json" ] && OVA+=(--pred "$n=$D/$n.json")
    done
    OVA+=(--pred "${B1}*=$D/$B1.json" --pred "B3b_EN_lr*=$D/B3b_EN_lr.json")
    log "CI từ vựng mở lr đúng (mốc OV_S1_EN_lr, OV_S1P_EN_lr, OV_S1P_EN_lr+SigLIP_name_def)"
    BL=OV_S1_EN_lr,OV_S1P_EN_lr; [ -f "$D/OV_S1P_EN_lr+SigLIP_name_def.json" ] && BL="$BL,OV_S1P_EN_lr+SigLIP_name_def"
    [ -f "$D/OV_goc_EN_lr.json" ] && BL="$BL,OV_goc_EN_lr"
    python $S/eval_ov.py --gt $A/instances_test.json --ov $OVC "${OVA[@]}" --baseline "$BL" --bootstrap 1000 \
      --out "$RES/EVAL_OV_EN_lr_CI.md" > "$RES/logs/ci_ov.log" 2>&1 &
    GD=(); for f in "$RES"/grounding/g_*.jsonl; do [ -s "$f" ] && GD+=(--dump "$f"); done
    if [ ${#GD[@]} -gt 0 ]; then
      log "CI grounding (mốc $B1)"
      python $S/grounding_ci.py "${GD[@]}" --baseline "$B1" --out "$RES/EVAL_GROUNDING_CI.md" > "$RES/logs/ci_grounding.log" 2>&1 \
        || python $S/grounding_ci.py "${GD[@]}" --out "$RES/EVAL_GROUNDING_CI.md" >> "$RES/logs/ci_grounding.log" 2>&1
    fi
    wait; ls -la "$RES"/*.md ;;
  b1)
    # Mặc định train trên ổ /content (Drive chỉ còn ~1,5 GB trống, mỗi checkpoint có optimizer ~1,8 GB).
    # Đủ chỗ Drive (>= 8 GB trống) thì đặt LR_WD=$VDRIVE/runs/vifood54_b1_od_en_lr để đứt phiên vẫn train tiếp được.
    WD=${LR_WD:-/content/runs/vifood54_b1_od_en_lr}; mkdir -p "$WD"
    if ! ls "$WD"/iter_*.pth >/dev/null 2>&1; then
      log "chép iter_10000.pth (có optimizer) + best iter 10000 lên $WD"
      cp $W/vifood54_b1_od_en_lr/iter_10000.pth $W/vifood54_b1_od_en_lr/best_coco_bbox_mAP_iter_10000.pth "$WD"/
    fi
    python - "$WD/iter_10000.pth" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
print('checkpoint:', ck['meta'].get('iter'), 'iter | optimizer:', 'optimizer' in ck, '| param_schedulers:', 'param_schedulers' in ck)
assert 'optimizer' in ck and ck['meta'].get('iter') == 10000, 'iter_10000.pth thiếu optimizer hoặc sai iter'
PY
    log "train tiếp 10000 -> 16000 (AUTO_RESUME), log trong $WD"
    LR_WD="$WD" bash $S/run_ov_lr.sh b1 2>&1 | tee "$RES/logs/train_b1_lr.log" | grep -E "Iter\(train\).*(000|500)/|coco/bbox_mAP:|XONG|!!" || true
    [ -f "$WD/iter_16000.pth" ] || { echo "!! chưa đủ 16000 iter, chạy lại mode b1 để train tiếp"; exit 1; }
    each_model infer_one | grep -E "B1_EN_lr16k|!!" || true
    each_model grounding_one | grep -E "B1_EN_lr16k|!!" || true
    grep -h "coco/bbox_mAP:" "$WD"/2026*/*.log | sed 's/.*Iter(val) \[[0-9/ ]*\]//' | tail -8 > "$RES/logs/b1_val_curve.txt" || true
    mkdir -p "$RES/b1_lr16k"   # giữ lại trên Drive: checkpoint best (~0,7 GB, không optimizer) + log, không chép iter_*.pth
    cp -n "$WD"/best_coco_bbox_mAP_iter_*.pth "$RES/b1_lr16k/" 2>/dev/null || true
    cp -rn "$WD"/2026* "$RES/b1_lr16k/" 2>/dev/null || true
    echo "XONG b1 -> $RES/dets/B1_EN_lr16k.json, checkpoint best + log ở $RES/b1_lr16k; chạy lại 'ci' để cập nhật bảng" ;;
  app)     # demo đầy đủ trên Colab: cần setup NEED_SIGLIP=1; khóa Gemini đặt ở biến môi trường, không ghi ra file
    # gradio 6 kéo huggingface_hub 2.x -> transformers 4.57.1 (cần hub < 1.0) không import được; app viết cho gradio 5
    pip install -q "gradio>=5,<6" "google-genai>=1.51" "huggingface_hub==0.36.1"
    python -c "import transformers, gradio, huggingface_hub as h; print('gradio', gradio.__version__, '| hub', h.__version__)"
    mkdir -p $W/vifood54_b1_od_en_lr $W/vifood54_ov_goc_od_en_lr
    cp -n "$RES"/b1_lr16k/best_coco_bbox_mAP_iter_14000.pth $W/vifood54_b1_od_en_lr/ 2>/dev/null || true
    cp -n "$RES"/goc_lr/best_coco_bbox_mAP_iter_*.pth $W/vifood54_ov_goc_od_en_lr/ 2>/dev/null || true
    [ -n "${GEMINI_API_KEY:-}" ] || echo "!! chưa có GEMINI_API_KEY: app vẫn chạy nhưng luôn dùng prompt 54 lớp"
    cd llmdet_vietnamese_food && GRADIO_SHARE=1 python app_vifood54.py ;;
  bench)   # A2 + smoke test demo; cần setup NEED_SIGLIP=1 và checkpoint B1-EN-lr 14k / goc-lr trong work_dirs
    mkdir -p $W/vifood54_b1_od_en_lr $W/vifood54_ov_goc_od_en_lr
    cp -n "$RES"/b1_lr16k/best_coco_bbox_mAP_iter_14000.pth $W/vifood54_b1_od_en_lr/ 2>/dev/null || true
    cp -n "$RES"/goc_lr/best_coco_bbox_mAP_iter_*.pth $W/vifood54_ov_goc_od_en_lr/ 2>/dev/null || true
    python $S/bench_demo.py --n "${BENCH_N:-30}" --out "$RES/logs/BENCH_DEMO.md" ;;
  data2)   # chỉ giải nén phần cần từ zip 16 GB (đọc mục lục qua Drive, không chép cả zip xuống)
    Z=$VDRIVE/data/vifood54_handoff_data_and_preds.zip
    [ -f "$Z" ] || { echo "!! thiếu $Z (thêm lối tắt vào vifood/data)"; exit 1; }
    python - "$Z" "$RES/logs/data2_toc.txt" <<'PY'
import collections, fnmatch, os, sys, time, zipfile
z = zipfile.ZipFile(sys.argv[1]); infos = [i for i in z.infolist() if not i.is_dir()]
with open(sys.argv[2], 'w') as f:  # mục lục để Claude đối chiếu
    for i in infos: f.write(f'{i.file_size}\t{i.filename}\n')
c = collections.Counter('/'.join(i.filename.split('/')[:4]) for i in infos)
print(f'{len(infos)} file, {sum(i.file_size for i in infos)/2**30:.1f} GB'); [print(f'  {n:5d} {k}') for k, n in c.most_common(25)]
PAT = ['grounding_data/vifood54/annotations_ov_en/*', 'grounding_data/vifood54/annotations_ov_en_goc/*', 'grounding_data/vifood54/annotations_en/*', 'grounding_data/vifood54/ov_night/*',
       'llmdet_vietnamese_food/work_dirs/vifood54_ov_en_test_*/preds.pkl',  # preds EN tập đóng cũ đã có ở old_dets
       'llmdet_vietnamese_food/work_dirs/*/vis_data/config.py', 'llmdet_vietnamese_food/work_dirs/*/*.log']
t0, n, b = time.time(), 0, 0
for i in infos:
    if any(fnmatch.fnmatch(i.filename, p) for p in PAT) and not os.path.exists(i.filename):
        z.extract(i, '.'); n += 1; b += i.file_size
print(f'giải nén {n} file ({b/2**30:.1f} GB) trong {time.time()-t0:.0f} s; không ghi đè file đã có')
PY
    PGD=$G/annotations_ov_en/pseudo_goc; SRC=$G/annotations_ov_en_goc   # thành viên để bản gốc ở annotations_ov_en_goc/
    if [ ! -d "$PGD" ] && [ -f "$SRC/train_od_pseudo.jsonl" ]; then
      mkdir -p "$PGD"
      for f in train_od_pseudo.jsonl train_od_rfs_pseudo.jsonl class_drop_pseudo.json label_map_pseudo.json; do cp "$SRC/$f" "$PGD/$f"; done
    fi
    ls -la "$PGD" 2>/dev/null || { echo "!! zip không có pseudo_goc / annotations_ov_en_goc"; exit 1; } ;;
  goc)   # mục 4: OV-S1P-gốc-EN-lr, checkpoint lên Drive (giữ 2 iter gần nhất + best -> ~4,5 GB)
    WD=${LR_WD:-$VDRIVE/runs/vifood54_ov_goc_od_en_lr}; mkdir -p "$WD"
    [ -d $G/annotations_ov_en/pseudo_goc ] || { echo "!! thiếu pseudo_goc: chạy 'data2' trước"; exit 1; }
    log "train OV-S1P-gốc-EN-lr 16k (AUTO_RESUME), log trong $WD"
    EXTRA_CFG="default_hooks.checkpoint.max_keep_ckpts=2" LR_WD="$WD" bash $S/run_ov_lr.sh goc 2>&1 | tee -a "$RES/logs/train_goc_lr.log" \
      | grep -E "box novel|Iter\(train\).*000/|coco/bbox_mAP:|XONG|!!" || true
    [ -f "$WD/iter_16000.pth" ] || { echo "!! chưa đủ 16000 iter, chạy lại mode goc để train tiếp"; exit 1; }
    to_dets OV_goc_EN_lr "$W/vifood54_ov_en_test_goc_lr/preds.pkl" | tee -a "$RES/logs/sanity.txt"
    grep -h "coco/bbox_mAP:" "$WD"/2026*/*.log | grep -o "coco/bbox_mAP: [0-9.]*" > "$RES/logs/goc_val_curve.txt" || true
    mkdir -p "$RES/goc_lr"; cp -n "$WD"/best_coco_bbox_mAP_iter_*.pth "$RES/goc_lr/" 2>/dev/null; cp -rn "$WD"/2026* "$RES/goc_lr/" 2>/dev/null
    echo "XONG goc -> chạy 'siglip' (thêm hàng gốc-lr) rồi 'ci'" ;;
  val)   # mục 6: grounding VAL cho 2 ứng viên app; quy tắc chọn ghi trước: R@1 L2 val cao hơn, chênh < 0,01 thì mAP val cao hơn
    for x in "B1_EN_lr16k $RES/b1_lr16k" "B3b_EN_lr $ROOT/$W/vifood54_b3b_ft_en_lrfix"; do
      set -- $x; ck=$(ls $2/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | sort -V | tail -1); D=$RES/grounding/gval_$1.jsonl
      [ -z "$ck" ] && { echo "!! không có checkpoint $2"; continue; }; [ -s "$D" ] && continue
      log "grounding VAL $1 <- $ck"
      (cd llmdet_vietnamese_food && PYTHONPATH=. python ../$S/eval_grounding.py --lang en --config "$CFG" --ann "../$A/val_vg_cap.jsonl" \
        --model "$1=$ck" --dump "$D.part" --out "$RES/grounding/EVAL_GROUNDING_VAL_$1.md") > "$RES/logs/gval_$1.log" 2>&1 && mv "$D.part" "$D"
    done
    python $S/grounding_ci.py --dump "$RES/grounding/gval_B1_EN_lr16k.jsonl" --dump "$RES/grounding/gval_B3b_EN_lr.jsonl" \
      --baseline B3b_EN_lr --out "$RES/EVAL_GROUNDING_CI_val.md" | sed -n '1,20p' ;;
  vlm57)   # mục 6: mục 5.7 bằng cache Gemini (vlm_prompt_test.jsonl), không gọi API
    mkdir -p $W/vifood54_b1_od_en_lr && cp -n "$RES"/b1_lr16k/best_coco_bbox_mAP_iter_*.pth $W/vifood54_b1_od_en_lr/
    for m in "B1-EN-lr: chỉ OD, mAP cao nhất khi prompt là tên món|b1lr16k" "B3b-EN-lr: OD + caption, tìm món theo câu tốt nhất (mặc định)|b3blr"; do
      name=${m%|*}; tag=${m#*|}; [ -f "$RES/EVAL_VLM_PROMPT_VARIANTS_$tag.md" ] && continue
      mkdir -p $W/vifood54_t9_$tag; log "5.7 lại với $tag"
      (cd llmdet_vietnamese_food && PYTHONPATH=. python ../$S/eval_vlm_prompt_variants.py --model "$name" \
        --dets work_dirs/vifood54_t9_$tag/dets.pkl --out "$RES/EVAL_VLM_PROMPT_VARIANTS_$tag.md") > "$RES/logs/vlm57_$tag.log" 2>&1 \
        || { echo "!! 5.7 $tag lỗi"; tail -5 "$RES/logs/vlm57_$tag.log"; }
    done ;;
  ci_old)   # mục 7: CI 1.000 mẫu, Δ thực tế cho các bảng OV lr cũ (5.6, 5.6.1, 5.6.3)
    OO=(); for d in $W/vifood54_ov_en_test_*/preds.pkl; do s=$(basename "$(dirname "$d")"); s=${s#vifood54_ov_en_test_}
      case $s in *_lr|*_lr_*) continue ;; esac; OO+=(--pred "OV_$s=$d"); done
    for j in $G/ov_night/siglip_v3_namedef_s1.json $G/ov_night/siglip_v3_namedef_s1p.json; do
      [ -f "$j" ] && OO+=(--pred "OV_$(basename "$j" .json | sed 's/siglip_v3_namedef_//')+SigLIP=$j"); done
    [ -f "$RES/old_dets/B3b_EN.json" ] && OO+=(--pred "B3b_EN*=$RES/old_dets/B3b_EN.json")
    printf '%s\n' "${OO[@]}" | grep -v -- '^--pred$' | cut -d= -f1 | tee "$RES/logs/ci_old_models.txt"
    BL=$(for b in OV_s1 OV_s1p; do printf '%s\n' "${OO[@]}" | grep -q "^$b=" && echo -n "$b,"; done); BL=${BL%,}
    log "CI OV lr cũ (mốc $BL)"
    python $S/eval_ov.py --gt $A/instances_test.json --ov $OVC "${OO[@]}" --baseline "$BL" --bootstrap 1000 \
      --out "$RES/EVAL_OV_EN_old_CI.md" > "$RES/logs/ci_ov_old.log" 2>&1; tail -3 "$RES/logs/ci_ov_old.log" ;;
  *) echo "MODE: check | infer | siglip | grounding | ci | b1 | data2 | goc | val | vlm57 | ci_old"; exit 1 ;;
esac
