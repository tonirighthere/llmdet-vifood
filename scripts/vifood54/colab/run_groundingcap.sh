#!/usr/bin/env bash
# G4 p4i–p4m trên Colab (runtime mmdet: chạy setup_colab.sh TRƯỚC). Quy tắc: sessions/PLAN_LLM_GROUNDINGCAP.md mục 9.11.
#   bash scripts/vifood54/colab/run_groundingcap.sh data        # CPU: build_groundingcap.py -> annotations_e2 (+ bản trên Drive, MD5)
#   bash scripts/vifood54/colab/run_groundingcap.sh smoke-a     # 40 iter E2a: kiểm pipeline + VRAM (không đánh giá)
#   bash scripts/vifood54/colab/run_groundingcap.sh smoke-b     # 40 iter căn chỉnh + 40 iter E2b: kiểm loss LLM + VRAM
#   bash scripts/vifood54/colab/run_groundingcap.sh e2a [SEED]  # E2a 16k iter (SEED 0 mặc định; R4: chạy thêm 1) -> test -> dets
#   bash scripts/vifood54/colab/run_groundingcap.sh e2b         # căn chỉnh 2k + E2b 16k -> bỏ LLM -> test -> dets
#   bash scripts/vifood54/colab/run_groundingcap.sh eval        # CPU: AP_base / AP_novel + so ghép cặp E2b − E2a (bootstrap 1.000)
# Checkpoint ghi thẳng lên Drive ($VDRIVE/runs/...), mỗi 2.000 iter; đứt phiên -> chạy lại đúng lệnh là train tiếp (AUTO_RESUME).
set -euo pipefail
MODE=${1:?data | smoke-a | smoke-b | e2a [SEED] | e2b | eval}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
VDRIVE=${VDRIVE:-/content/drive/MyDrive/vifood}
G=grounding_data/vifood54
E2=$G/annotations_e2
DE2=$VDRIVE/annotations_e2            # bản khóa trên Drive (R5)
RUNS=$VDRIVE/runs
RES=$VDRIVE/results_e2
TEST_CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py   # detector thuần, 54 tên EN
mkdir -p "$RUNS" "$RES"/{dets,logs} "$VDRIVE/weights"
export PYTORCH_ALLOC_CONF=expandable_segments:True
log() { echo; echo "== $(date +%H:%M:%S) $*"; }

restore_data() {  # dữ liệu E2 trên Drive -> repo, kiểm MD5 (E2a và E2b phải dùng đúng một bản)
  [ -f "$DE2/MD5SUMS" ] || { echo "!! chưa có $DE2/MD5SUMS -> chạy mode data trước"; exit 1; }
  mkdir -p "$E2"; cp -n "$DE2"/* "$E2"/ 2>/dev/null || true
  (cd "$E2" && md5sum -c --quiet MD5SUMS) || { echo "!! dữ liệu E2 khác bản đã khóa trên Drive"; exit 1; }
  bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null   # symlink ảnh D2 (+ exif_fixed) -> Drive
  echo "dữ liệu E2 OK (MD5 khớp $DE2/MD5SUMS)"
}

need_lmm() {
  [ -f huggingface/my_llava-onevision-qwen2-0.5b-ov-2/config.json ] \
    || { echo "!! thiếu huggingface/my_llava-onevision-qwen2-0.5b-ov-2 (LLM của LLMDet) — xem README_DATA / zip vifood54_pretrained"; exit 1; }
  # config LLaVA trỏ mm_vision_tower = ../huggingface/siglip-so400m-patch14-384 và mm_tunable_parts có mm_vision_tower
  # -> LlavaQwen nạp cả SigLIP lúc khởi tạo (detector không dùng nó). Thiếu thư mục thì transformers coi là repo id -> lỗi.
  local SG=huggingface/siglip-so400m-patch14-384
  if [ ! -f $SG/model.safetensors ]; then
    if [ -f "$VDRIVE/weights/siglip-so400m-patch14-384.tar" ]; then tar -xf "$VDRIVE/weights/siglip-so400m-patch14-384.tar" -C huggingface
    else
      python -c "from huggingface_hub import snapshot_download; snapshot_download('google/siglip-so400m-patch14-384', local_dir='$SG')"
      tar -cf "$VDRIVE/weights/siglip-so400m-patch14-384.tar" -C huggingface siglip-so400m-patch14-384 || true   # cache cho phiên sau
    fi
  fi
  [ -f $SG/model.safetensors ] || { echo "!! không có $SG"; exit 1; }
}

train_to() {  # $1 config, $2 work dir, $3 iter cuối, còn lại: --cfg-options
  local cfg=$1 wd=$2 last=$3; shift 3
  export AUTO_RESUME=1
  for TRY in 1 2 3 4 5 6; do
    [ -f "$wd/iter_$last.pth" ] && return 0
    (cd llmdet_vietnamese_food && python mmdet_train.py "$cfg" --work-dir "$wd" --amp ${1:+--cfg-options "$@"}) && continue
    echo "!! train lỗi (lần $TRY), chờ 2 phút rồi train tiếp từ checkpoint gần nhất"; sleep 120
  done
  [ -f "$wd/iter_$last.pth" ] || { echo "!! chưa đủ $last iter sau 6 lần"; exit 1; }
}

test_to_dets() {  # $1 tên, $2 checkpoint detector thuần
  local name=$1 ck=$2 out=$RUNS/test_$1
  [ -f "$out/preds.pkl" ] || (cd llmdet_vietnamese_food && python mmdet_test.py "$TEST_CFG" "$ck" --work-dir "$out" \
    --out "$out/preds.pkl") > "$RES/logs/test_$name.log" 2>&1 || { tail -5 "$RES/logs/test_$name.log"; exit 1; }
  echo "preds $name -> $out/preds.pkl"
}

best_of() { ls "$1"/best_coco_bbox_mAP_iter_*.pth 2>/dev/null | sort -V | tail -1 || true; }

case $MODE in
  data)
    [ -f "$DE2/MD5SUMS" ] && { echo "đã có bản khóa $DE2 (R5: không build lại). Xóa thư mục đó nếu thật sự cần build lại."; restore_data; exit 0; }
    bash scripts/vifood54/colab/crawl_d2.sh status > /dev/null
    python3 scripts/vifood54/build_groundingcap.py --phrases-dir "$VDRIVE/phrases_v1" \
      --pseudo "$VDRIVE/pseudo_v1/pseudo_D2_v3.jsonl" --d1-match "$VDRIVE/pseudo_v1/d1_phrase_gt.jsonl" --out "$E2"
    (cd "$E2" && md5sum train_od.jsonl train_od_rfs.jsonl train_vg_d2.jsonl label_map.json class_drop.json > MD5SUMS)
    mkdir -p "$DE2"; cp "$E2"/* "$DE2"/
    echo "đã khóa dữ liệu E2 -> $DE2 (MD5SUMS)" ;;
  smoke-a)
    restore_data
    O=(train_cfg.max_iters=40 train_cfg.val_interval=1000 default_hooks.logger.interval=5 default_hooks.checkpoint.interval=40)
    (cd llmdet_vietnamese_food && python mmdet_train.py configs/grounding_dino_swin_t_vifood54_e2a.py \
      --work-dir /content/smoke_e2a --amp --cfg-options "${O[@]}")
    grep -h "memory" /content/smoke_e2a/*/*.log | tail -2; echo "SMOKE E2a xong" ;;
  smoke-b)
    restore_data; need_lmm
    O=(train_cfg.max_iters=40 default_hooks.logger.interval=5 default_hooks.checkpoint.interval=40)
    (cd llmdet_vietnamese_food && python mmdet_train.py configs/grounding_dino_swin_t_vifood54_e2b_align.py \
      --work-dir /content/smoke_e2b_align --amp --cfg-options "${O[@]}" train_cfg.val_interval=1000 \
      && python mmdet_train.py configs/grounding_dino_swin_t_vifood54_e2b.py --work-dir /content/smoke_e2b --amp \
      --cfg-options "${O[@]}" train_cfg.val_interval=1000 load_from=/content/smoke_e2b_align/iter_40.pth)
    grep -hE "loss_lmm|memory" /content/smoke_e2b/*/*.log | tail -3; echo "SMOKE E2b xong: cần thấy loss_lmm_image và d1.loss_lmm_region" ;;
  e2a)
    SEED=${2:-0}; WD=$RUNS/e2a_s$SEED
    restore_data
    log "E2a seed $SEED -> $WD"
    train_to configs/grounding_dino_swin_t_vifood54_e2a.py "$WD" 16000 randomness.seed=$SEED
    B=$(best_of "$WD"); [ -n "$B" ] || { echo "!! không có best trong $WD"; exit 1; }
    test_to_dets "E2a_s$SEED" "$B" ;;
  e2b)
    restore_data; need_lmm
    S1=$RUNS/e2b_align; S2=$RUNS/e2b_s0
    log "E2b bước 1: căn chỉnh 2.000 iter -> $S1"
    train_to configs/grounding_dino_swin_t_vifood54_e2b_align.py "$S1" 2000
    log "E2b bước 2: 16.000 iter -> $S2"
    train_to configs/grounding_dino_swin_t_vifood54_e2b.py "$S2" 16000 load_from="$S1/iter_2000.pth" randomness.seed=0
    B=$(best_of "$S2"); [ -n "$B" ] || { echo "!! không có best trong $S2"; exit 1; }
    [ -f "$S2/best_det.pth" ] || python scripts/vifood54/strip_lmm.py "$B" "$S2/best_det.pth"
    echo "E2b best: $B" > "$S2/BEST.txt"
    test_to_dets E2b_s0 "$S2/best_det.pth" ;;
  eval)
    P=(); for n in E2a_s0 E2a_s1 E2b_s0; do [ -f "$RUNS/test_$n/preds.pkl" ] && P+=(--pred "$n=$RUNS/test_$n/preds.pkl"); done
    [ ${#P[@]} -gt 0 ] || { echo "!! chưa có preds"; exit 1; }
    python3 scripts/vifood54/eval_ov.py --gt $G/annotations_en/instances_test.json --ov $G/annotations_ov_en/ov_classes.json \
      "${P[@]}" --baseline E2a_s0 --bootstrap 1000 --out "$RES/EVAL_E2.md" | tail -30 ;;
  *) echo "MODE: data | smoke-a | smoke-b | e2a [SEED] | e2b | eval"; exit 1 ;;
esac
