#!/usr/bin/env bash
# Dựng môi trường ViFood-54 trên Google Colab (Pro+). Chạy trong notebook:  !bash scripts/vifood54/colab/setup_colab.sh
# Giả định: đã mount Drive ở /content/drive và đã git clone repo vào /content/llmdet-vifood.
# Dữ liệu trên Drive:  $VDRIVE/data/{vifood54_dataset,vifood54_pretrained,vifood54_checkpoints_en,vifood54_handoff_checkpoints,vifood54_update_1208}.zip
#   (lối tắt Drive cũng được; thiếu zip nào thì bỏ qua zip đó). ZIPS="a b" để chỉ giải nén vài zip.
# Wheel mmcv lưu ở:    $VDRIVE/wheels/<phiên bản torch>/  (build lần đầu ~20-40 phút trên T4, các lần sau ~30 s)
#   SKIP_DATA=1  bỏ qua giải nén dữ liệu (chỉ cài thư viện, vd khi chỉ build wheel)
#   NEED_SIGLIP=1  tải thêm trọng số SigLIP so400m (~3,5 GB) cho mục 5
set -euo pipefail
VDRIVE=${VDRIVE:-/content/drive/MyDrive/vifood}
ROOT=${ROOT:-/content/llmdet-vifood}
log() { echo; echo "== $(date +%H:%M:%S) $*"; }
[ -d "$VDRIVE" ] || { echo "!! chưa mount Drive hoặc thiếu thư mục $VDRIVE"; exit 1; }
[ -d "$ROOT/.git" ] || { echo "!! chưa git clone repo vào $ROOT"; exit 1; }

log "1/5 GPU + torch"
# Colab bản mới (Python 3.13, torch 2.14) quá mới cho mmcv 2.2.0 -> cài torch như server nhóm (2.10.0, torchvision 0.25.0).
# Bánh xe CUDA chọn theo nvcc của máy (12.x -> cu128, 13.x -> cu130) để build mmcv không lệch CUDA. TORCH_PIN=0 để giữ torch Colab.
if [ "${TORCH_PIN:-1}" = 1 ] && ! python -c "import torch,sys; sys.exit(0 if torch.__version__.startswith('2.10.0') else 1)" 2>/dev/null; then
  NV=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p'); CU=cu128; [ "$NV" = 13 ] && CU=cu130
  echo "cài torch 2.10.0 ($CU, nvcc $NV) thay cho $(python -c 'import torch;print(torch.__version__)')"
  pip install -q torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/$CU
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "(không có GPU — chỉ dựng môi trường)"
python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"
echo "CPU: $(nproc) nhân"

log "2/5 thư viện Python (phiên bản như server nhóm, giữ torch của Colab)"
pip install -q "numpy==2.3.5" "transformers==4.57.1" "tokenizers==0.22.2" "huggingface_hub==0.36.1" \
  "safetensors==0.7.0" "accelerate==1.11.0" "peft==0.17.1" "timm==1.0.29" "mmengine==0.10.7" "fairscale==0.4.13" \
  "lvis==0.5.3" "pycocotools==2.0.11" "jsonlines==4.0.0" "nltk==3.10.3" "sentencepiece==0.2.1" "einops==0.8.2" \
  "scipy==1.17.0" "shapely==2.1.2" "terminaltables==3.1.10" "addict==2.4.0" "yapf==0.43.0" "termcolor==3.3.0" \
  "rich==13.9.4" "matplotlib==3.10.8" "pandas==2.3.3" "PyYAML==6.0.3" opencv-python-headless ninja psutil

log "3/5 mmcv 2.2.0 (wheel trên Drive, hoặc build một lần cho T4/A100/L4)"
TV=$(python -c "import torch;print(torch.__version__.replace('+','_'))")
W=$VDRIVE/wheels/$TV; mkdir -p "$W"
if python -c "from mmcv.ops import MultiScaleDeformableAttention" 2>/dev/null; then
  echo "mmcv đã có"
elif ls "$W"/mmcv-2.2.0-*.whl >/dev/null 2>&1; then
  pip install -q "$W"/mmcv-2.2.0-*.whl
else
  pip install -q "setuptools>=77,<81"  # torch mới cần >=77; mmcv setup.py còn dùng pkg_resources (bỏ ở 81)
  rm -rf /content/mmcv_src && mkdir -p /content/mmcv_src && cd /content/mmcv_src
  URL=$(python -c "import json,urllib.request as u;d=json.load(u.urlopen('https://pypi.org/pypi/mmcv/2.2.0/json'));print([x['url'] for x in d['urls'] if x['packagetype']=='sdist'][0])")
  curl -sSL "$URL" -o mmcv.tgz && tar -xzf mmcv.tgz && cd mmcv-2.2.0 && sed -i 's/c++14/c++17/g' setup.py
  # Python 3.13 (PEP 667): exec() không còn ghi vào locals() -> get_version() của mmcv lỗi KeyError '__version__'
  sed -i "s/exec(compile(f.read(), version_file, 'exec'))/ns = {}; exec(compile(f.read(), version_file, 'exec'), ns)/; s/return locals()\['__version__'\]/return ns['__version__']/" setup.py
  J=$(( $(nproc) < 8 ? $(nproc) : 8 ))
  echo "build mmcv cho sm 7.5/8.0/8.9 với $J tiến trình (log: /content/mmcv_build.log)"
  MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="7.5;8.0;8.9" MAX_JOBS=$J \
    pip wheel --no-build-isolation --no-deps . -w "$W" > /content/mmcv_build.log 2>&1 \
    || { echo "!! build mmcv lỗi:"; grep -nE "error|Error" /content/mmcv_build.log | tail -20; exit 1; }
  pip install -q "$W"/mmcv-2.2.0-*.whl
fi
cd "$ROOT"
python -c "from mmcv.ops import MultiScaleDeformableAttention; import mmcv; print('mmcv', mmcv.__version__, 'OK')"
if python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
python - <<'PY'
import torch
from mmcv.ops import MultiScaleDeformableAttention
attn = MultiScaleDeformableAttention(embed_dims=32, num_heads=4, num_levels=1, num_points=4, batch_first=True).cuda()
q, v = torch.rand(1, 5, 32).cuda(), torch.rand(1, 16, 32).cuda()
attn(q, value=v, reference_points=torch.rand(1, 5, 1, 2).cuda(), spatial_shapes=torch.tensor([[4, 4]]).cuda(),
     level_start_index=torch.tensor([0]).cuda())
print('MultiScaleDeformableAttention CUDA OK')
PY
fi

if [ "${SKIP_DATA:-0}" != 1 ]; then
  log "4/5 dữ liệu: chép từ Drive xuống /content rồi giải nén vào repo"
  mkdir -p /content/dl
  # -n: KHÔNG ghi đè file đã có (zip dữ liệu 17/11 cũ hơn repo, vd annotations_en/vlm_captions.jsonl)
  for z in ${ZIPS:-vifood54_dataset vifood54_pretrained vifood54_checkpoints_en vifood54_handoff_checkpoints vifood54_update_1208}; do
    [ -f /content/dl/$z.done ] && continue
    if [ -f "$VDRIVE/data/$z.zip" ]; then
      cp -n "$VDRIVE/data/$z.zip" /content/dl/ && unzip -q -n /content/dl/$z.zip -d "$ROOT" -x 'README_DATA.md' && rm -f /content/dl/$z.zip
      touch /content/dl/$z.done; echo "  xong $z"
    else
      echo "  !! thiếu $VDRIVE/data/$z.zip"
    fi
  done
fi
if [ "${NEED_SIGLIP:-0}" = 1 ] && [ ! -f huggingface/siglip-so400m-patch14-384/model.safetensors ]; then
  python -c "from huggingface_hub import snapshot_download; snapshot_download('google/siglip-so400m-patch14-384', local_dir='huggingface/siglip-so400m-patch14-384')"
fi

log "5/5 kiểm tra nhanh"
for f in grounding_data/vifood54/annotations_en/instances_test.json grounding_data/vifood54/annotations_ov_en/ov_classes.json \
         huggingface/bert-base-uncased/config.json \
         huggingface/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth; do
  [ -e "$f" ] && echo "  ok    $f" || echo "  THIẾU $f"
done
echo "  ảnh: $(find grounding_data/vifood54/images -type f 2>/dev/null | wc -l) file"
df -h /content | tail -1
echo "XONG setup_colab.sh"
