# Kế hoạch triển khai 9 góp ý GVHD — thao tác cụ thể (08/12/2026)

Phân tích từng mục: `sessions/PLAN_GVHD_0812.md`. File này chỉ gồm **việc làm theo thứ tự, lệnh, GPU dùng**.

Nhãn máy: **[CPU]** máy cá nhân / bất kỳ · **[191]** server nhóm (RTX 3090) · **[T4]** **[L4]** **[A100]** Colab Pro+.
Thứ tự ưu tiên GPU Colab cho đợt này: **L4** (mặc định) → A100 (nếu xin được) → không dùng H100/G4/TPU.
T4 chỉ để dựng môi trường. Chạy xong là **Ngắt kết nối và xóa thời gian chạy**.

Biến dùng trong lệnh (Colab):
```bash
R=/content/llmdet-vifood; V=/content/drive/MyDrive/vifood
GT=grounding_data/vifood54/annotations_en/instances_test.json
OVC=grounding_data/vifood54/annotations_ov_en/ov_classes.json
TEST_CFG=configs/grounding_dino_swin_t_vifood54_b1_od_en.py      # chạy từ llmdet_vietnamese_food/
```

---

## Giai đoạn 0 — Chuẩn bị (không GPU, ~nửa ngày)

| # | Ai | Máy | Việc |
|---|---|---|---|
| 0.1 | Trường | [CPU] | ✔ Đã pull code thành viên (700c5db). Commit + push các thay đổi đang chờ trên máy (gồm `run_ov_lr.sh` thêm tag `goc`) (`analyze_eval.py`, `ov_siglip_rescore.py`, `run_*`, `run_pending_cpu.py`, `colab/setup_colab.sh`, các file `sessions/PLAN_*`) — lệnh ở cuối file |
| 0.2 | Thành viên | [191] | ✔ Đã push (700c5db, 08/12). Còn lại: đẩy `EVAL_*.md`, `ov_night/*.md` mới nếu có. Danh sách cũ: `run_ov_lr.sh`, `queue_*.sh`, `eval_b1_lr.sh`, `boot_siglip_ci.sh`, `gpu_polite.py`, `mmdet_train.py` (AUTO_RESUME), `app_vifood54.py`, `vifood54_core.py`, mọi `EVAL_*.md`, `ov_night/*.md` |
| 0.3 | Thành viên | [191] | Kiểm tra checkpoint B1-EN-lr: `python -c "import torch;c=torch.load('work_dirs/vifood54_b1_od_en_lr/iter_10000.pth','cpu',weights_only=False);print(list(c))"` — có `optimizer` + `param_schedulers` thì mục 3 chạy tiếp, không thì train lại |
| 0.4 | Thành viên | [191] | Nén `vifood54_update_1208.zip` (đường dẫn tính từ gốc repo): `grounding_data/vifood54/annotations_ov_en/` (có `pseudo_goc/`), `preds.pkl` test của OV-S1-EN-lr, OV-S1P-EN-lr, B1-EN-lr, OV-S1P-EN, OV-S1P-EN seed 2, OV-S1P-gốc-EN, B1-L-EN, B3b-EN-lr (best+cuối), B5b-fl-lr (best+cuối); checkpoint detector (best, đã bỏ optimizer) của B3b-EN-lr, B5b-fl-lr (bản det), OV-S1-EN-lr, OV-S1P-EN-lr. Ghi kèm `PATHS.txt` liệt kê đường dẫn từng file |
| 0.5 | Trường | Drive | Tạo `MyDrive/vifood/{data,wheels,runs}`; "Tạo bản sao" 3 zip cũ (dataset, pretrained, checkpoints_en) vào `data/`; thêm `vifood54_update_1208.zip` |
| 0.6 | Trường | GitHub/Colab | Tạo fine-grained token (repo llmdet-vifood, read+write); thêm vào Colab Secrets tên `GITHUB_TOKEN` |
| 0.7 | Trường | Colab | Chọn "Phiên bản thời gian chạy" cố định (không "Mới nhất") để wheel mmcv không hỏng |

---

## Giai đoạn 1 — Dựng môi trường Colab **[T4]** (~40 phút lần đầu, ~1 unit)

Notebook `colab_vifood.ipynb`, 2 ô:
```python
# Ô 1
from google.colab import drive, userdata
drive.mount('/content/drive')
tok = userdata.get('GITHUB_TOKEN')
!git clone -q -b vifood54-en-pipeline https://{tok}@github.com/tonirighthere/llmdet-vifood.git /content/llmdet-vifood
%cd /content/llmdet-vifood
```
```python
# Ô 2 (lần đầu: build wheel mmcv lưu lên Drive; có thể SKIP_DATA=1 để chỉ build)
!bash scripts/vifood54/colab/setup_colab.sh
```
Kết quả cần thấy: `mmcv 2.2.0 OK`, `MultiScaleDeformableAttention CUDA OK`, các dòng `ok`, số ảnh > 0.
Mỗi phiên sau (trên L4/A100): chạy lại 2 ô này (~10 phút).

---

## Giai đoạn 2 — Việc cần GPU

### 2.1 Mục 3 — B1-EN-lr đủ 16.000 vòng **[191]** (dự phòng **[L4]**)

Trên 191, từ gốc repo (script của thành viên, đã thêm xử lý preds cũ):
```bash
bash scripts/vifood54/run_ov_lr.sh b1
```
- `AUTO_RESUME=1` tự train tiếp từ checkpoint mới nhất (iter 10000) tới 16000, rồi test checkpoint tốt nhất theo val.
- Preds cũ của iter 10000 được đổi tên thành `work_dirs/vifood54_en_test_b1_lr_iter10000/` (giữ để đối chiếu).
- Nếu checkpoint iter 10000 không có optimizer (bước 0.3): tạm đổi tên `work_dirs/vifood54_b1_od_en_lr` rồi chạy lại
  lệnh trên để train sạch từ đầu.
- Sau đó: chạy grounding (mục 2.4) và bảng OV trần B1-EN-lr\* bằng `eval_ov.py`.

Dự phòng Colab **[L4]**: `LR_WD=$V/runs/vifood54_b1_od_en_lr bash scripts/vifood54/run_ov_lr.sh b1`.

### 2.2 Mục 4 — OV-S1P-gốc-EN-lr **[L4]** (hoặc **[A100]**, hoặc **[191]** sau mục 3)

```bash
# SMOKE trước (đo giây/vòng, xác nhận lr: 5e-05)
cd llmdet_vietnamese_food && python mmdet_train.py configs/grounding_dino_swin_t_vifood54_ov_s1p_od_en.py \
  --work-dir /content/smoke --amp --cfg-options auto_scale_lr.enable=False train_cfg.max_iters=40 \
  train_cfg.val_interval=40 default_hooks.logger.interval=10 2>&1 | grep -E "lr:|time:|memory" | tail -3; cd ..
# Chạy thật (script tự chép pseudo_goc/ vào chỗ, kiểm 1.453 box, train 16k với lr đúng, tự train tiếp nếu bị ngắt, test)
LR_WD=/content/drive/MyDrive/vifood/runs/vifood54_ov_goc_od_en_lr bash scripts/vifood54/run_ov_lr.sh goc \
  > /content/drive/MyDrive/vifood/runs/goc_lr.log 2>&1
```
- Trên 191 thì bỏ `LR_WD=…`. Kết quả test: `llmdet_vietnamese_food/work_dirs/vifood54_ov_en_test_goc_lr/preds.pkl`
  (trên Colab nhớ chép thư mục này lên Drive trước khi ngắt máy).
- Cần có `annotations_ov_en/pseudo_goc/` (từ zip bổ sung hoặc trên 191). Nếu trên 191 không có thư mục này: báo Claude.
- Đóng tab cho chạy nền; bị ngắt thì dựng lại (Giai đoạn 1) và chạy lại đúng lệnh.

### 2.3 Mục 5 — SigLIP trên checkpoint lr đúng **[L4]** ~1–1,5 h tổng

Setup với `NEED_SIGLIP=1 bash scripts/vifood54/colab/setup_colab.sh`. Giữ nguyên lựa chọn đã chốt: biến thể **v3**,
văn bản **name_def** (chính) + **name** (báo kèm). Không chọn lại.
```bash
%%bash
cd /content/llmdet-vifood
GT=grounding_data/vifood54/annotations_en/instances_test.json; OVC=grounding_data/vifood54/annotations_ov_en/ov_classes.json
O=/content/drive/MyDrive/vifood/runs/siglip_lr; mkdir -p $O
for M in "OV_S1_EN_lr <preds OV-S1-EN-lr>" "OV_S1P_EN_lr <preds OV-S1P-EN-lr>" \
         "OV_S1P_goc_EN_lr llmdet_vietnamese_food/work_dirs/vifood54_ov_en_test_goc_lr/preds.pkl"; do
  set -- $M
  for T in name_def name; do
    python scripts/vifood54/ov_siglip_rescore.py --name $1 --pred $2 --gt $GT --ov $OVC --text $T \
      --save v3:$O/${1}_${T}.json --out $O/EVAL_OV_SIGLIP_EN_lr.md
  done
done
```
Đo độ trễ: ghi thời gian chạy mỗi mô hình / 414 ảnh và `nvidia-smi` VRAM đỉnh.
(`<preds OV-S1-EN-lr>` = `llmdet_vietnamese_food/work_dirs/vifood54_ov_en_test_s1_lr/preds.pkl`, `<preds OV-S1P-EN-lr>` = `…/vifood54_ov_en_test_s1p_lr/preds.pkl`.)

### 2.4 Mục 7 (phần GPU) — chạy lại grounding có lưu kết quả từng cụm **[L4]** ~1 h

Chờ Claude sửa `eval_grounding.py` (thêm `--dump` kết quả từng cụm + bootstrap theo ảnh). Sau đó, với mỗi checkpoint
B1-EN, B3b-EN, B5b, B3b-EN-lr, B5b-fl-lr, B1-EN-lr16k:
```bash
PYTHONPATH=. python ../scripts/vifood54/eval_grounding.py --lang en --config $TEST_CFG \
  --ann ../grounding_data/vifood54/annotations_en/test_vg_cap.jsonl --model NAME=ckpt --dump $V/runs/grounding/NAME.jsonl
```
(Mỗi mô hình ~5–10 phút trên L4; có thể chạy B1-EN-lr16k trên 191 ngay sau 2.1.)

### 2.5 Mục 6 — end-to-end + app + Gemini thật **[L4]** hoặc **[191]** (~30 phút GPU) + API

1. **Chọn checkpoint theo val** (ghi trước): ứng viên B1-EN-lr16k, B3b-EN-lr; tiêu chí mAP val (prompt theo tên).
2. Thêm mô hình đã chọn vào `vifood54_core.MODELS` (tên + đường dẫn checkpoint).
3. Chạy lại 5.7 bằng cache Gemini (199 ảnh), không gọi API:
   ```bash
   python scripts/vifood54/eval_vlm_prompt.py --model <tên trong MODELS> --gt grounding_data/vifood54/annotations_en/instances_test.json \
     --no-vlm-call --out grounding_data/vifood54/EVAL_VLM_PROMPT_B1LR16K.md
   ```
4. Cập nhật `app_vifood54.py`: checkpoint mặc định = mô hình đã chọn; đổi tên tab novel (mục 2); thêm câu giới hạn
   dinh dưỡng (mục 9).
5. **Kiểm thử Gemini thật** (máy có GPU chạy app, hoặc [CPU] chậm hơn): 20–30 ảnh (10 ảnh test + 10–20 ảnh tự chụp).
   Bảng log: ảnh · món Gemini nêu · món detector khoanh · đúng/sai · thời gian Gemini · lỗi 503/504 · có dùng dự phòng
   54 tên không. Chụp 3–5 màn hình cho phụ lục. Khóa API Gemini nhập ở máy chạy app, không gửi qua chat.

---

## Giai đoạn 3 — Việc CPU (song song, không chờ GPU trừ khi ghi rõ)

| # | Mục | Ai | Máy | Việc |
|---|---|---|---|---|
| 3.1 | 7 | Claude | [CPU] | Sửa `eval_ov.py`: Δ = chênh lệch thực tế trên toàn test, CI percentile của Δ bootstrap, 1.000 mẫu, chạy song song; sửa `eval_grounding.py` thêm `--dump` + bootstrap theo ảnh |
| 3.2 | 7 | Trường | [CPU] | Sau 2.1–2.4: chạy lại mọi bảng CI (tập đóng, OV lr cũ, OV lr đúng, SigLIP, grounding) bằng code mới |
| 3.3 | 1 | Trường | [CPU] | Tra `sessions/` + log để xác minh D5 (B3→B3b) và D6 (chuyển tiếng Anh) có dựa trên val không; hoàn thiện bảng 17 quyết định |
| 3.4 | 2 | Trường + Claude | [CPU] | Tách bảng 5.6 thành 4 nhóm (zero-shot / OV chuẩn / giám sát yếu / giám sát đầy đủ); rà và sửa mọi câu gọi pseudo-box là zero-shot |
| 3.5 | 8 | Trường | [CPU] | Gửi Claude **bản báo cáo theo mẫu trường** (có lời cảm ơn) + danh sách phân công; sửa đoạn "gameplay/sản phẩm game" |
| 3.6 | 8 | Trường + Claude | [CPU] | Công thức (đánh số, định nghĩa ký hiệu, kiểm tra hiển thị trong Word), bảng biểu (đánh số, tiêu đề), tài liệu tham khảo (đối chiếu từng mục) |
| 3.7 | 9 | Trường | [CPU] | Câu giới hạn cố định cho dinh dưỡng/dị ứng ở Tóm tắt, 4.5, 5.9, Chương 6 và giao diện app |
| 3.8 | – | Claude | [CPU] | Cập nhật báo cáo với toàn bộ số mới (sau khi có file `.md` kết quả) |

---

## Lịch gợi ý

| Ngày | Ban ngày | Đêm |
|---|---|---|
| N0 | Giai đoạn 0; Claude làm 3.1; Trường làm 3.3, 3.5 | – |
| N1 | Giai đoạn 1 trên **[T4]**; 3.4, 3.7 | **[191]** 2.1 B1-EN-lr16k · **[L4]** 2.2 OV-S1P-gốc-EN-lr (song song) |
| N2 | **[L4]** 2.3 SigLIP + 2.4 grounding + 2.5 end-to-end; kiểm thử Gemini thật | – |
| N3 | 3.2 CI · 3.6 · 3.8 cập nhật báo cáo | – |

Ngân sách Colab dự kiến: T4 ~1 unit + L4 ~(5 h + 3 h) × 1,7 ≈ 14 unit (A100 thay L4 cho 2.2: ~16 unit). Dư nhiều.

---

## Lệnh commit cho bước 0.1 (PowerShell, từng dòng)

```
git add scripts/vifood54/analyze_eval.py scripts/vifood54/ov_siglip_rescore.py scripts/vifood54/run_b5_v2_en.sh scripts/vifood54/run_llm_retest_en.sh scripts/vifood54/run_llmdet_base_en.sh scripts/vifood54/run_ov_en.sh scripts/vifood54/run_pending_cpu.py scripts/vifood54/run_plan_0712.sh scripts/vifood54/run_ov_lr.sh scripts/vifood54/colab/setup_colab.sh sessions/PLAN_0712.md sessions/PLAN_CPU_0112.md sessions/PLAN_LLM_RETEST.md sessions/PLAN_GVHD_0812.md sessions/PLAN_TRIENKHAI_GVHD.md
git commit -m "Ke hoach xu ly gop y GVHD, setup_colab.sh, bootstrap chay tren Windows, ov_siglip --save nhieu bien the" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01WLXJpQzCcwcZ9QCv9GoCYS"
git pull --rebase origin vifood54-en-pipeline
git push origin vifood54-en-pipeline
```
Nếu `git pull --rebase` báo xung đột (thành viên vừa push cùng file, nhất là `run_ov_en.sh`): giữ bản của thành viên
cho phần họ đã chạy thật, rồi `git rebase --continue`.
