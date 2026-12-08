# Kế hoạch 01/12: commit code + chạy các phép đo chỉ cần CPU (máy cá nhân, Windows)

Mục tiêu: lấp 3 ô còn chờ của báo cáo v2.3. Không train, không chạy detector, không cần GPU.
Script: `scripts/vifood54/run_pending_cpu.py`.

| Mã | Phép đo | Ô trong báo cáo | Thời gian (CPU) |
|---|---|---|---|
| T1 | B0-LLMDet tách AP_base / AP_novel | mục 5.6 (bảng OV, hàng B0-LLMDet) | ~1 phút |
| T2 | CI ghép cặp B1-EN-lr − B1-EN (bootstrap 1000) | mục 5.2 (bảng so ghép cặp) | ~30–60 phút (8 tiến trình) |
| T3 | CI ghép cặp OV-S1P-EN-lr so với trần B1-EN-lr\* (bootstrap 300) | mục 5.6.2 | ~1–2 giờ (đơn luồng) |

Đã bỏ khỏi báo cáo, không chạy: đánh giá VLM trên đủ 414 ảnh; SigLIP trên các mô hình lr đúng (bàn sau).

## Bước 1 — Commit code hiện có trên máy (PowerShell, từng dòng)

Thành viên chưa push code mới (run_ov_lr.sh, queue_*.sh…) nên commit sang nhánh riêng để không đụng nhau:

```
git checkout -b truong/plan-0712-cpu
git add scripts/vifood54/analyze_eval.py scripts/vifood54/ov_siglip_rescore.py scripts/vifood54/run_b5_v2_en.sh scripts/vifood54/run_llm_retest_en.sh scripts/vifood54/run_llmdet_base_en.sh scripts/vifood54/run_ov_en.sh scripts/vifood54/run_plan_0712.sh scripts/vifood54/run_pending_cpu.py sessions/PLAN_0712.md sessions/PLAN_LLM_RETEST.md sessions/PLAN_CPU_0112.md
git commit -m "run_pending_cpu.py (T1-T3, chi CPU), bootstrap chay duoc tren Windows (spawn), run_plan_0712, PTAG/PROPOSER cho pseudo-box, LEAN_CKPT" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01WLXJpQzCcwcZ9QCv9GoCYS"
git push -u origin truong/plan-0712-cpu
```

Không add thư mục `workspace/`. Khi thành viên push code của họ lên `vifood54-en-pipeline`, merge nhánh này vào sau
(có thể xung đột ở `run_ov_en.sh` nếu hai bên cùng sửa; giữ thay đổi của thành viên cho phần họ đã chạy thật).

## Bước 2 — Nhờ thành viên gửi (từ server 191)

1. Ba file `preds.pkl` (mỗi file vài MB) và **đường dẫn chính xác** của chúng:
   - B0-LLMDet zero-shot: thường là `llmdet_vietnamese_food/work_dirs/vifood54_en_test_b0_llmdet/preds.pkl`
   - B1-EN-lr (iter 10000): thư mục do `eval_b1_lr.sh` tạo
   - OV-S1P-EN-lr (iter 14000): thư mục do `run_ov_lr.sh` tạo
2. Nếu họ đã chạy xong 2 file CI mà báo cáo ghi "đang chạy" (`EVAL_LLM_RETEST_EN_vs_B1_EN_lr.md`,
   `ov_night/EVAL_OV_EN_lr_vs_OV_S1P_EN_lr.md`) thì gửi luôn, khi đó **bỏ qua T2/T3**.

Đặt các file vào đúng đường dẫn tương đối trong repo trên máy (E:\LLMDet_v3\llmdet-vifood\...). Nếu tên thư mục khác
mặc định, truyền bằng tham số `--b0-llmdet`, `--b1-lr`, `--ov-s1p-lr`.

## Bước 3 — Môi trường Python (một lần)

`preds.pkl` lưu tensor PyTorch nên cần cài torch bản CPU để đọc:

```
python --version
pip install numpy pycocotools
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Bước 4 — Chạy

```
cd E:\LLMDet_v3\llmdet-vifood
python scripts/vifood54/run_pending_cpu.py --check
python scripts/vifood54/run_pending_cpu.py
```

- `--check` liệt kê file còn thiếu; chỉ chạy khi không còn dòng "THIẾU FILE".
- Chạy lại được: task đã có file kết quả sẽ được bỏ qua (`--force` để chạy lại, `--only T1` để chạy một task).
- Nếu T2 báo lỗi multiprocessing trên Windows: chạy `python scripts/vifood54/run_pending_cpu.py --only T2 --workers 1`
  (chậm hơn, khoảng 4 giờ, kết quả giống hệt vì mẫu bootstrap sinh trước từ seed cố định).

Kết quả:

| Task | File |
|---|---|
| T1 | `grounding_data/vifood54/ov_night/EVAL_OV_EN_b0llmdet.md` |
| T2 | `grounding_data/vifood54/EVAL_CI_B1_EN_lr_vs_B1_EN.md` |
| T3 | `grounding_data/vifood54/ov_night/EVAL_CI_OV_S1P_EN_lr_vs_tran.md` |

## Bước 5 — Commit kết quả và cập nhật báo cáo

```
git add grounding_data/vifood54/ov_night/EVAL_OV_EN_b0llmdet.md grounding_data/vifood54/EVAL_CI_B1_EN_lr_vs_B1_EN.md grounding_data/vifood54/ov_night/EVAL_CI_OV_S1P_EN_lr_vs_tran.md
git commit -m "results: B0-LLMDet base/novel, CI B1-EN-lr, CI OV-S1P-EN-lr so voi tran" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01WLXJpQzCcwcZ9QCv9GoCYS"
git push
```

Gửi 3 file .md để điền vào báo cáo (ô **[chờ CI]** ở mục 5.2, 5.6.2 và ô **[chờ kết quả]** ở mục 5.6).

## Cách đọc trước (ghi trước để đối chiếu)

- T2: Δ +0,136 trên mAP ~0,4 với CI cặp thường rộng ±0,01–0,02 → dự kiến CI không chứa 0.
- T3: Δ AP_novel (B1-EN-lr\* − OV-S1P-EN-lr) ≈ +0,037 trên 175 box novel; CI cặp của AP_novel ở các so sánh trước rộng
  ~±0,03–0,07 → nhiều khả năng **chứa 0**, tức "chưa phân biệt được với trần". Báo cáo khi đó viết "ngang trần trong
  phạm vi tập test", vẫn kèm lưu ý trần là cận dưới.
- T1: dự kiến AP_novel của B0-LLMDet thấp như B0 MM-GDINO (0,031), vì cả hai chưa học món Việt.
