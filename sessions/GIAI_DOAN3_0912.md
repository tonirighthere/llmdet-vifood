# 09/12/2026 — Giai đoạn 3 (việc chỉ cần CPU) của kế hoạch xử lý góp ý GVHD

## Đã làm
| Việc | Kết quả |
|---|---|
| p3a — mục 7 code | `eval_ov.py`: Δ = hiệu thực tế trên toàn test (bản cũ in trung bình Δ bootstrap), CI phân vị, mặc định 1.000 mẫu, `--save-boot`. `fast_boot.py` (mới): bootstrap AP kiểu COCO, ghép box một lần, mỗi mẫu chỉ accumulate — khớp tuyệt đối với cách cũ (kiểm 3 mẫu), ~0,1 s/mẫu thay vì ~10 s. `analyze_eval.py` dùng fast_boot (mặc định 1.000; `slow=True` để đối chiếu) và đọc preds.pkl không cần torch (`torchless_pkl.py`). `eval_grounding.py --dump` ghi kết quả từng cụm; `grounding_ci.py` (mới, CPU) tính CI bootstrap theo ảnh cho R@1 / R@n, Δ ghép cặp, hiệu ứng L2_taste − L2. |
| p3b — chạy lại CI (phần có preds) | `EVAL_CI_CLOSED_EN_v2.md` (B3b-EN, B1-EN, B5b best/cuối, 1.000 mẫu): B5b best +0,002 [−0,004; +0,006]. `EVAL_OV_EN_CI_v2.md` (OV-S1, B0, OV-W, B3b-EN\*, 1.000 mẫu): OV-W − OV-S1 = −0,001 [−0,021; +0,012]. Còn lại (OV lr đúng, OV-S1P lr cũ, SigLIP, grounding) chờ preds từ 191 / suy luận lại. |
| p3c — mục 1 | D5 ✓ val (B3 0,250 < B1-v2 0,348 < B3b 0,364); D6 ✓ định trước + val (B1-EN 0,406 > B1-v2 0,348); D15 xác nhận số val. Bảng 17 quyết định đưa vào báo cáo mục 5.1. |
| p3d — mục 2 | Báo cáo: bảng 4 nhóm giám sát ở mục 4.4, bảng 5.6 / 5.6.2 / SigLIP chia nhóm, sửa mọi câu "chưa từng thấy" cho OV-S1P/OV-S1. OV-W-EN xếp vào **giám sát yếu** (tên món novel có trong caption cho LLM). App: tab "Món mới (không có box người vẽ)", giới thiệu nói rõ mức thông tin của từng mô hình. |
| p3g — mục 9 | Câu giới hạn dinh dưỡng / dị ứng ở báo cáo (4.5, 5.9, 7.2) và app (đầu trang + dưới mọi kết quả dinh dưỡng). |
| p3f — một phần | TLTK: bổ sung năm (mục 1, 4, 15, 20), viết lại 27–30 theo nguồn đã đối chiếu, thêm SigLIP (31). Thân bài chưa có trích dẫn [n]. |
| p3h — một phần | Báo cáo v2.5: đính chính Δ từ vựng mở (vd. +0,496 → +0,485; SigLIP +0,346 → +0,324), CI tập đóng 1.000 mẫu. |

## Chưa làm được (lý do)
- p3e (mục 8): cần file báo cáo theo mẫu trường + bảng phân công từ Trường.
- p3b phần còn lại, p3h đầy đủ: cần preds của OV lr đúng, OV-S1P lr cũ (hai seed, gốc), SigLIP, và chạy lại grounding có `--dump` (GPU).

## Lệnh chạy lại khi có preds
```bash
python scripts/vifood54/eval_ov.py --gt grounding_data/vifood54/annotations_en/instances_test.json \
  --ov grounding_data/vifood54/annotations_ov_en/ov_classes.json --baseline OV_S1_EN_lr \
  --pred OV_S1_EN_lr=<...>/preds.pkl --pred OV_S1P_EN_lr=<...>/preds.pkl --pred 'B1_EN_lr*=<...>/preds.pkl' \
  --out grounding_data/vifood54/ov_night/EVAL_OV_EN_lr_CI_v2.md
python scripts/vifood54/eval_grounding.py ... --dump g_test.jsonl   # GPU
python scripts/vifood54/grounding_ci.py --dump g_test.jsonl --baseline B1_EN_lr --out grounding_data/vifood54/EVAL_GROUNDING_CI.md
```
