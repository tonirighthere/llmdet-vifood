# Bàn giao việc còn lại — góp ý GVHD và demo (bản 2, 12/12/2026)

Tài liệu này thay bản 1 (`BAN_GIAO_THANH_VIEN_1212.md`). Đọc theo thứ tự: mục 0 (đang ở đâu) → mục 1 (file nằm
ở đâu) → mục 2 (việc của bạn, làm theo đúng thứ tự) → mục 3 (quy ước) → mục 4 (sự cố đã gặp và cách xử lý).

---

## 0. Trạng thái hiện tại

### 0.1. 9 góp ý của GVHD

| # | Góp ý | Trạng thái | Bằng chứng |
|---|---|---|---|
| 1 | Giao thức dùng tập test (quyết định nào nhìn test) | ✅ Xong | Báo cáo 5.1, bảng D1–D19 |
| 2 | Tách 4 nhóm giám sát, bỏ gọi pseudo-box là zero-shot | ✅ Xong | Báo cáo 4.4; app đổi tên tab |
| 3 | B1-EN-lr huấn luyện đủ 16.000 vòng | ✅ Xong | best vòng 14.000, mAP test **0,543** |
| 4 | OV-S1P-gốc-EN-lr (pseudo-box không lọc, lr đúng) | ✅ Xong | AP_novel **0,495** |
| 5 | SigLIP ở lr đúng + độ trễ | ✅ Xong | 0,071→0,348; 0,556→0,608; trọng số 1.692 MiB, +1,1 s/ảnh (L4, bench_demo 12/12) |
| 6 | Chọn mô hình app theo val; kiểm thử Gemini thật | ✅ Chọn xong; ⏳ kiểm thử | Mặc định **B3b-EN-lr** (R@1 L2 val 0,896) |
| 7 | Khoảng tin cậy đúng cách (Δ thực tế, 1.000 mẫu) | ✅ Xong | Mọi bảng báo cáo v2.7 |
| 8 | Mẫu báo cáo của trường, trích dẫn [n] | ⏳ Chờ mẫu trường | Tài liệu tham khảo đã sửa năm, mục 27–31 |
| 9 | Giới hạn dinh dưỡng / dị ứng | ✅ Xong | Báo cáo 4.5, 5.9, 7.2; app hiện ở đầu trang và dưới kết quả |

### 0.2. Kết quả chốt (không chạy lại, chỉ dùng để đối chiếu)

| Nội dung | Số chốt (CI 95%) | File nguồn trên Drive (`MyDrive/vifood/results_gvhd/`) |
|---|---|---|
| B1-EN-lr đủ lịch (best vòng 14.000) | mAP 0,543, AP50 0,663; − B3b-EN-lr +0,105 [+0,086; +0,127]; − B1-EN +0,160 [+0,135; +0,186] | EVAL_CI_CLOSED_EN_all.md |
| Đường val B1-EN-lr | 0,545 / 0,542 / 0,559 / 0,558 ở vòng 10k / 12k / 14k / 16k | logs/b1_val_curve.txt |
| Trần từ vựng mở (B1-EN-lr*) | AP_novel 0,618 | EVAL_OV_EN_lr_CI.md |
| OV-S1P-EN-lr (pseudo-box lọc) | 0,556 = 90% trần; − trần −0,062 [−0,097; −0,023] | EVAL_OV_EN_lr_CI.md |
| OV-S1P-gốc-EN-lr (không lọc) | 0,495; − bản lọc −0,061 [−0,098; −0,029]; ở lr cũ +0,008 (CI chứa 0) | EVAL_OV_EN_lr_CI.md, EVAL_OV_EN_old_CI.md |
| SigLIP (name_def, v3) ở lr đúng | S1 0,071→0,348; gốc 0,495→0,583; S1P 0,556→0,608; S1P+SigLIP − trần −0,010 [−0,051; +0,036] | EVAL_OV_SIGLIP_EN_lr.md |
| Grounding test (R@1 L2) | B3b-EN-lr 0,896 vs B1-EN-lr 0,633: +0,264 [+0,237; +0,290] | EVAL_GROUNDING_CI.md |
| Chọn mô hình app (val, R@1 L2) | B3b-EN-lr 0,896 vs B1-EN-lr 0,649 | EVAL_GROUNDING_CI_val.md |
| 5.7 chạy lại (199 ảnh, cache Gemini) | Prompt VLM: B3b-EN-lr +0,055 [−0,006; +0,103]; B1-EN-lr −0,048 [−0,095; +0,006] | EVAL_VLM_PROMPT_VARIANTS_{b3blr,b1lr16k}.md |
| LLM (tập đóng, lr đúng) | B5b-fl-lr − B3b-EN-lr −0,016 [−0,027; −0,006] | EVAL_CI_CLOSED_EN_all.md |

**Hai thay đổi kết luận cần nắm khi trình bày:**
1. "Đạt 94% trần, chưa phân biệt được" → **"đạt 90% trần, chênh có ý nghĩa"**. Thêm SigLIP lúc suy luận thì
   0,608, **chưa phân biệt được với trần**.
2. "Lọc pseudo-box bằng SigLIP không cần" → **chỉ đúng ở lr cũ**; ở lr đúng bản lọc hơn 0,061, gần như toàn bộ
   do lớp cơm tấm (0,111 vs 0,497).

### 0.3. Rà soát demo (12/12: rà mã nguồn + chạy bench_demo trên Colab L4; chưa chạy giao diện với Gemini thật)

| # | Điểm kiểm | Kết quả | Xử lý |
|---|---|---|---|
| D1 | Mô hình mặc định tab chính | ✅ B3b-EN-lr đứng đầu danh sách = mặc định, đúng quyết định D7 | – |
| D2 | B1-EN-lr dùng checkpoint mới | ✅ `_best()` lấy best có iter lớn nhất (14.000) nếu file có trong `work_dirs/vifood54_b1_od_en_lr/` | A1 chép file |
| D3 | Tab "Món mới" có bản gốc-lr | ✅ có trong danh sách; ⚠️ cần file `work_dirs/vifood54_ov_goc_od_en_lr/best_*16000.pth` | A1 chép file |
| D4 | Số liệu giao diện | ⚠️ còn số cũ (0,520 / 0,593 / 94%) → **đã sửa** bằng `patch_app_v26.py` (8 chỗ) | đã áp vào mã |
| D5 | Gọi Gemini | ⚠️ Mã gửi `temperature=0.0`; tài liệu Gemini API ghi Gemini 3.6 Flash và 3.5 Flash-Lite đã bỏ temperature/top_p/top_k → có thể lỗi 400 mỗi lần, app chậm rồi rơi về prompt 54 lớp. **Đã sửa:** chỉ gửi temperature cho model cũ | A3 xác minh model nào trả lời |
| D6 | Dự phòng khi Gemini lỗi | ✅ Thiếu khóa / 429 / 503 / 504 / quá 60 s → prompt 54 lớp, ghi rõ trên giao diện | A3 thử 1 ca |
| D7 | Chạy demo trên Colab | ⚠️ Trước đây chỉ chạy được trên server (không có link công khai) → **đã thêm** `GRADIO_SHARE=1` và mode `app` | dùng cho A3 nếu 191 bận |
| D8 | Kiểm tự động không giao diện | **Mới:** `scripts/vifood54/bench_demo.py` (mode `bench`): kiểm checkpoint, đo độ trễ + VRAM, chạy 6 ảnh ví dụ theo caption, thử dự phòng | A2 |
| D9 | Hiệu năng (đo 12/12, L4, `results_gvhd/logs/BENCH_DEMO.md`) | ✅ Detector 222 ms/ảnh, VRAM đỉnh 1.146 MiB; OV + SigLIP 1.335 ms/ảnh (SigLIP +1.111 ms), VRAM đỉnh 3.870 MiB, trọng số SigLIP 1.692 MiB; 6/6 ảnh ví dụ đúng bộ món; dự phòng khi thiếu khóa trả lỗi sau 0,37 s. Gemini 18–30 s/ảnh vẫn là phần chậm nhất | A1 bước 4 đo thêm trên 3090 (tùy chọn) |
| D10 | Chưa từng chạy đầu–cuối với Gemini thật + B3b-EN-lr | ⏳ | **A3 (bắt buộc trước bảo vệ)** |
| D11 | Phông chữ nhãn | Dùng `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf`; máy thiếu phông thì nhãn tiếng Việt lỗi | A1 kiểm `ls` file phông |

---

## 1. File và kết quả nằm ở đâu

| Thứ | Vị trí |
|---|---|
| Mã nguồn | GitHub `tonirighthere/llmdet-vifood`, nhánh `vifood54-en-pipeline` (commit mới nhất sau khi Trường push hôm nay) |
| Báo cáo mới nhất | `Bao_Cao_N3_KHMT_Do_an_KH02_v2.7.docx` (= v2.6 + số đo SigLIP và kiểm tra demo ở 5.6.3, 6.4, 7.2) |
| Script tạo báo cáo | `sessions/edit_v26.py` (v2.5→v2.6), `sessions/edit_v27.py` (v2.6→v2.7); không sửa tay file docx |
| Kết quả đánh giá | Drive `MyDrive/vifood/results_gvhd/` (EVAL_*.md, `dets/`, `grounding/`, `logs/`) |
| Checkpoint mới | `results_gvhd/b1_lr16k/best_coco_bbox_mAP_iter_14000.pth` (~700 MB); `results_gvhd/goc_lr/best_coco_bbox_mAP_iter_16000.pth` |
| Ghi chú cho báo cáo | `sessions/GHI_CHU_BAO_CAO_1112.md`, `sessions/KET_QUA_COLAB_1012.md` |
| Theo dõi tiến độ | Trang "Theo dõi góp ý GVHD" (mã việc p0a…p4m) |

---

## 2. Việc giao

Thứ tự: **A1 → A3** (A2 đã xong); **A4** làm song song bất cứ lúc nào. **A5** là việc của Trường.
Mỗi việc có: mục tiêu · điều kiện trước · các bước · kiểm tra đúng/sai · đầu ra · tiêu chí xong.

### A1. Triển khai bản mới lên server 191 (≈ 30 phút, không cần GPU) — mã tracker p3j

**Mục tiêu:** app trên 191 chạy đúng mô hình và số liệu của báo cáo v2.7.
**Điều kiện trước:** Trường đã push (mục 2 của tin nhắn Trường); quyền ghi `work_dirs` trên 191.

1. Cập nhật mã:
   ```bash
   cd <repo trên 191> && git fetch && git checkout vifood54-en-pipeline && git pull
   git log --oneline -1          # phải là commit Trường báo
   ```
2. Tải 2 checkpoint từ Drive (`results_gvhd/b1_lr16k/` và `results_gvhd/goc_lr/`) rồi đặt đúng chỗ:
   ```bash
   mkdir -p llmdet_vietnamese_food/work_dirs/vifood54_b1_od_en_lr llmdet_vietnamese_food/work_dirs/vifood54_ov_goc_od_en_lr
   mv best_coco_bbox_mAP_iter_14000.pth llmdet_vietnamese_food/work_dirs/vifood54_b1_od_en_lr/
   mv best_coco_bbox_mAP_iter_16000.pth llmdet_vietnamese_food/work_dirs/vifood54_ov_goc_od_en_lr/
   md5sum llmdet_vietnamese_food/work_dirs/vifood54_b1_od_en_lr/*.pth llmdet_vietnamese_food/work_dirs/vifood54_ov_goc_od_en_lr/*.pth
   ```
   Ghi kết quả `md5sum` vào `sessions/A1_191_1212.md`.
3. Kiểm phông và SigLIP:
   ```bash
   ls /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf huggingface/siglip-so400m-patch14-384/model.safetensors
   ```
4. Kiểm nhanh không giao diện (có GPU rảnh thì chạy luôn, đây cũng là A2):
   ```bash
   python scripts/vifood54/bench_demo.py --n 30 --out sessions/BENCH_DEMO_191.md
   ```
   Bảng mục 1 trong file kết quả phải có ✓ ở: B3b-EN-lr, B1-EN-lr, OV-S1P-EN-lr, OV-S1P-gốc-EN-lr.
5. Khởi động lại app:
   ```bash
   tmux kill-session -t vifood54_app 2>/dev/null
   tmux new -d -s vifood54_app 'cd llmdet_vietnamese_food && python app_vifood54.py'
   ```
6. Mở `http://<server>:7862`, kiểm bằng mắt:
   - Tab "Nhận diện 54 món": ô Mô hình mặc định là "B3b-EN-lr: … (mặc định)".
   - Tab "Kết quả thực nghiệm": B1-EN-lr **0.543**, trần **0.618**, "khoảng 90% trần".
   - Tab "Món mới": bảng có dòng OV-S1P-gốc-EN-lr 0,495; ô chọn mô hình có OV-S1P-gốc-EN-lr.

**Sai thì làm gì:** thiếu ✓ ở bước 4 → kiểm lại tên thư mục/tên file (phân biệt hoa thường). App báo lỗi khi mở →
chụp toàn bộ traceback trong `tmux attach -t vifood54_app`, gửi Trường; không sửa mã trên server.
**Đầu ra:** `sessions/A1_191_1212.md` (md5, ảnh chụp 3 tab). **Xong khi:** 6 bước đúng.

### A2. Đo VRAM và độ trễ SigLIP — ✅ ĐÃ XONG 12/12 (Trường, Colab L4); chỉ chạy lại trên 3090 nếu muốn có số của server — mã tracker p2c

**Trường làm được ngay trên Colab** (không cần 191). Chỉ giao thành viên nếu Trường chưa làm.

- Cách 1 (Colab, L4): sau ô setup `!NEED_SIGLIP=1 bash scripts/vifood54/colab/setup_colab.sh`, chạy
  `!bash scripts/vifood54/colab/run_gvhd_colab.sh bench` (khoảng 5 phút). Kết quả: `results_gvhd/logs/BENCH_DEMO.md`.
- Cách 2 (191, RTX 3090): bước 4 của A1.

**Đọc kết quả** (mục 2 của file): "Trọng số SigLIP so400m fp16 trên GPU" (MiB) và "SigLIP thêm vào độ trễ OV"
(ms/ảnh); cột VRAM đỉnh của 3 dòng. Có cả hai máy thì ghi cả hai, ghi rõ tên GPU.
**Xong khi:** có file BENCH_DEMO.md, mục 3 (6 ảnh ví dụ) không có lỗi chạy. Claude dùng số này để thay câu
"mức VRAM 1 GB là ước lượng" ở mục 5.6.3, 6.4 và 7.2.

### A3. Kiểm thử app đầu–cuối với Gemini thật (≈ 2 giờ) — mã tracker p2f, góp ý số 6

**Mục tiêu:** có bằng chứng app chạy đủ 3 bước với mô hình mặc định B3b-EN-lr; số liệu cho mục 6.5 báo cáo.
**Điều kiện trước:** A1 xong (hoặc dùng Colab: mode `app`, xem cuối mục). Có khóa Gemini.

**Bảo mật khóa:** đặt khóa bằng biến môi trường `GEMINI_API_KEY` ngay trên máy chạy app (trên Colab: Colab Secrets).
Không dán khóa vào chat, log, ảnh chụp, commit.

1. **Chọn ảnh** (ghi danh sách vào log trước khi chạy, không đổi giữa chừng):
   - 20 ảnh từ tập test, **không** lấy 6 ảnh trong `demo_examples_vifood54.json`:
     5 ảnh 1 món · 5 ảnh 2–3 món · 5 ảnh mâm ≥ 4 món · 5 ảnh có cặp dễ nhầm
     (bánh chưng/bánh tét, ngao sò/ốc, mì Quảng/cao lầu, bún bò Huế/bún riêu).
   - 5–10 ảnh tự chụp mới (bữa ăn thật, nhiều góc, có 1 ảnh thiếu sáng).
2. **Chạy** từng ảnh ở tab "Nhận diện 54 món": mô hình mặc định, ngưỡng 0,3. Ghi một dòng/ảnh:

   | # | ảnh | nhóm | món đúng (nhãn / tự xác định) | model Gemini trả lời | thời gian Gemini (s) | lỗi dịch vụ | dùng dự phòng 54 lớp? | Gemini liệt kê | món khoanh đúng | thừa | sót | sai số lượng | ghi chú |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|

   Tên model và thời gian đọc ở khung "Gemini (…)" phía trên bảng món.
3. **Thử thêm:**
   - Nút "Khoanh lại theo caption này" trên 2 ảnh (xóa 1 món sai, thêm 1 món sót) → ghi có khoanh đúng không.
   - Tab "Tìm món theo câu": 3 câu (1 món; 2 món có vị trí; 1 câu dùng tên gọi khác như "nước chấm").
   - Tab "Món mới": 2 ảnh có món mới (bánh pía, ốc) với OV-S1P-EN-lr → ghi tên bên trái / bên phải.
   - Dự phòng: tạm bỏ khóa (hoặc đặt khóa sai) → app phải báo lỗi Gemini và vẫn khoanh bằng prompt 54 lớp.
4. **Ảnh chụp màn hình** (tên `p2f_<số>_<mô tả>.png`): 3 ca đúng hoàn toàn · 2 ca sai điển hình · 1 ca dự phòng ·
   1 ca khoanh lại theo caption · 1 ảnh tab "Món mới".
5. **Tổng hợp** vào `share/p2f_1212/LOG.md`:
   - Tỉ lệ ảnh đúng trọn bộ món; precision / recall của Gemini theo cặp ảnh–món (đếm tay từ bảng).
   - Thời gian Gemini: trung vị, lớn nhất; số lần lỗi theo loại; model nào trả lời nhiều nhất.
   - 3 lỗi điển hình nhất kèm ảnh.

**Lưu ý D5:** nếu cột "model Gemini trả lời" luôn là model thứ 3–4, hoặc mọi ảnh đều rơi về dự phòng, dừng lại và báo
Trường ngay (có thể do tham số API).
**Chạy trên Colab thay 191:** ô setup như A2 → ô
`import os; from google.colab import userdata; os.environ['GEMINI_API_KEY'] = userdata.get('GEMINI_API_KEY')` →
`!bash scripts/vifood54/colab/run_gvhd_colab.sh app`, rồi mở link `https://….gradio.live` in ra (link hết hạn sau 72 giờ;
ô đang chạy thì runtime không bị ngắt vì "không hoạt động").
**Xong khi:** 25–30 dòng log + đủ ảnh chụp + LOG.md.

### A4. Rà soát báo cáo v2.7 (≈ 1,5 giờ, làm song song) — mã tracker p3i

**Nguyên tắc:** chỉ ghi lỗi, không sửa file docx (Claude sửa bằng script để mọi phiên bản tái lập được).
Soát trên **v2.7**. Ghi vào bảng: `mục | đoạn/ô (trích 5–10 chữ) | đang ghi | đúng phải là | nguồn (file EVAL + dòng)`.

Đối chiếu từng số với bảng 0.2. Danh sách chỗ đã sửa ở v2.6 và v2.7 (soát hết, theo thứ tự):
1. **Tóm tắt** – đoạn 2 (0,543), đoạn 3 (bước 1, câu mới về detector lr đúng), đoạn 5 (90%, gốc 0,495, SigLIP 0,608).
2. **1.4 Đóng góp** – ý 1 (VLM), ý 6 (90% / 0,618 / 0,608), ý 7 (+0,160).
3. **4.1** – câu "0,384 lên 0,543". **4.3.6** – bảng run -lr (dòng B1-EN-lr, dòng mới OV-S1P-gốc-EN-lr), bảng hai nhóm.
4. **4.4** – bảng 4 nhóm (giám sát yếu có OV-S1P-gốc-EN-lr), "khoảng 90% trần"; 4.4.3 câu cuối; 4.4.5 câu cuối.
5. **5.1** – phần cứng (Colab L4), thống kê 1.000 lần, đoạn đính chính (cập nhật 2.6), bảng D: D7, D15, **D18, D19 mới**.
6. **5.2** – bảng tổng (2 dòng B1-EN-lr), đoạn "Mô hình tốt nhất…", bảng ΔmAP, bảng COCO, đường val, AP theo tần suất.
7. **5.4** – bảng grounding (thêm R@n), câu cụm hương vị, **bảng mới CI grounding**, **bảng mới chọn theo val**.
8. **5.5** – P(Δ>0) của B1-EN (0,29), B5ft-EN (0,89). **5.6.1** – bảng so ghép cặp 1.000 lần, câu cuối đoạn "Bộ lọc…".
9. **5.6.2** – bảng (trần vòng 14.000, dòng gốc-lr), bảng theo lớp (cột gốc-lr, cột trần), đoạn so với trần, đoạn 90%,
   **đoạn mới "Bộ lọc SigLIP có ích khi huấn luyện đúng"**.
10. **5.6.3** – 2 câu đầu, bảng so ghép cặp, câu chi phí, **bảng mới SigLIP lr đúng + 4 ý**, kết luận RQ6.
11. **5.7** – **bảng mới chạy lại** + đoạn kết luận. **6** – mô hình mặc định, danh sách mô hình, tab Món mới, bảng hiệu
    năng (dòng SigLIP), 6.5.
12. **7.1** – bước 1, bước 2, từ vựng mở, bảng RQ (RQ1, RQ3, RQ6). **7.2** – SigLIP, ứng dụng, seed, lr, khoảng tin cậy.
13. **7.3** – bảng ưu tiên. **Phụ lục B, C, D, E** – dòng Colab mới.
14. **v2.7** – 5.6.3 đoạn chi phí SigLIP; 6.4 dòng SigLIP trong bảng hiệu năng + đoạn mới "Kiểm tra tự động trên L4"; 7.2 ý SigLIP (đối chiếu `logs/BENCH_DEMO.md`).

Soát thêm: không còn câu nào ghi "1 GB VRAM"; câu nào còn ghi "0,520" mà **không** kèm "vòng 10.000 / bản 2.5" là lỗi; mọi "94%" phải đi cùng "bản 2.5".
**Đầu ra:** `sessions/A4_soat_v27.md`. **Xong khi:** soát đủ 14 nhóm, kể cả khi không có lỗi (ghi "không lỗi").

### A5. Việc của Trường (không giao)
- **p3e:** gửi file mẫu báo cáo của trường + bảng phân công; sửa đoạn "gameplay" trong lời cảm ơn. Chặn p3f
  (gắn trích dẫn [n]) và bản nộp cuối.

### Tùy chọn (chỉ khi còn ≥ 3 ngày trước hạn nộp)
| Việc | Vì sao | Chi phí |
|---|---|---|
| Seed 2 cho OV-S1P-EN-lr và OV-S1P-gốc-EN-lr | Chênh lọc / không lọc (0,061) mới 1 seed | 2 × ~4 h L4 (~14 unit) |
| 5.7 trên đủ 414 ảnh | Mẫu 199 ảnh không ngẫu nhiên | quota Gemini + ~10 phút GPU |
| Giai đoạn 4 (sửa nhánh LLM, p4a–p4m) | Sau khi nộp | ~165–230 unit |

---

## 3. Quy ước làm việc

- Nhánh `vifood54-en-pipeline`; không commit `workspace/`, checkpoint `.pth`, khóa API, file `.env`/`.gemini_key`.
- Commit message dạng `A1: …`, `A3: log kiểm thử …` để Trường lọc được.
- Kết quả mới đặt trong `sessions/` (văn bản) hoặc `share/` (ảnh, log); không ghi đè file `results_gvhd/EVAL_*.md`.
- Báo cáo: không sửa docx; gửi bảng lỗi (A4) cho Trường.
- Gặp lỗi: gửi nguyên traceback + lệnh đã chạy + commit (`git log --oneline -1`); không sửa mã trên server.

## 4. Sự cố đã gặp và cách xử lý

| Hiện tượng | Nguyên nhân | Xử lý |
|---|---|---|
| Colab mất kết nối sau ~1 giờ dù đang train | lệnh chạy trong Terminal không tính là "hoạt động" | luôn chạy trong **ô code**; máy cá nhân không để ngủ |
| `KeyError '__version__'` khi build mmcv | Python 3.13 (PEP 667) | `setup_colab.sh` đã vá sẵn |
| Torch 2.14 không build được mmcv | Colab bản mới | `setup_colab.sh` cài torch 2.10.0 |
| Chọn nhầm checkpoint best cũ | 2 file best cùng thư mục | mã đã chọn iter lớn nhất (`sort -V`, `_best()`) |
| `!! thiếu …zip` | lối tắt Drive đặt sai tài khoản | thêm lối tắt bằng tài khoản chạy Colab vào `vifood/data` |
| `!! zip không có pseudo_goc` | thư mục tên `annotations_ov_en_goc` | `data2` đã xử lý (commit 27cb277) |
| SigLIP lỗi `Cannot handle this data type (1,1,84)` | hộp suy biến 1–3 px | `siglip_util.crop` phóng tối thiểu 8 px |
| Mọi ảnh rơi về prompt 54 lớp | khóa thiếu / quota 429 / tham số API | xem dòng "Gemini: ⚠️ …" trên app; báo Trường |
