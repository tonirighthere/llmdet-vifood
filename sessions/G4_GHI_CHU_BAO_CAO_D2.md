# Ghi chú cho báo cáo: tập D2 (ảnh web 8 món novel) và tập đo pseudo-box — 16/12/2026

Mục đích: lưu lại các quyết định phương pháp, số liệu và cách lập luận về **tính toàn vẹn dữ liệu** của tập D2, để viết mục "Sửa nhánh LLM theo LLMDet" trong báo cáo mới. Các quy tắc đều được ghi vào `PLAN_LLM_GROUNDINGCAP.md` (mục 9.4–9.5) **trước** khi có kết quả tương ứng.

## 1. Vì sao cần D2 và D2 là gì
- LLMDet học từ vựng mở nhờ dữ liệu **ảnh không có box**. Quy trình: caption → cụm danh từ → teacher sinh pseudo-box (nhánh LCS, lỗi L2 của bản cũ).
- D2 gồm ảnh web của **8 món novel** (bánh giò, bánh pía, cao lầu, cơm tấm, nem chua, súp cua, ốc, quẩy).
- Nhãn duy nhất của D2 là **nhãn mức ảnh**, tức thư mục thu ảnh, nên đây là **giám sát yếu mức ảnh**, không phải zero-shot.
- Món novel **không bao giờ xuất hiện kèm box GT**: 588 ảnh train ViFood có món novel bị bỏ khỏi D1′.

## 2. Thu ảnh bán tự động (plan 9.4)

| Bước | Công cụ | Vai trò |
|---|---|---|
| Nguồn mở có giấy phép | Openverse, Wikimedia Commons (`auto_collect.py`) | Ghi giấy phép và tác giả vào `sources.csv` |
| Trang món ăn | Điện máy XANH, Foody, Cookpad, trang người dán (`page_crawl.py`) | Tôn trọng robots.txt, ≥ 1 s mỗi tên miền |
| Người gom URL ảnh | Pinterest, Cookpad, Foody: người tự cuộn, đoạn script ghi URL ảnh đang hiển thị | Không đăng nhập tự động, không vượt CAPTCHA |
| Lọc tự động | `clean_crawl.py` | Bỏ ảnh hỏng, nhỏ, xám; **trùng gần (dHash ≤ 6) với bất kỳ ảnh ViFood-54 nào, kể cả val/test**; trùng nội bộ |
| VLM gợi ý | Qwen3-VL-8B, câu hỏi **trắc nghiệm không lộ món đích** (`vlm_screen.py`) | Chỉ gợi ý keep / check / reject |
| Người duyệt | Trang lưới HTML (`make_review.py`) + `apply_review.py` | **Quyết định cuối**; có người loại thì loại |

- **Không dùng** SigLIP đã fine-tune trên ViFood, cũng không dùng ảnh novel của ViFood, để chọn ảnh D2. Dùng thì nhãn novel bị lộ vào dữ liệu train OV.
- Không cào Google/Bing: Custom Search JSON API đã đóng với khách mới, Bing Search API đã ngừng 8/2025, và việc cào vi phạm điều khoản.
- **Nhóm duyệt** (ghi trước khi duyệt):
  - chỉ ảnh VLM keep/check, cộng loại "soft" (VLM loại chỉ vì chọn một món dễ nhầm);
  - ≤ 3 ảnh mỗi trang nguồn (tránh nhiều ảnh cùng một mẻ món);
  - ≤ 260 ảnh mỗi món.

Số liệu thu:
- Vòng 1 (nguồn mở): 1.119 ảnh sạch, rất ít ảnh dùng được.
- Vòng 2 (trang món ăn + Pinterest): 5.285 ảnh.
- Vòng 3 (bổ sung bánh giò, bánh pía, cao lầu, quẩy): **6.155 ảnh sạch**.
- Nhóm duyệt: **2.040 ảnh**.

## 3. Độ tin cậy của VLM (số đo phụ, nên đưa vào báo cáo)
- Mẫu 120 ảnh VLM chấm keep/check (15 ảnh/món, seed 0): người gán box xác nhận **33 ảnh sai món**, tức độ chính xác của VLM khoảng **72,5% (87/120)**.

| Món | sai / 15 | Món | sai / 15 |
|---|---|---|---|
| súp cua | 7 | cao lầu | 4 |
| bánh giò | 6 | ốc | 3 |
| nem chua | 5 | bánh pía | 2 |
| quẩy | 5 | cơm tấm | 1 |

- Kết luận: VLM 8B **chỉ dùng được để lọc rác và xếp hạng**. Khâu duyệt tay là **bắt buộc**, nhất là với các món có món dễ nhầm (súp cua ↔ cháo/súp khác, bánh giò ↔ bánh chưng/bánh tẻ).
- Bổ sung khi có `GATE_G41_final.md`: độ khớp VLM–người theo từng món, số ảnh "VLM loại → người giữ" (ảnh soft được cứu lại).

## 4. Tập đo pseudo-box: quy tắc toàn vẹn dữ liệu (quan trọng)
1. **Mục đích duy nhất**: đo precision/recall của pseudo-box mà teacher sinh ra. **Không** dùng để chọn ngưỡng, **không** dùng để train.
2. **Quy ước gán**:
   - chỉ vẽ box cho **món đích** (món của thư mục), mỗi chiếc/đĩa/tô là một box, theo quy ước khung của ViFood-54;
   - P/R tính **cùng lớp, IoU ≥ 0,5**, giống `make_pseudo_boxes.py`, để so được với mốc OV-S1P gốc (P 0,619 / R 0,606);
   - ảnh đã xoay theo EXIF.
3. **Ảnh sai món không được gán và không được tính.**
   - Thành viên xóa 33 ảnh sai món khỏi task. Các ảnh này được ghi thành quyết định **loại** (`cvat_annot`), nên chúng cũng không vào D2.
   - **Không "điền cho đủ 120/120"** bằng cách vẽ box món đích lên ảnh sai món. Làm vậy là **làm sai lệch dữ liệu**: tập đo và D2 đều chứa nhãn sai, và hội đồng sẽ không chấp nhận.
4. **Số lượng ảnh đo không làm P/R tăng hay giảm.**
   - P/R là **tỉ lệ**. Thêm ảnh chỉ làm khoảng tin cậy **hẹp lại**, tức số đo ổn định hơn. Giá trị chỉ phụ thuộc vào chất lượng teacher.
   - Vì vậy báo cáo P/R **kèm khoảng tin cậy** (bootstrap theo ảnh), và ghi rõ số ảnh đo theo từng món.
5. **Bổ sung mẫu (tùy chọn, ghi trước):**
   - Sau `apply`, rút thêm ảnh **từ D2 cuối** (đã được người xác nhận đúng món), ngẫu nhiên với **seed 1**, đủ để mỗi món trở lại khoảng 15 ảnh.
   - Đây là cách hợp lệ duy nhất để tăng số ảnh đo.
   - Ghi rõ trong báo cáo: phần mẫu gốc rút từ nhóm duyệt trước khi duyệt xong; phần bổ sung rút từ D2 cuối.
6. **Hạn chế cần ghi:**
   - mẫu gốc chỉ gồm ảnh VLM keep/check, chưa gồm ảnh soft;
   - ảnh thu ở vòng 3 chỉ có mặt trong mẫu bổ sung, nếu có làm;
   - nếu không bổ sung, P/R theo từng món chỉ để tham khảo (8–14 ảnh/món), chỉ dùng **số tổng** để xét cổng (P ≥ 0,6, R ≥ 0,5).

## 5. Bảng số cần điền khi viết báo cáo
- [ ] `GATE_G41_final.md`: số ảnh D2 cuối theo món; độ khớp VLM–người; số ảnh soft được giữ; số ảnh hai người bất đồng.
- [ ] Số ảnh đo P/R còn trong D2 cuối (`in_final`) theo món; có bổ sung mẫu hay không.
- [ ] P/R pseudo-box (tổng + theo món, CI 95%); số ảnh bị bỏ vì có dưới 3 box; món nào phải nới xuống ≥ 2 box (plan 9.4 điểm 6).
- [ ] Thống kê caption D2 (`D2_REPORT_B.md`).
- [ ] MD5 của file pseudo-box và annotations E2 (khóa trước khi train).

## 6. Kết quả cổng cuối G4.1 (16/12, `GATE_G41_final.md`)

| Món | Người duyệt | Nhóm duyệt | VLM keep/check/reject | **Giữ** | Khớp VLM–người | VLM giữ → người loại | VLM loại → người giữ |
|---|---|---|---|---|---|---|---|
| bánh giò | Trường | 260 | 105/30/125 | **120** | 86% | 26 | 11 |
| bánh pía | Trường | 260 | 90/32/138 | **150** | 84% | 7 | 35 |
| cao lầu | Trường | 260 | 181/27/52 | **198** | 94% | 13 | 3 |
| cơm tấm | Trường | 260 | 260/0/0 | **235** | 90% | 25 | 0 |
| nem chua | Tuấn | 260 | 152/25/83 | **138** | 85% | 39 | 0 |
| súp cua | Tuấn | 260 | 189/21/50 | **148** | 60% | 83 | 21 |
| ốc | Tuấn | 260 | 260/0/0 | **202** | 78% | 58 | 0 |
| quẩy | Tuấn | 220 | 190/11/19 | **120** | 60% | 84 | 3 |

- **Tổng D2 = 1.311 ảnh.** Cả 8 món đạt cổng ≥ 120.
- Khớp VLM–người toàn bộ: 80,0%. Số ảnh hai người duyệt bất đồng (người duyệt và người gán box): 12.
- Bánh giò và quẩy **đúng bằng 120**. Nếu lọc "≥ 3 box" ở p4h làm một trong hai món tụt dưới 120 thì nới thành ≥ 2 box cho riêng món đó (plan 9.4 điểm 6).
- Ảnh soft được người cứu lại: 73 ảnh, chủ yếu bánh pía (35), súp cua (21), bánh giò (11). Đây là bằng chứng cho thấy đưa nhóm soft vào duyệt là cần thiết.
- Súp cua và quẩy có tỉ lệ khớp thấp (60%): VLM giữ nhiều ảnh sai (83 và 84 ảnh), người duyệt phải loại.
- Ảnh đo P/R còn trong D2 cuối: **82/87**. Mẫu bổ sung (topup): chưa làm.

## 7. Kiểm chứng cụm bằng Gemma (p4g, plan 9.6–9.7)
- Gemma-4-12B (FP8 trên L4) hỏi từng cụm, ngưỡng P(yes) ≥ 0,5.
  - Bị bác: D1 10,0% (31.365 cụm), D2 9,3% (13.078 cụm).
  - Riêng cụm dish bị bác 14,6% (D1) và 15,6% (D2).
- Soát tay 100 cụm dish bị bác: **gần như tất cả đúng với ảnh**. Gemma không biết tên món Việt nên bác nhầm.
- Theo quy tắc ghi trước: cụm dish không theo Gemma. D2 dựa vào người duyệt; D1 dựa vào việc khớp box GT. Component/chunk vẫn theo Gemma.
- Bài học cho báo cáo: mô hình kiểm chứng tổng quát không đủ kiến thức về miền món Việt. Kiểm chứng **tên món** phải dựa vào người hoặc box GT. Kiểm chứng **chi tiết mô tả** thì dùng VLM được.
