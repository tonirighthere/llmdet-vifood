# 28/11/2026 (22:20) — Plan cơ bản chạy tiếp trên server 191

> **Đã được thay bằng `PLAN_CUOI_2026-11-28.md` (28/11, 23:30).** Chỉ dùng file này để tra chi tiết.

Đây là bản rút gọn, chạy được ngay, của `PLAN_2026-11-28_huong_tiep_theo.md`. Bản này đã cập nhật theo kết quả kiểm tra rò
rỉ (`grounding_data/vifood54/ov_night/kiem_tra_leakage/KET_LUAN.md`). Chỉ giữ những việc có lợi nhất trên mỗi giờ GPU.
Mỗi đêm chạy **một** lần train 16k iter (thực tế khoảng 8–8,5 giờ khi GPU dùng chung).

Hiện trạng lúc lập: GPU còn khoảng 17 GB trống; ổ `/` còn 6,5 GB; tmux `training` đã có.

## 0. Thứ tự (cập nhật 28/11 23:00: thêm 3 hạng mục ở mục G; 22:40 bản sửa giao thức: mục 0b)

Từ nay tới ngày đóng băng 7/12 còn **9 đêm GPU**, mỗi đêm một lần train.

| Khi nào | Việc | GPU | Lý do |
|---|---|---|---|
| **Đêm T7 28/11** | **A. OV-S1P-EN-goc**: pseudo-box bản gốc, không có C1–C3 | ~8,5 h | hàng giám sát yếu **sạch** cộng ablation C1–C3; không cần cổng |
| Ngày CN 29/11 | **G1. B0-LLMDet zero-shot** | ~10 phút | lấp ô "[chờ kết quả]" trong báo cáo |
| | **B.** CI cho các hàng + SigLIP, phân rã lỗi | ~0 | bảng OV đủ CI |
| | **C.** B3b-EN + SigLIP (tập đóng) | ~1 h | đòn bẩy lớn nhất cho kết quả chính |
| | **D1.** Preds vòng 2 và cổng chất lượng | ~15 phút | chuẩn bị cho đêm 30/11 |
| | **E.** Dọn ổ `/` | – | còn 6,5 GB |
| **Đêm CN 29/11** | **G2. B1-L-EN** (khởi tạo LLMDet) | ~8,5 h | câu hỏi trung tâm của đề tài: giám sát LLM ở quy mô pretrain có giúp món Việt không |
| **Đêm T2 30/11** | **D2. OV-S1P2-EN** (vòng 2; luôn train, không dùng cổng box thật) | ~8,5 h | ablation tự huấn luyện |
| **Đêm T3 1/12** | **F. B1-EN với LR đúng dự định** (tắt `auto_scale_lr`) | ~8,5 h | đo xem lỗi LR làm mất bao nhiêu |
| **Đêm T4 2/12** | **G4. B5b với bước căn chỉnh đúng paper** (khóa LoRA) | ~8–10 h, có thể kéo sang sáng 3/12 | sửa chỗ lệch so với paper |
| **Đêm T5 3/12** | **S2. B1-EN seed 2** (`randomness.seed=2`) | ~8,5 h | đo dao động do seed, dùng làm ngưỡng cho G2, F, G4 (mục 0b) |
| Đêm 4–6/12 | dự phòng: chạy bù đêm hỏng; OV-S1-L-EN nếu G2 thắng; seed 2 cho S1P | – | kết quả sau 4/12 chỉ vào phụ lục |

Nếu mất đêm thì cắt theo thứ tự từ cuối lên: dự phòng → G4 → D2 → F. **A, G2 và S2 giữ bằng mọi giá** (S2 có thể chạy
sớm hơn nếu một đêm khác hỏng). Ngày 29/11 nhiều việc: nếu không kịp thì đẩy C sang 30/11, vì C không cần đêm GPU.
Ban ngày từ 30/11: đánh giá kết quả đêm trước, rồi làm demo, luận văn, slide (`PLAN_2026-11-28_huong_tiep_theo.md`
mục H4–H5).

Quy tắc chung:
- Chỉ chọn trên val (OV thì chỉ dùng lớp base). Test chạy một lần.
- Các cổng quyết định ghi sẵn bên dưới, không sửa sau khi xem số.
- Luôn chạy trong tmux bằng `-t =training`. Biến thể OV chạy qua `scripts/vifood54/run_ov_variant.sh`: script chờ GPU
  trống, kiểm tra vòng 1 còn nguyên, chạy smoke rồi mới train.

## 0b. Quy tắc giao thức chốt trước (22:40 ngày 28/11, trước khi chạy bất kỳ việc nào trong plan này)

Các quy tắc này sửa ba lỗi của bản trước:
- có cổng chọn hàng chính dựa trên test;
- cổng vòng 2 dùng box thật của train;
- các so sánh tập đóng chỉ có 1 seed.

1. **Hàng chính chốt từ bây giờ, không đổi theo kết quả test.**

| Nhóm | Hàng chính (luôn là số chính trong luận văn) | Hàng ablation (luôn báo cáo, không thay hàng chính) |
|---|---|---|
| OV giám sát yếu | OV-S1P-EN (vòng 1, C1–C3), 0,377 | OV-S1P-EN-goc (A), OV-S1P2-EN (D) |
| OV + SigLIP | OV-S1P-EN + SigLIP v3 `name_def`, 0,564 | các bản + SigLIP của goc và S1P2 |
| Tập đóng: detector | B3b-EN | B1-L-EN (G2), B1-EN-lrfix (F), B1-EN seed 2 (S2) |
| Tập đóng: hệ thống | B3b-EN + SigLIP (C), với cấu hình chọn trên val | – |
| LLM | B5b (như đã báo cáo) | B5b-fl (G4) |

   Demo được dùng mô hình tốt nhất theo test, nhưng phải ghi rõ trong app và slide rằng lựa chọn này dựa trên test.

2. **Không dùng box thật của train để ra quyết định nào nữa.** Vòng 2 (D) luôn được train. Precision và recall trên box
   thật chỉ dùng để chẩn đoán, ghi trong `PSEUDO_REPORT_r2.md`. Việc chọn C1–C3 ở vòng 1 (đã làm) ghi vào mục hạn chế.

3. **Ngưỡng hiệu ứng cho các so sánh tập đóng 1 seed (G2, F, G4).**
   - Gọi `δ_seed` = |mAP test (B1-EN seed 2) − mAP test (B1-EN)|, đo ở S2.
   - Một Δ được coi là **phân biệt được** khi CI 95% không chứa 0 **và** |Δ| > max(0,01; δ_seed).
   - Nếu S2 chưa xong khi viết luận văn thì dùng ngưỡng 0,01 và ghi rõ.
   - Với OV, Δ của S1P (+0,297) lớn hơn rất nhiều mọi mức dao động hợp lý, nên không cần seed để giữ kết luận.

4. **G2 đọc kèm F.** B1-L-EN chạy với LR thấp (×0,125) giống B1-EN. Nếu F cho thấy LR đúng làm mAP val tăng ≥ 0,02,
   thì kết luận của G2 chỉ có giá trị ở LR thấp. Phải ghi rõ điều kiện này.

5. **So sánh nhiều lần.** Có khoảng 10 phép so Δ ở mức 95%. Luận văn ghi một câu rằng có thể có một kết quả dương tính
   giả; các kết luận chính chỉ dựa trên Δ lớn (OV) hoặc trên nhiều phép so cùng chiều.

6. **Đóng băng số liệu cho luận văn ngày 4/12; đóng băng code và demo ngày 7/12.** Kết quả về sau ngày 4/12 chỉ vào phụ
   lục hoặc slide phụ. Nếu ngày bảo vệ thật khác 8–10/12 thì dời cả hai mốc theo.

## 1. Vì sao không gọi lại `run_ov_en.sh pseudo`

- `make_pseudo_boxes.py` ghi vào `--ov-dir` (mặc định `annotations_ov_en/`). Gọi lại sẽ ghi đè các file của vòng 1
  (`train_od_rfs_pseudo.jsonl`, `label_map_pseudo.json`, `class_drop_pseudo.json`). Nó cũng ghi đè cache
  `weak/siglip_probs_novel.npz` mỗi khi box ứng viên khác đi.
- Hàm `train()` thấy `vifood54_ov_s1p_od_en/iter_16000.pth` đã có nên sẽ bỏ qua train. `test_ckpt s1p` cũng bỏ qua vì
  `preds.pkl` đã có.

→ Mỗi biến thể dùng **một thư mục dữ liệu riêng** và **một config riêng**. Không động vào `annotations_ov_en/` và
`vifood54_ov_s1p_od_en/`.

Chuẩn bị chung (CPU, 1 phút): sao lưu dữ liệu vòng 1 trước.

```bash
cd /mnt/atin_t2/tuan/SoPSoP
OV=grounding_data/vifood54/annotations_ov_en
mkdir -p $OV/_backup_r1_siglip && cp $OV/*pseudo* $OV/weak/siglip_probs_novel.npz $OV/_backup_r1_siglip/
md5sum $OV/_backup_r1_siglip/* > $OV/_backup_r1_siglip/MD5SUMS
```

Thư mục dữ liệu cho một biến thể (`<tag>` = `goc` hoặc `r2`): dùng symlink tới file đầu vào, còn đầu ra là file thật.

```bash
mk_ovdir() {  # mk_ovdir goc|r2
  local d=grounding_data/vifood54/annotations_ov_en_$1 s=$PWD/grounding_data/vifood54/annotations_ov_en
  mkdir -p $d/weak
  for f in ov_classes.json train_od.jsonl class_drop.json label_map_base.json instances_val_base.json; do ln -sf $s/$f $d/$f; done
  for f in weak_novel.jsonl instances_weak_novel.json weak_novel_oracle.jsonl; do ln -sf $s/weak/$f $d/weak/$f; done
}
```

Config cho một biến thể: chép config S1P, chỉ đổi `ov_dir`.

```bash
cd llmdet_vietnamese_food/configs
sed "s#annotations_ov_en/#annotations_ov_en_goc/#" grounding_dino_swin_t_vifood54_ov_s1p_od_en.py \
  > grounding_dino_swin_t_vifood54_ov_s1p_goc_od_en.py     # (r2: tương tự, đuôi _r2, tên s1p2)
grep -n "ov_dir =" grounding_dino_swin_t_vifood54_ov_s1p_goc_od_en.py   # phải ra annotations_ov_en_goc/
```

Vì `_base_` (OV-S1) vẫn trỏ `annotations_ov_en/`, phần val (chỉ lớp base) và test giữ nguyên.

## 2. A — OV-S1P-EN-goc (đêm 28/11)

```bash
cd /mnt/atin_t2/tuan/SoPSoP && mk_ovdir goc
cd llmdet_vietnamese_food
# 1) pseudo-box bản gốc từ preds OV-S1-EN có sẵn (CPU, không cờ --siglip / --drop-unlabeled)
python ../scripts/vifood54/weak/make_pseudo_boxes.py --ov-dir ../grounding_data/vifood54/annotations_ov_en_goc \
  --src novel ../grounding_data/vifood54/annotations_ov_en/weak/weak_novel.jsonl \
              ../grounding_data/vifood54/annotations_ov_en/weak/instances_weak_novel.json \
              work_dirs/vifood54_ov_weak_preds_novel/preds.pkl \
  --oracle ../grounding_data/vifood54/annotations_ov_en/weak/weak_novel_oracle.jsonl \
  --report ../grounding_data/vifood54/ov_night/PSEUDO_REPORT_goc_lai.md
diff <(grep "^| " ../grounding_data/vifood54/PSEUDO_REPORT_goc.md) <(grep "^| " ../grounding_data/vifood54/ov_night/PSEUDO_REPORT_goc_lai.md) \
  && echo "khớp bản gốc 27/11"
# 2) smoke 40 iter (~5 phút): config đọc được dữ liệu mới
python mmdet_train.py configs/grounding_dino_swin_t_vifood54_ov_s1p_goc_od_en.py --work-dir work_dirs/vifood54_ov_s1p_goc_od_en_smoke \
  --amp --cfg-options train_cfg.max_iters=40 train_cfg.val_interval=40 default_hooks.checkpoint.interval=40
```

Đạt khi:
- bảng báo cáo khớp `PSEUDO_REPORT_goc.md` (1453 box, P 0,619, R 0,606);
- log smoke có "Scaling the original LR by 0.125" (giống S1 / S1P) và loss có giá trị.

Sau đó train qua đêm:

```bash
cd /mnt/atin_t2/tuan/SoPSoP
tmux new-window -t =training -n goc
tmux send-keys -t =training:goc 'cd llmdet_vietnamese_food && python mmdet_train.py configs/grounding_dino_swin_t_vifood54_ov_s1p_goc_od_en.py --work-dir work_dirs/vifood54_ov_s1p_goc_od_en --amp 2>&1 | tail -n 200 > work_dirs/vifood54_ov_s1p_goc_od_en.log; python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py $(ls work_dirs/vifood54_ov_s1p_goc_od_en/best_coco_bbox_mAP_iter_*.pth | head -1) --work-dir work_dirs/vifood54_ov_en_test_s1p_goc --out work_dirs/vifood54_ov_en_test_s1p_goc/preds.pkl' Enter
```

Sáng 29/11, đánh giá:
1. Thêm `"OV_S1P_goc_EN s1p_goc"` vào vòng lặp `for x in ...` ở cuối `run_ov_en.sh`, rồi chạy
   `BOOT=300 bash scripts/vifood54/run_ov_en.sh eval`.
2. Chạy SigLIP v3 (`name_def`) trên preds mới.
3. Chạy `ov_decompose_novel.py`.

Cách đọc:

| Kết quả | Viết trong luận văn |
|---|---|
| Δ AP_novel của goc so với S1, CI không chứa 0 | pseudo-box từ nhãn mức ảnh giúp ngay cả khi **không** dùng box thật để chọn: hàng sạch này củng cố kết luận chính |
| goc so với S1, CI chứa 0 | phần lớn lợi ích cần đến bước lọc C1–C3; ghi rõ cùng mục hạn chế |
| S1P (C1–C3) so với goc | ablation về tác dụng của C1–C3, báo cáo Δ kèm CI. **Không** đổi hàng chính (mục 0b.1) |

## 3. B — CI cho các hàng + SigLIP (ngày 29/11, CPU)

Code nhỏ:
1. `analyze_eval.load_dets()`: nếu đường dẫn kết thúc bằng `.json` thì đọc thẳng danh sách det kiểu COCO.
2. `ov_decompose_novel.py`: dùng `load_dets` thay đoạn `pickle.load`.

Kiểm tra: cho file v3 của S1 qua `eval_ov.py`, phải ra lại đúng 0,414 / 0,482.

```bash
cd /mnt/atin_t2/tuan/SoPSoP
W=llmdet_vietnamese_food/work_dirs; EN=grounding_data/vifood54/annotations_en; OVC=grounding_data/vifood54/annotations_ov_en/ov_classes.json
for m in s1 w s1p s1p_goc; do   # s1p_goc sau khi A xong; lần đầu chạy SigLIP ~5 phút GPU, các lần sau dùng cache
  python scripts/vifood54/ov_siglip_rescore.py --name x --pred $W/vifood54_ov_en_test_$m/preds.pkl --gt $EN/instances_test.json \
    --ov $OVC --text name_def --save v3:$W/vifood54_ov_en_test_$m/siglip_v3.json
done
python scripts/vifood54/eval_ov.py --gt $EN/instances_test.json --ov $OVC --bootstrap 300 --baseline OV_S1_EN \
  --pred OV_S1_EN=$W/vifood54_ov_en_test_s1/preds.pkl --pred OV_S1P_EN=$W/vifood54_ov_en_test_s1p/preds.pkl \
  --pred OV_S1P_goc_EN=$W/vifood54_ov_en_test_s1p_goc/preds.pkl \
  --pred OV_S1_EN_SIG=$W/vifood54_ov_en_test_s1/siglip_v3.json --pred OV_W_EN_SIG=$W/vifood54_ov_en_test_w/siglip_v3.json \
  --pred OV_S1P_EN_SIG=$W/vifood54_ov_en_test_s1p/siglip_v3.json --pred OV_S1P_goc_EN_SIG=$W/vifood54_ov_en_test_s1p_goc/siglip_v3.json \
  --pred "B3b_EN*=$W/vifood54_en_test_b3b/preds.pkl" --out grounding_data/vifood54/EVAL_OV_SIGLIP_EN_CI.md
# chạy lại lệnh trên với --baseline OV_S1P_EN (đo riêng phần SigLIP và C1–C3) và với --baseline "B3b_EN*" (xem "vượt trần" có phân biệt được không), đổi --out
for m in s1 s1p; do python scripts/vifood54/ov_decompose_novel.py $EN/instances_test.json $W/vifood54_ov_en_test_$m/siglip_v3.json $OVC \
  > grounding_data/vifood54/ov_night/decompose_${m}_siglip.txt; done
```

## 4. C — B3b-EN + SigLIP, tập đóng 54 lớp (ngày 29/11, ~1 giờ GPU)

Checkpoint: `work_dirs/vifood54_b3b_ft_en/best_coco_bbox_mAP_iter_7000.pth`, cùng checkpoint đã sinh
`vifood54_en_test_b3b/preds.pkl`. Config test: `grounding_dino_swin_t_vifood54_b1_od_en.py`.

1. Code: thêm cờ `--closed` vào `ov_siglip_rescore.py`. Khi có cờ này, tính AP trên đủ 54 lớp và không cần `--ov`;
   biến thể v2 không áp dụng.
2. Sinh preds val (~3 phút):

```bash
cd llmdet_vietnamese_food
V=../grounding_data/vifood54/annotations_en/instances_val.json
python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py work_dirs/vifood54_b3b_ft_en/best_coco_bbox_mAP_iter_7000.pth \
  --work-dir work_dirs/vifood54_en_val_b3b --out work_dirs/vifood54_en_val_b3b/preds.pkl \
  --cfg-options test_dataloader.dataset.ann_file=$V test_evaluator.ann_file=$V
```

3. Trên **val**: so {goc, v1, v3} × {`name`, `name_def`} × `topb` {20, 40}. Chọn cấu hình có mAP val cao nhất và ghi lựa
   chọn vào file **trước** khi chạy test.
4. Test một lần với cấu hình đã chọn. Bootstrap ghép cặp so với B3b-EN (dùng `analyze_eval.py` / `EVAL_EN_PAIRED`),
   rồi chạy `decompose_errors.py`. Kết quả ghi ra `grounding_data/vifood54/EVAL_SIGLIP_CLOSED_EN.md`.

| Δ mAP54 so với B3b-EN (CI 95%) | Quyết định |
|---|---|
| CI không chứa 0 và Δ ≥ +0,03 | bật SigLIP mặc định ở tab "Nhận diện 54 món"; thêm hàng vào bảng chính |
| CI không chứa 0, Δ < +0,03 | đưa vào bảng; trong demo để thành ô tùy chọn, mặc định tắt |
| CI chứa 0 | ghi kết quả âm; SigLIP chỉ dùng ở tab OV |

## 5. D — Vòng 2 pseudo-box (preds ngày 29/11, train đêm 30/11 nếu qua cổng)

```bash
cd /mnt/atin_t2/tuan/SoPSoP && mk_ovdir r2      # weak/ riêng -> cache SigLIP riêng, không đè vòng 1
cd llmdet_vietnamese_food
A=../grounding_data/vifood54/annotations_ov_en/weak/instances_weak_novel.json; O=work_dirs/vifood54_ov_weak_preds_novel_r2
python mmdet_test.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py work_dirs/vifood54_ov_s1p_od_en/best_coco_bbox_mAP_iter_16000.pth \
  --work-dir $O --out $O/preds.pkl --cfg-options test_dataloader.dataset.ann_file=$A test_evaluator.ann_file=$A \
  test_evaluator.format_only=True test_evaluator.outfile_prefix=$O/fmt
python ../scripts/vifood54/weak/make_pseudo_boxes.py --ov-dir ../grounding_data/vifood54/annotations_ov_en_r2 \
  --src novel ../grounding_data/vifood54/annotations_ov_en/weak/weak_novel.jsonl $A $O/preds.pkl \
  --oracle ../grounding_data/vifood54/annotations_ov_en/weak/weak_novel_oracle.jsonl \
  --siglip --drop-unlabeled --report ../grounding_data/vifood54/PSEUDO_REPORT_r2.md
md5sum -c ../grounding_data/vifood54/annotations_ov_en/_backup_r1_siglip/MD5SUMS   # vòng 1 còn nguyên
```

Tham số giữ nguyên như vòng 1, không chỉnh. Preds của S1P có điểm cho cả lớp novel; cụm vẫn được chọn theo điểm
không phân lớp (max mọi nhãn), nên code không cần sửa.

**Không có cổng** (mục 0b.2). Vòng 2 luôn được train. Precision và recall trên box thật so với vòng 1 (P 0,825 /
R 0,543) chỉ dùng để chẩn đoán.

Toàn bộ việc này chạy bằng một lệnh, cũng khởi tạo từ MM-GDINO như S1P để chỉ khác dữ liệu:

```bash
PRED_CKPT=work_dirs/vifood54_ov_s1p_od_en/best_coco_bbox_mAP_iter_16000.pth \
  bash scripts/vifood54/run_ov_variant.sh r2 --siglip --drop-unlabeled
```

Đánh giá sáng 1/12 gồm bootstrap ghép cặp so với S1P, SigLIP v3 và phân rã lỗi. S1P2 luôn là **hàng ablation**
(mục 0b.1). Nếu S1P2 tốt hơn rõ rệt thì có thể dùng trong demo, kèm ghi chú.

## 6. E — Dọn ổ `/` (ngày 29/11)

Ổ `/` còn 6,5 GB.
1. Xem thứ gì chiếm chỗ: `du -xsh ~/.cache/* /tmp/* 2>/dev/null | sort -h | tail`.
2. Chỉ dời **cache của chính mình** (HF, pip, torch) sang CIFS và đặt `HF_HOME` tương ứng.
3. Không xóa file của người khác.

Mục tiêu: còn ≥ 15 GB trống trước đêm 29/11 (G2 ghi log và checkpoint vào CIFS, nhưng cache Python/torch vẫn ghi vào `/`).

## 7. F — B1-EN với LR đúng dự định (đêm 1/12, hoặc 30/11 nếu D không qua cổng)

```bash
cd llmdet_vietnamese_food
python mmdet_train.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py --work-dir work_dirs/vifood54_b1_od_en_lrfix --amp \
  --cfg-options auto_scale_lr.enable=False
```

- LR thực là 5e-5 (gấp 8 lần lúc trước); log **không** được có dòng "Scaling the original LR".
- Chỉ so trên val với B1-EN (0,406). Nếu tăng ≥ 0,02 thì ghi vào "Hướng phát triển" kèm số đo. Trước bảo vệ không
  chạy lại chuỗi B3b/B5.
- Không áp cho nhánh OV.

## 7b. G — Ba hạng mục đã có code nhưng chưa chạy

| Hạng mục | Code | Trạng thái trên máy 191 |
|---|---|---|
| Khởi tạo từ LLMDet (B0-LLMDet, B1-L-EN) | `scripts/vifood54/run_llmdet_base_en.sh`, `ONLY_B0=1` | có `huggingface/llmdet/llmdet_swin_t_det.pth` (đã bỏ LLM) và `tiny.pth`; chưa có preds nào |
| Bước căn chỉnh đúng paper (chỉ học projector, khóa LoRA) | `ALIGN_FREEZE_LORA=1` trong `run_b5_v2_en.sh` / `run_ov_en.sh`; `model.freeze_lora` trong `grounding_dino.py` | B5b đã train trên Vast **với LoRA mở** ở bước căn chỉnh; checkpoint và preds B5b **không có** trên máy này |
| LR đúng dự định | chỉ cần `--cfg-options auto_scale_lr.enable=False` | chưa chạy (= mục F) |

### G1 — B0-LLMDet zero-shot (ngày 29/11, ~10 phút)

```bash
cd /mnt/atin_t2/tuan/SoPSoP
ONLY_B0=1 BOOT=300 bash scripts/vifood54/run_llmdet_base_en.sh
```

- Kết quả ra `EVAL_LLMDET_BASE_EN.md`, có cả hàng B0-MMGDINO-EN chạy cùng prompt tiếng Anh để so cho công bằng.
- Đây chỉ là phép đo zero-shot, không có cổng quyết định. Cách đọc: nếu LLMDet zero-shot cao hơn MM-GDINO zero-shot
  thì pretrain có giám sát LLM đã mang thông tin có ích cho món Việt **ngay cả trước fine-tune**.

### G2 — B1-L-EN (đêm 29/11, ~8,5 giờ)

Công thức giống hệt B1-EN, chỉ đổi điểm khởi tạo sang LLMDet: cùng config, cùng 16k iter, **cùng LR thực**
(×0,125, như B1-EN). Nhờ vậy cặp B1-L-EN / B1-EN chỉ khác đúng điểm khởi tạo.

```bash
tmux new-window -t =training -n b1l
tmux send-keys -t =training:b1l 'cd /mnt/atin_t2/tuan/SoPSoP && BOOT=300 bash scripts/vifood54/run_llmdet_base_en.sh 2>&1 | tail -n 300 > llmdet_vietnamese_food/work_dirs/vifood54_b1_llmdet_en.log' Enter
```

Trước khi để chạy qua đêm (5 phút): chạy thử 40 iter với
`python mmdet_train.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py --work-dir work_dirs/vifood54_b1_llmdet_en_smoke --amp --cfg-options load_from=../huggingface/llmdet/llmdet_swin_t_det.pth train_cfg.max_iters=40 train_cfg.val_interval=40`.
Trong log phải **không** có dòng "missing keys" cho backbone, encoder hoặc decoder (chỉ được thiếu phần LLM / connector),
và phải có dòng "Scaling the original LR by 0.125".

| Δ mAP test của B1-L-EN so với B1-EN (bootstrap ghép cặp, CI 95%) | Viết trong luận văn | Việc tiếp |
|---|---|---|
| Phân biệt được (mục 0b.3), Δ > 0 | khởi tạo LLMDet giúp món Việt: đây là bằng chứng đầu tiên rằng giám sát LLM (ở quy mô pretrain) có ích, ở LR hiện tại (mục 0b.4) | đêm dự phòng: OV-S1-L-EN (`bash scripts/vifood54/run_ov_en.sh s1l`) |
| Không phân biệt được | ở quy mô fine-tune 3138 ảnh, hai điểm khởi tạo cho kết quả như nhau | không chạy thêm |
| Phân biệt được, Δ < 0 | ghi kết quả âm, kèm phân tích | không chạy thêm |

Ghi kèm L2 R@1 (tìm món trong câu) nếu kịp chạy `eval_grounding` cho B1-L-EN.

### G3 — LR đúng dự định (= mục F, đêm 1/12)

Mục F chạy B1-EN với `auto_scale_lr.enable=False`. Cách đọc: so mAP val với B1-EN (0,406), rồi so mAP test ghép cặp
với ngưỡng ở mục 0b.3.
- Nếu tăng ≥ 0,02: chứng minh lỗi LR làm mất điểm. Ghi vào luận văn cả phát hiện lẫn số đo; nêu rằng chuỗi B3b/B5 chạy
  với LR thấp và việc train lại cả chuỗi để ở hướng phát triển.
- Nếu không tăng: lỗi LR không phải nguyên nhân chính. Kết luận "B5 ≈ B3b" vì thế chắc hơn.

Không chạy B1-L-EN với LR đã sửa trước bảo vệ. Lý do: giữ G2 và F mỗi bên chỉ khác B1-EN đúng một yếu tố.

### G4 — B5b với bước căn chỉnh đúng paper (đêm 2/12)

```bash
cd /mnt/atin_t2/tuan/SoPSoP/llmdet_vietnamese_food
# chạy thử bằng tay, vì SMOKE=1 của run_b5_v2_en.sh bỏ qua ALIGN_FREEZE_LORA:
python mmdet_train.py configs/grounding_dino_swin_t_vifood54_b5_align_en.py --work-dir work_dirs/vifood54_b5_align_en_frozenlora_smoke --amp   --cfg-options model.freeze_lora=True train_cfg.max_iters=40 train_cfg.val_interval=40 default_hooks.checkpoint.interval=40 2>&1 | grep -E "freeze_lora|memory" | tail -3
# phải thấy "freeze_lora: khóa ...M tham số LoRA"; VRAM đỉnh khoảng 11–13 GB (GPU cần còn trống ≥ 14 GB)
cd .. && tmux new-window -t =training -n b5fl
tmux send-keys -t =training:b5fl 'ALIGN_FREEZE_LORA=1 bash scripts/vifood54/run_b5_v2_en.sh b 2>&1 | tail -n 300 > llmdet_vietnamese_food/work_dirs/vifood54_b5_v2b_fl.log' Enter
```

- Gồm bước căn chỉnh 2000 iter (detector và LoRA đứng yên, chỉ học projector), rồi 8000 iter train chung giống B5b.
  **LR giữ như B5b** để chỉ khác đúng việc khóa LoRA.
- Lần này chỉ so ghép cặp được với **B3b-EN**, vì preds B5b không có trên máy. B5b (Vast) chỉ được đặt cạnh, không so ghép
  cặp. Nếu xin được `vifood54_en_test_b5v2b_*/preds.pkl` từ máy Trường thì thêm so ghép cặp với B5b.

| Kết quả B5b-fl | Viết trong luận văn |
|---|---|
| B5b-fl so với B3b-EN: không phân biệt được (giống B5b) | lệch so với paper ở bước căn chỉnh **không** phải lý do LLM không giúp; còn lại là quy mô dữ liệu và lỗi LR |
| B5b-fl hơn B3b-EN, phân biệt được (mục 0b.3) | bước căn chỉnh đúng paper có thể quan trọng; báo cáo như ablation, B5b vẫn là hàng chính (mục 0b.1) |

Lưu ý: G4 vẫn chạy với LR bị hệ số ×0,125. Kết luận về LLM trong luận văn phải nêu rõ yếu tố này còn chưa tách
(xem kết quả F).

### S2 — B1-EN seed 2 (đêm 3/12)

```bash
cd /mnt/atin_t2/tuan/SoPSoP/llmdet_vietnamese_food
python mmdet_train.py configs/grounding_dino_swin_t_vifood54_b1_od_en.py --work-dir work_dirs/vifood54_b1_od_en_seed2 --amp \
  --cfg-options randomness.seed=2
```

- Mọi run hiện tại dùng cùng seed cố định (`randomness=dict(seed=624982218)` trong `grounding_dino_swin_t.py`).
- Sau khi train: test, rồi chạy `analyze_eval.py --baseline B1_EN --bootstrap 300`. Ghi `δ_seed` vào đầu
  `EVAL_LLMDET_BASE_EN.md` và dùng ở mục 0b.3.

## 8. Cập nhật kết quả sau mỗi bước

| Sau bước | Cập nhật |
|---|---|
| A, B | `ov_night/KET_QUA_OV.md` (hàng goc, cột CI cho + SigLIP); `sessions/2026-11-28_ov_s1p_tong_quan.md` |
| C | `RESULTS_MD` trong `app_vifood54.py`; bảng tập đóng trong luận văn |
| D | `OV_INTRO` và `_ALL_OV_MODELS` (thêm S1P2 nếu thay S1P) |
| G1–G4, F | luận văn: thay ô "[chờ kết quả]" của B0-LLMDet / B1-L-EN; bảng tập đóng thêm B1-L-EN, B1-EN-lrfix, B5b-fl; chương 7 ghi kết luận theo bảng đọc của từng mục |
| Tất cả | luận văn: chương OV, mục hạn chế (`kiem_tra_leakage/KET_LUAN.md` mục 4); commit cuối ngày, không đưa dữ liệu sinh lại được (`annotations_ov_en_*`, `_backup_*`) |

## 9. Rủi ro riêng của plan này

| Rủi ro | Cách giảm |
|---|---|
| Ghi đè dữ liệu hoặc checkpoint vòng 1 | thư mục riêng cho từng biến thể; sao lưu và `md5sum -c` sau mỗi lần sinh |
| Symlink trên CIFS không chạy | nếu `ln -s` lỗi thì dùng `cp` (các file đầu vào nhỏ, trừ `train_od.jsonl`) |
| GPU bị chiếm giữa đêm | train `--resume` từ checkpoint 2000 iter gần nhất (`max_keep_ckpts` = 1 nên chỉ còn checkpoint cuối) |
| Ổ `/` đầy khi train | mọi đầu ra trong `work_dirs` (CIFS); làm E trước đêm 29/11 |
