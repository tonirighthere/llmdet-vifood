# legacy/ — giai đoạn ViFood-51 (09–10/2026), KHÔNG còn dùng

Giữ lại để tra cứu lịch sử; pipeline hiện tại nằm ở `scripts/vifood54/` và `llmdet_vietnamese_food/app_vifood54.py`.

| Thư mục | Nội dung cũ |
|---|---|
| `vifood51_scripts/` | Script dữ liệu ViFood-1K/51 lớp: build ODVG, caption tiếng Việt bằng Gemini, multi-prompt, suy luận nhãn Exp 4 cho CVAT |
| `vifood51_demo/` | `app.py`, `vlm_grounding_pipeline.py` (demo 51 lớp, cần `vlm_discovery.py` không có trong git), `benchmark_inference_speed.py`, `export_qualitative_results.py` |
| `vifood51_configs/` | Config Exp 1–4 (`grounding_dino_swin_t_vifood*.py`); `_base_` trỏ tới `llmdet_vietnamese_food/configs/grounding_dino_swin_t.py` |
| `grounding_data_vifood51/` | Annotation ViFood-1K (51 lớp) |

Các file này được chuyển nguyên trạng (git ghi nhận là đổi tên), không chạy được trực tiếp từ vị trí mới.
