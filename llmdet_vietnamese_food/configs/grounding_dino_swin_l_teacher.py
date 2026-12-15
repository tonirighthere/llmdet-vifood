# G4 p4h — teacher MM-GDINO Swin-L (chỉ suy luận, không LLM) để vẽ pseudo-box cho cụm caption (plan mục 4).
# Trọng số: MM-GDINO Swin-L pretrain O365+GoldG (cũng là khởi tạo Swin-L của LLMDet). Không fine-tune trên ViFood.
_base_ = 'grounding_dino_swin_l.py'
model = dict(lmm=None, test_cfg=dict(max_per_img=300, chunked_size=40))
load_from = '../huggingface/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth'
