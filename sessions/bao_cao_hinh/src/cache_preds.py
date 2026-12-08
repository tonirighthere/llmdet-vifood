"""Chuyển preds.pkl (cần torch) sang json gọn để vẽ hình mà không phải nạp lại."""
import json, pickle, sys, os
src, dst = sys.argv[1], sys.argv[2]
p = pickle.load(open(src, "rb"))
out = []
for e in p:
    pi = e["pred_instances"]
    keep = pi["scores"] >= 0.2
    out.append({"file": os.path.basename(e["img_path"]), "img_id": int(e["img_id"]),
                "boxes": [[round(v, 1) for v in b] for b in pi["bboxes"][keep].tolist()],
                "labels": pi["labels"][keep].tolist(),
                "scores": [round(s, 3) for s in pi["scores"][keep].tolist()]})
json.dump(out, open(dst, "w"))
print(dst, len(out))
