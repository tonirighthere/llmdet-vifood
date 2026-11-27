import json, sys, ast, collections, torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModel
R = '/mnt/atin_t2/tuan/SoPSoP/'
M = R + 'huggingface/siglip-so400m-patch14-384'
tax = json.load(open(R + 'grounding_data/vifood54/annotations_en/taxonomy.json'))['classes']
cls = sorted(tax, key=lambda c: int(c['id']))
def P(x):
    try: return ast.literal_eval(x) if isinstance(x, str) else x
    except Exception: return x
names = [c['en'] for c in cls]; vi = [c['name_vi'] for c in cls]
defs = [(P(c['visual']) or {}).get('definition', '') if isinstance(P(c['visual']), dict) else '' for c in cls]
novel = [int(c['id']) for c in cls if c['ov_split'] == 'novel']
templates = {
  'ten_EN': [f'a photo of {n}, a Vietnamese dish.' for n in names],
  'ten_EN+VI': [f'a photo of {v} ({n}), a Vietnamese dish.' for n, v in zip(names, vi)],
  'ten+mo_ta': [f'a photo of {n}, a Vietnamese dish: {d}' for n, d in zip(names, defs)],
}
dev = 'cuda'
model = AutoModel.from_pretrained(M, torch_dtype=torch.float16).to(dev).eval(); proc = AutoProcessor.from_pretrained(M)
with torch.no_grad():
    T = {}
    for k, t in templates.items():
        ti = proc(text=t, padding='max_length', return_tensors='pt', truncation=True).to(dev)
        e = model.get_text_features(**ti); T[k] = torch.nn.functional.normalize(e.float(), dim=-1)
gt = json.load(open(R + 'grounding_data/vifood54/annotations_en/instances_test.json'))
imgs = {i['id']: i for i in gt['images']}
anns = gt['annotations']
feats = []; labels = []
cache = {}
def load(iid):
    if iid not in cache: cache.clear(); cache[iid] = Image.open(R + imgs[iid]['file_name']).convert('RGB')
    return cache[iid]
crops = []
for a in sorted(anns, key=lambda a: a['image_id']):
    x, y, w, h = a['bbox']; im = load(a['image_id']); W, H = im.size
    p = 0.1; box = (max(0, x - p*w), max(0, y - p*h), min(W, x + w + p*w), min(H, y + h + p*h))
    crops.append(im.crop(box)); labels.append(a['category_id'])
    if len(crops) == 64 or a is anns[-1]:
        pass
with torch.no_grad():
    for i in range(0, len(crops), 64):
        pi = proc(images=crops[i:i+64], return_tensors='pt').to(dev)
        f = model.get_image_features(pixel_values=pi['pixel_values'].half()); feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
F = torch.cat(feats); L = np.array(labels)
torch.save({'F': F, 'L': L}, '/tmp/vifood_review/test_gt_crops.pt')
isn = np.isin(L, novel)
for k, t in T.items():
    S = (F @ t.cpu().T).numpy(); top = S.argsort(1)[:, ::-1]
    acc = (top[:, 0] == L); t3 = np.array([L[i] in top[i, :3] for i in range(len(L))])
    Sn = S[:, novel]; accn_only = (np.array(novel)[Sn.argmax(1)] == L)
    print(f'{k:10s} | novel top1 trong 54 ten: {acc[isn].mean():.2f}  top3: {t3[isn].mean():.2f}  | chi trong 8 ten novel: {accn_only[isn].mean():.2f} | base top1: {acc[~isn].mean():.2f}')
    if k == 'ten_EN+VI' or k == 'ten_EN':
        for c in novel:
            m = L == c; print(f'      {names[c]:22s} n={m.sum():3d} top1 {acc[m].mean():.2f} top3 {t3[m].mean():.2f} nham: {collections.Counter(names[j] for j in top[m, 0] if j != c).most_common(2)}')
