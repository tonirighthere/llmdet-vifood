"""VinaFood21 -> cặp ảnh + caption tiếng Anh đơn giản cho BƯỚC 0 (căn projector đúng miền, vai trò như LCS-558K).

Plan và lý do: sessions/2026-11-21_vinafood21_step0.md

  prepare   chọn lớp (bỏ món trùng tên ViFood54), lọc ảnh hỏng / nhỏ / trùng (dHash, kể cả trùng ảnh ViFood),
            lấy cân bằng N ảnh mỗi lớp, chép sang OUT/images/<lớp>/ và ghi OUT/manifest.jsonl
  caption   LLaVA-OV 7B (4-bit) viết 2-3 câu tả thứ nhìn thấy; tên món lấy từ nhãn thư mục; luật CPU kiểm tra,
            sai thì sinh lại (lấy mẫu). Ghi OUT/captions_en.jsonl, dừng / chạy tiếp được.
  stats     thống kê caption
  pack      zip OUT -> share/vinafood21_cap_en.zip (+ sha256)

  python vinafood21_captions.py prepare --src external/vinafood21/raw/VinaFood21 --per-class 500
  python vinafood21_captions.py caption --model huggingface/llava-onevision-qwen2-7b-ov-hf --load-4bit
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(ROOT, 'grounding_data', 'vinafood21_cap')
MANIFEST = os.path.join(OUT, 'manifest.jsonl')
CAPS = os.path.join(OUT, 'captions_en.jsonl')
IMG_EXT = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
# ảnh ViFood54 (mọi split) để loại ảnh trùng: bước 0 không được thấy ảnh val/test của ViFood
VIFOOD_DIRS = ['grounding_data/vifood54/images', 'vifood_2999_extracted', 'vietnamese-food-dataset/data/raw']

# Thư mục lớp VinaFood21 -> (tên tiếng Việt, tên tiếng Anh, lớp ViFood54 trùng tên hoặc None).
# Món trùng tên ViFood54 bị loại (yêu cầu 21/11): bước 0 chỉ để projector quen đặc trưng đồ ăn Việt nói chung,
# không dạy trước đúng các món sẽ được đánh giá.
# Luật loại: tên trùng hẳn một lớp ViFood54, hoặc tên chứa tên một lớp ViFood54 mà món đó nhìn thấy được trong ảnh
# (bánh mì chảo có bánh mì, bánh tráng trộn là bánh tráng, canh / gỏi là lớp chung của ViFood54).
CLASSES: dict[str, tuple[str, str, str | None]] = {
    'banh-can': ('bánh căn', 'mini savory pancakes', 'bánh căn'),
    'banh-tet': ('bánh tét', 'cylindrical rice cake', 'bánh tét'),
    'banh-mi-chao': ('bánh mì chảo', 'pan-served beef with bread', 'bánh mì'),
    'banh-trang-tron': ('bánh tráng trộn', 'rice paper salad', 'bánh tráng'),
    'canh-khoai-mo': ('canh khoai mỡ', 'purple yam soup', 'canh'),
    'canh-kho-qua': ('canh khổ qua', 'bitter melon soup', 'canh'),
    'goi-ga': ('gỏi gà', 'chicken salad', 'gỏi'),
    # giữ lại (14 lớp); vài món gần về hình thức với lớp ViFood54 nhưng khác tên: bánh ướt ~ bánh cuốn,
    # bánh ú ~ bánh giò, gà nướng ~ gà quay, bánh hỏi ~ bún tươi, tàu hũ ~ món tráng miệng
    'banh-hoi': ('bánh hỏi', 'woven rice vermicelli', None),
    'banh-u': ('bánh ú', 'leaf-wrapped sticky rice dumpling', None),
    'banh-uot': ('bánh ướt', 'steamed rice sheets', None),
    'bap-nuong': ('bắp nướng', 'grilled corn', None),
    'bo-kho': ('bò kho', 'beef stew', None),
    'bo-la-lot': ('bò lá lốt', 'beef wrapped in betel leaves', None),
    'bot-chien': ('bột chiên', 'fried rice flour cake', None),
    'ca-ri': ('cà ri', 'curry', None),
    'ga-nuong': ('gà nướng', 'grilled chicken', None),
    'ha-cao': ('há cảo', 'shrimp dumplings', None),
    'hoanh-thanh-nuoc': ('hoành thánh nước', 'wonton soup', None),
    'pha-lau': ('phá lấu', 'braised offal stew', None),
    'tau-hu': ('tàu hũ', 'silken tofu pudding', None),
    'thit-kho-trung': ('thịt kho trứng', 'braised pork with eggs', None),
}

# Làm sạch thay vì bác cả caption (chạy thử 24 ảnh: LLaVA 7B gần như luôn chêm vị / đoán / đánh giá, sinh lại không hết):
#   - câu có từ vị, mùi, nhiệt độ, kết cấu khi ăn, đánh giá, đoán mò -> bỏ cả câu
#   - mệnh đề phụ đoán / bình luận (", possibly soy sauce", ", adding a pop of color") -> cắt
#   - tính từ cảm tính đứng trước danh từ (rich, vibrant...) -> xóa từ
#   - câu cuối bị cắt cụt (hết max_new_tokens) -> bỏ
DROP_SENT = re.compile(
    r'\b(delicious|tasty|tastes?|flavou?r\w*|aroma\w*|fragran\w*|appetiz\w*|mouth-?watering|savou?ry|sweet\w*|spic\w*|'
    r'salty|sour|bitter|yummy|enjoy\w*|perfect\w*|inviting|hot|warm\w*|steaming|tender|juicy|succulent|chewy|creamy|'
    r'soft|smell\w*|scent\w*|seems?|appears?|appearing|suggest\w*|indicat\w*|overall|hearty|well-seasoned|ready to|'
    r'meal|harmonious|appeal\w*|rustic|diners?|eaten|eat|cooked to|visually|presentation|cozy|homemade|traditional|'
    r'probably|perhaps|might|maybe|evok\w*|pop of colou?r|ready for|scene)\b', re.I)
CUT_CLAUSE = re.compile(r',?\s*\b(possibly|likely|probably|perhaps|which (?:adds?|gives?|creates?)|adding|creating|'
                        r'giving|providing|offering|emphasizing|highlighting|hinting|making (?:it|the)|contributing)\b[^.,;]*',
                        re.I)
DEL_WORD = re.compile(r'\b(rich|vibrant|delicate|beautiful\w*|lovely|nice\w*|tempting)\s+(?:and\s+)?', re.I)
BANNED = DROP_SENT  # kiểm tra lần cuối


def clean_caption(text: str, max_words: int = 80) -> str:
    text = ' '.join(text.split())
    sents = re.split(r'(?<=[.!?])\s+', text)
    if sents and not sents[-1].endswith(('.', '!', '?')):
        sents = sents[:-1]  # câu cụt
    out, n = [], 0
    for s in sents:
        s = CUT_CLAUSE.sub('', s)
        s = re.sub(r'\b(is|are) an? (?=(?:rich|vibrant|deep|bright) )', r'\1 ', s)  # "are a vibrant green" -> "are green"
        s = re.sub(r'\ba (?:generous|large|small|good) amount of\s+', '', s)
        s = DEL_WORD.sub('', s)
        s = re.sub(r'\s+([,.])', r'\1', re.sub(r',\s*,', ',', s)).strip()
        s = re.sub(r',\s*\.$', '.', s)
        s = re.sub(r'\s*(?:,\s*)?\b(?:and|or|with|of|to|the|a|an)\s*\.$', '.', s)  # cắt mệnh đề để lại "... herbs and."
        if not s or DROP_SENT.search(s) or len(s.split()) < 4 or re.search(r'\b(is|are) with\b', s):
            continue
        s = s[0].upper() + s[1:]
        if n + len(s.split()) > max_words and out:
            break
        out.append(s)
        n += len(s.split())
    return ' '.join(out)


PROMPT = ('This photo shows the Vietnamese dish "{vi}" ({en}). Describe the image in 2 or 3 sentences, '
          'about 50 words in total. Start the first sentence with "{article} {en}" or with the container holding it. '
          'Describe only what can be seen: the food items and ingredients, their colors, shapes and cuts, the plate '
          'or bowl, and how the food is arranged. Do not mention taste, smell, temperature, freshness or texture, '
          'and do not guess anything that is not visible.')


# ───────────────────────────── tiện ích ─────────────────────────────

def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: str, row: dict) -> None:
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def list_images(d: str) -> list[str]:
    out = []
    for dp, _, fs in os.walk(d):
        out += [os.path.join(dp, f) for f in fs if f.lower().endswith(IMG_EXT)]
    return sorted(out)


def dhash_info(path: str):
    """(path, dhash 64 bit, w, h, độ bão hòa TB 0-255) hoặc (path, None, 0, 0, 0) nếu ảnh hỏng.
    VinaFood21 có ~2K ảnh `gray_*` = bản đen trắng của ảnh gốc -> loại theo độ bão hòa."""
    from PIL import Image, ImageOps, ImageStat
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            sat = ImageStat.Stat(im.convert('RGB').convert('HSV').resize((64, 64))).mean[1]
            g = im.convert('L').resize((9, 8), Image.BILINEAR)
            px = list(g.tobytes())
        bits = 0
        for r in range(8):
            for c in range(8):
                bits = (bits << 1) | int(px[r * 9 + c] > px[r * 9 + c + 1])
        return path, bits, w, h, sat
    except Exception:  # noqa: BLE001 - ảnh hỏng: bỏ
        return path, None, 0, 0, 0


def hash_all(paths: list[str], workers: int) -> list[tuple]:
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(dhash_info, paths, chunksize=64))


def near_dups(a, b, thr: int):
    """Chỉ số i của a có ảnh trong b cách Hamming <= thr (numpy, theo khối)."""
    import numpy as np
    if len(a) == 0 or len(b) == 0:
        return set()
    A = np.array(a, dtype=np.uint64)
    B = np.array(b, dtype=np.uint64)
    hit = set()
    for s in range(0, len(A), 512):
        x = A[s:s + 512, None] ^ B[None, :]
        cnt = np.unpackbits(x.view(np.uint8), axis=-1).reshape(x.shape[0], x.shape[1], 64).sum(-1)
        hit |= {s + int(i) for i in np.where((cnt <= thr).any(1))[0]}
    return hit


def article(en: str) -> str:
    return 'An' if en[0].lower() in 'aeiou' else 'A'


# ───────────────────────────── prepare ─────────────────────────────

def cmd_prepare(args: argparse.Namespace) -> None:
    assert CLASSES, 'chưa điền CLASSES'
    src = os.path.abspath(args.src)
    random.seed(args.seed)
    rows, report = [], collections.Counter()
    dropped_classes = {k: v[2] for k, v in CLASSES.items() if v[2]}
    # mọi ảnh, gom theo lớp (thư mục cha), bất kể split train/test
    by_class: dict[str, list[str]] = collections.defaultdict(list)
    for p in list_images(src):
        rel = os.path.relpath(p, src).split(os.sep)
        cls = rel[-2]
        assert cls in CLASSES, f'lớp lạ: {cls}'
        if CLASSES[cls][2]:
            report['bỏ: món trùng tên ViFood54'] += 1
            continue
        by_class[cls].append(p)
    cand = [p for ps in by_class.values() for p in ps]
    print(f'{len(cand)} ảnh ở {len(by_class)} lớp giữ lại; băm dHash...', flush=True)
    t0 = time.time()
    info = {p: (h, w, hh, sat) for p, h, w, hh, sat in hash_all(cand, args.workers)}
    vif = [p for d in VIFOOD_DIRS for p in list_images(os.path.join(ROOT, d))]
    vif_hash = [r[1] for r in hash_all(vif, args.workers) if r[1] is not None]
    print(f'băm xong {len(cand)} + {len(vif)} ảnh ViFood sau {time.time() - t0:.0f}s', flush=True)

    ok = []
    for p in cand:
        h, w, hh, sat = info[p]
        if h is None:
            report['bỏ: ảnh hỏng'] += 1
        elif sat < args.min_sat:
            report['bỏ: ảnh đen trắng'] += 1
        elif min(w, hh) < args.min_side:
            report[f'bỏ: cạnh ngắn < {args.min_side}px'] += 1
        else:
            ok.append(p)
    vdup = near_dups([info[p][0] for p in ok], vif_hash, args.ham)
    report['bỏ: trùng / gần trùng ảnh ViFood54'] += len(vdup)
    vdup_list = [os.path.relpath(ok[i], src) for i in sorted(vdup)]
    ok = [p for i, p in enumerate(ok) if i not in vdup]
    # trùng nội bộ: giữ ảnh đầu tiên của mỗi nhóm
    kept, kept_h = [], []
    for p in ok:
        h = info[p][0]
        if kept_h and near_dups([h], kept_h, args.ham):
            report['bỏ: trùng nội bộ VinaFood21'] += 1
            continue
        kept.append(p)
        kept_h.append(h)

    pool = collections.defaultdict(list)
    for p in kept:
        pool[os.path.relpath(p, src).split(os.sep)[-2]].append(p)
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(MANIFEST):
        os.remove(MANIFEST)
    per_class = {}
    for cls in sorted(pool):
        ps = sorted(pool[cls])
        random.shuffle(ps)
        take = ps[:args.per_class]
        per_class[cls] = {'available': len(ps), 'taken': len(take)}
        for p in take:
            rel = os.path.relpath(p, src).split(os.sep)
            name = f'{rel[0]}_{rel[-1]}' if len(rel) > 2 else rel[-1]  # tránh trùng tên file giữa train/test
            dst = os.path.join(OUT, 'images', cls, name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                shutil.copy2(p, dst)
            _, w, hh, _ = info[p]
            vi, en, _ = CLASSES[cls]
            rows.append({'filename': os.path.relpath(dst, OUT), 'dish_folder': cls, 'dish_vi': vi, 'dish_en': en,
                         'src': os.path.relpath(p, src), 'width': w, 'height': hh})
    random.shuffle(rows)  # thứ tự sinh caption trộn lớp: dừng giữa chừng vẫn cân bằng
    for r in rows:
        append_jsonl(MANIFEST, r)
    with open(os.path.join(OUT, 'classes.json'), 'w', encoding='utf-8') as f:
        json.dump({k: {'vi': v[0], 'en': v[1], 'vifood54_overlap': v[2], 'used': not v[2]}
                   for k, v in CLASSES.items()}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, 'filter_report.json'), 'w', encoding='utf-8') as f:
        json.dump({'source_images': len(cand) + report['bỏ: món trùng tên ViFood54'], 'removed': dict(report),
                   'dropped_classes_overlap_vifood54': dropped_classes, 'per_class': per_class,
                   'selected': len(rows), 'params': vars(args), 'vifood_duplicates': vdup_list},
                  f, ensure_ascii=False, indent=1)
    print(json.dumps(dict(report), ensure_ascii=False, indent=1))
    print(f'chọn {len(rows)} ảnh -> {MANIFEST}')


# ───────────────────────────── caption ─────────────────────────────

def check_caption(text: str, en: str) -> list[str]:
    errs = []
    words = text.split()
    if not 20 <= len(words) <= 90:
        errs.append(f'độ dài {len(words)}')
    if en.lower() not in text.lower():
        errs.append('thiếu tên món')
    m = BANNED.findall(text.lower().replace(en.lower(), ''))
    if m:
        errs.append('từ cấm: ' + ','.join(sorted(set(m))))
    sents = [s.strip().lower() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if len(set(sents)) < len(sents):
        errs.append('lặp câu')
    if not text.rstrip().endswith('.'):
        errs.append('câu cụt')
    return errs


def cmd_caption(args: argparse.Namespace) -> None:
    sys.path.insert(0, HERE)
    from caption_v2 import VLM, open_image  # noqa: F401 - dùng lại VLM (batch, left pad, chia lô khi OOM)
    from PIL import Image, ImageOps
    done = {r['filename'] for r in read_jsonl(CAPS)}
    rows = [r for r in read_jsonl(MANIFEST) if r['filename'] not in done]
    if args.limit:
        rows = rows[:args.limit]
    print(f'caption: còn {len(rows)} ảnh', flush=True)
    vlm = VLM(args.model, args.load_4bit)
    t0, n_ok = time.time(), 0
    for s in range(0, len(rows), args.batch):
        part = rows[s:s + args.batch]
        imgs = []
        for r in part:
            im = ImageOps.exif_transpose(Image.open(os.path.join(OUT, r['filename']))).convert('RGB')
            im.thumbnail((args.max_side, args.max_side))  # ảnh web rất lớn: thu nhỏ trước, đỡ RAM / thời gian xử lý
            imgs.append(im)
        prompts = [([im], PROMPT.format(vi=r['dish_vi'], en=r['dish_en'], article=article(r['dish_en'])))
                   for im, r in zip(imgs, part)]
        result = [None] * len(part)
        todo = list(range(len(part)))
        for attempt in range(3):  # lần 1 greedy, sau đó lấy mẫu
            outs = vlm.ask_batch_safe([prompts[i] for i in todo], len(todo), max_new_tokens=args.max_new_tokens,
                                      temperature=0.0 if attempt == 0 else 0.7, seed=s * 3 + attempt)
            nxt = []
            for i, raw in zip(todo, outs):
                text = clean_caption(raw)
                errs = check_caption(text, part[i]['dish_en'])
                if result[i] is None or len(errs) < len(result[i][1]):
                    result[i] = (text, errs, attempt + 1, raw)
                if errs:
                    nxt.append(i)
            todo = nxt
            if not todo:
                break
        for r, (text, errs, att, raw) in zip(part, result):
            if errs == ['thiếu tên món']:  # nội dung tốt nhưng câu nêu tên món bị làm sạch mất: thêm câu tên món
                text = f"{article(r['dish_en'])} {r['dish_en']} is shown. {text}"
                errs = check_caption(text, r['dish_en'])
                errs = errs and errs + ['thêm tên món']
                att = f'{att}+name'
            n_ok += not errs
            append_jsonl(CAPS, {**r, 'caption': text, 'ok': not errs, 'errors': errs, 'attempts': att,
                                'caption_raw': raw, 'model': os.path.basename(vlm.name)})
        k = s + len(part)
        if (k // args.batch) % 10 == 0 or k == len(rows):
            el = time.time() - t0
            print(f'{k}/{len(rows)} · {el / k:.2f}s/ảnh · đạt {n_ok / k:.1%} · còn ~{el / k * (len(rows) - k) / 3600:.1f}h',
                  flush=True)


# ───────────────────────────── stats / pack ─────────────────────────────

def cmd_stats(args: argparse.Namespace) -> None:
    rows = read_jsonl(CAPS)
    if not rows:
        print('chưa có caption')
        return
    words = [len(r['caption'].split()) for r in rows]
    vocab = collections.Counter(w for r in rows for w in re.findall(r"[a-z]+", r['caption'].lower()))
    errs = collections.Counter(e.split(':')[0] for r in rows for e in r['errors'])
    first = collections.Counter(' '.join(r['caption'].split()[:3]) for r in rows)
    out = {
        'n': len(rows), 'ok': sum(r['ok'] for r in rows), 'words_mean': round(statistics.mean(words), 1),
        'words_min_max': [min(words), max(words)], 'vocab': len(vocab), 'errors': dict(errs),
        'per_class': dict(collections.Counter(r['dish_folder'] for r in rows)),
        'attempts': dict(collections.Counter(str(r['attempts']) for r in rows)),
        'top_openings': first.most_common(8),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    with open(os.path.join(OUT, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def finalize(r: dict) -> dict:
    """Làm sạch lại từ caption_raw bằng luật hiện tại (sửa luật sau khi đã sinh không cần chạy lại GPU)."""
    text = clean_caption(r['caption_raw'])
    errs = check_caption(text, r['dish_en'])
    if errs == ['thiếu tên món']:
        text = f"{article(r['dish_en'])} {r['dish_en']} is shown. {text}"
        errs = check_caption(text, r['dish_en'])
    return {**r, 'caption': text, 'ok': not errs, 'errors': errs}


def cmd_reclean(args: argparse.Namespace) -> None:
    rows = read_jsonl(CAPS)
    new = [finalize(r) if 'caption_raw' in r else r for r in rows]
    changed = sum(a['caption'] != b['caption'] for a, b in zip(rows, new))
    tmp = CAPS + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(tmp, CAPS)
    print(f'reclean: {changed}/{len(rows)} caption đổi, đạt {sum(r["ok"] for r in new)}/{len(new)}')


def cmd_pack(args: argparse.Namespace) -> None:
    cmd_reclean(args)
    cmd_stats(args)
    dst = os.path.join(ROOT, 'share', 'vinafood21_cap_en.zip')
    shutil.copy2(__file__, os.path.join(OUT, os.path.basename(__file__)))
    files = sorted(p for p in list_images(OUT)) + [os.path.join(OUT, f) for f in sorted(os.listdir(OUT))
                                                    if os.path.isfile(os.path.join(OUT, f))]
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_STORED) as z:  # ảnh jpg đã nén sẵn
        for p in files:
            z.write(p, os.path.join('vinafood21_cap', os.path.relpath(p, OUT)))
    h = hashlib.sha256()
    with open(dst, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    with open(dst + '.sha256', 'w') as f:
        f.write(f'{h.hexdigest()}  {os.path.basename(dst)}\n')
    print(f'{dst}: {len(files)} file, {os.path.getsize(dst) / 1e9:.2f} GB, sha256 {h.hexdigest()[:16]}…')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--src', required=True)
    p.add_argument('--per-class', type=int, default=500)
    p.add_argument('--min-side', type=int, default=200)
    p.add_argument('--min-sat', type=float, default=8.0, help='độ bão hòa TB (0-255) dưới mức này = ảnh xám')
    p.add_argument('--ham', type=int, default=6, help='ngưỡng Hamming dHash coi là trùng')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p = sub.add_parser('caption')
    p.add_argument('--model', required=True)
    p.add_argument('--load-4bit', action='store_true')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=110)
    p.add_argument('--max-side', type=int, default=1024)
    p.add_argument('--limit', type=int, default=0)
    sub.add_parser('stats')
    sub.add_parser('reclean')
    sub.add_parser('pack')
    args = ap.parse_args()
    {'prepare': cmd_prepare, 'caption': cmd_caption, 'stats': cmd_stats, 'reclean': cmd_reclean, 'pack': cmd_pack}[args.cmd](args)


if __name__ == '__main__':
    main()
