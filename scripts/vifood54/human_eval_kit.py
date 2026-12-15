"""Bộ phiếu đánh giá thủ công (nhận xét đợt 2, mục II.3–II.4) và gom kết quả.

  python scripts/vifood54/human_eval_kit.py make                  # tạo phiếu + ảnh có khung nhãn trong sessions/danh_gia_thu_cong/
  python scripts/vifood54/human_eval_kit.py collect-caption       # đọc phiếu chấm caption đã điền -> CHAM_CAPTION_KETQUA.md
  python scripts/vifood54/human_eval_kit.py collect-grounding     # đọc câu người viết -> human_grounding_test.jsonl (cho eval_grounding.py)
"""
import ast, collections, csv, json, os, random, re, sys
from PIL import Image, ImageDraw, ImageFont

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
D = R + '/sessions/danh_gia_thu_cong'
CAP = R + '/grounding_data/vifood54/captions_v2/full_Qwen3_VL_32B/translated.jsonl'
TEST = R + '/grounding_data/vifood54/annotations_en/test_vg_cap.jsonl'
TRAIN_EN = R + '/grounding_data/vifood54/annotations_en/train_od.jsonl'
LM = json.load(open(R + '/grounding_data/vifood54/annotations_en/label_map.json'))
TAX = json.load(open(R + '/grounding_data/vifood54/annotations/label_map.json'))   # id -> tên Việt
COLORS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#9a6324', '#000075', '#808000']


def font(sz):
    for p in ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def draw(src, insts, dst):
    im = Image.open(R + '/' + src).convert('RGB'); s = 900 / max(im.size); im = im.resize((round(im.width * s), round(im.height * s)))
    d = ImageDraw.Draw(im); f = font(18); cols = {}
    for i in insts:
        c = cols.setdefault(i['label'], COLORS[len(cols) % len(COLORS)]); b = [v * s for v in i['bbox']]
        d.rectangle(b, outline=c, width=3); t = LM[str(i['label'])]
        w = d.textlength(t, font=f); d.rectangle([b[0], b[1], b[0] + w + 6, b[1] + 22], fill=c); d.text((b[0] + 3, b[1] + 1), t, fill='white', font=f)
    im.save(dst, quality=90)


def wcsv(path, header, rows):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def make():
    os.makedirs(D + '/anh_caption', exist_ok=True); os.makedirs(D + '/anh_grounding', exist_ok=True)
    # 1) 100 caption VLM ngẫu nhiên (seed 2026), phân tầng theo số món trong ảnh
    caps = [json.loads(l) for l in open(CAP, encoding='utf-8')]
    gt = {r['filename']: r for r in map(json.loads, open(TRAIN_EN))}
    rng = random.Random(2026); by = collections.defaultdict(list)
    for c in caps:
        n = len(ast.literal_eval(c['gt']) if isinstance(c['gt'], str) else c['gt']); by[min(n, 4)].append(c)
    quota = {1: 30, 2: 25, 3: 20, 4: 25}; pick = []
    for k, q in quota.items(): pick += rng.sample(by[k], q)
    rng.shuffle(pick); rows = []
    for i, c in enumerate(pick, 1):
        sen = ast.literal_eval(c['sentences']) if isinstance(c['sentences'], str) else c['sentences']
        svi = ast.literal_eval(c['sentences_vi']) if isinstance(c['sentences_vi'], str) else c['sentences_vi']
        draw(c['filename'], gt[c['filename']]['detection']['instances'], f'{D}/anh_caption/{i:03d}.jpg')
        rows.append([i, f'anh_caption/{i:03d}.jpg', c['filename'], len(sen),
                     '\n'.join(f'{j}. {s}' for j, s in enumerate(sen, 1)), '\n'.join(f'{j}. {s}' for j, s in enumerate(svi, 1)), '', '', '', '', ''])
    wcsv(D + '/1_cham_caption_vlm.csv',
         ['STT', 'Ảnh xem (có khung nhãn)', 'File gốc', 'Số câu', 'Caption (tiếng Anh, đánh số câu)', 'Bản dịch tham khảo',
          'Câu SAI so với ảnh (ghi số thứ tự, cách nhau dấu phẩy; trống = không câu nào sai)',
          'Có chi tiết BỊA (không hề có trong ảnh)? C/K', 'Thiếu món hoặc chi tiết quan trọng? C/K',
          'Đánh giá chung 1 = kém, 2 = dùng được, 3 = tốt', 'Người chấm'], rows)
    # 2) 60 ảnh test để viết câu grounding: mỗi nhóm ảnh gốc tối đa 1 ảnh, 1–5 món, phủ nhiều lớp nhất có thể
    test = [json.loads(l) for l in open(TEST)]
    rng = random.Random(7); rng.shuffle(test); seen_g, cover, chosen = set(), collections.Counter(), []
    cand = [r for r in test if 1 <= len({i['label'] for i in r['detection']['instances']}) <= 5]
    while len(chosen) < 60:
        best = max((r for r in cand if r['group'] not in seen_g and r not in chosen),
                   key=lambda r: sum(1.0 / (1 + cover[l]) for l in {i['label'] for i in r['detection']['instances']}))
        chosen.append(best); seen_g.add(best['group'])
        for l in {i['label'] for i in best['detection']['instances']}: cover[l] += 1
    rows = []
    for i, r in enumerate(chosen, 1):
        labs = list(dict.fromkeys(x['label'] for x in r['detection']['instances']))
        draw(r['filename'], r['detection']['instances'], f'{D}/anh_grounding/{i:03d}.jpg')
        rows.append([i, f'anh_grounding/{i:03d}.jpg', r['filename'], '; '.join(LM[str(l)] for l in labs),
                     '; '.join(TAX[str(l)] for l in labs), '', ''])
    wcsv(D + '/2_viet_cau_grounding.csv',
         ['STT', 'Ảnh xem (có khung nhãn)', 'File gốc', 'Tên món tiếng Anh (chép NGUYÊN VĂN vào câu)', 'Tên Việt',
          'Câu mô tả do bạn tự viết (tiếng Anh, 1–2 câu)', 'Người viết'], rows)
    print('lớp được phủ trong phiếu grounding:', len(cover), '/ 54')


def collect_caption(src='1_cham_caption_vlm.csv', out='CHAM_CAPTION_KETQUA.md', title='# Chấm thủ công caption VLM'):
    rows = list(csv.reader(open(D + '/' + src, encoding='utf-8-sig')))[1:]
    done = [r for r in rows if r[9].strip()]
    if not done: sys.exit('chưa có dòng nào được chấm')
    n_sen = sum(int(r[3]) for r in done)
    bad = sum(len([x for x in re.split(r'[,; ]+', r[6].strip()) if x]) for r in done)
    yes = lambda k: sum(r[k].strip().upper().startswith('C') for r in done)
    score = collections.Counter(r[9].strip() for r in done)
    L = [title, '', f'- Số caption đã chấm: {len(done)} / {len(rows)}; số câu: {n_sen}',
         f'- Câu đúng với ảnh: {n_sen - bad} / {n_sen} = {(n_sen - bad) / n_sen:.3f}',
         f'- Caption có chi tiết bịa: {yes(7)} / {len(done)}', f'- Caption thiếu món / chi tiết quan trọng: {yes(8)} / {len(done)}',
         '- Đánh giá chung: ' + ', '.join(f'{k}: {score[k]}' for k in ['1', '2', '3']),
         f'- Người chấm: {sorted({r[10].strip() for r in done if r[10].strip()})}']
    open(D + '/' + out, 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))


def collect_grounding(src='2_viet_cau_grounding.csv', dst='human_grounding_test.jsonl'):
    rows = list(csv.reader(open(D + '/' + src, encoding='utf-8-sig')))[1:]
    test = {r['filename']: r for r in map(json.loads, open(TEST))}
    out, skipped = [], []
    for r in rows:
        text = r[5].strip()
        if not text: continue
        rec = test[r[2]]; regions = []
        for i in rec['detection']['instances']:
            name = LM[str(i['label'])]
            m = re.search(r'(?<![a-z])' + re.escape(name) + r'(?![a-z])', text.lower())
            if m:
                text = text[:m.start()] + name + text[m.end():]  # tên món viết hoa đầu câu -> viết thường như nhãn
                regions.append({'bbox': i['bbox'], 'phrase': name, 'tokens_positive': [[m.start(), m.end()]]})
        if not regions: skipped.append(r[0]); continue
        out.append({'filename': rec['filename'], 'height': rec['height'], 'width': rec['width'], 'group': rec['group'],
                    'detection': rec['detection'], 'writer': r[6].strip(),
                    'grounding': {'variants': [{'level': 'HUMAN', 'caption': text, 'regions': regions}]}})
    p = R + '/grounding_data/vifood54/annotations_en/' + dst
    with open(p, 'w', encoding='utf-8') as f:
        for o in out: f.write(json.dumps(o, ensure_ascii=False) + '\n')
    print(f'{len(out)} câu dùng được -> {p}; bỏ (không chứa nguyên văn tên món nào): {skipped}')


def make_check(n='60', seed='2026'):
    """Phiếu kiểm tra: n dòng ngẫu nhiên của phiếu Gemini đã chấm, để người đối chiếu."""
    rows = list(csv.reader(open(D + '/1_cham_caption_vlm_CLAUDE.csv', encoding='utf-8-sig')))[1:]
    rows = [r for r in rows if r[9].strip()]
    pick = sorted(random.Random(int(seed)).sample(rows, int(n)), key=lambda r: int(r[0]))
    head = ['STT', 'Ảnh xem (có khung nhãn)', 'Caption (tiếng Anh, đánh số câu)', 'Bản dịch tham khảo',
            'Claude: câu sai', 'Claude: có bịa? C/K', 'Claude: thiếu? C/K', 'Claude: điểm 1-3', 'Claude: ghi chú',
            'Bạn ĐỒNG Ý với Claude? D = đồng ý, K = không', 'Nếu K: câu sai theo bạn', 'Nếu K: điểm 1-3 theo bạn', 'Người kiểm tra']
    wcsv(D + '/3_kiem_tra_claude_60.csv', head, [[r[0], r[1], r[4], r[5], r[6], r[7], r[8], r[9], r[11] if len(r) > 11 else '', '', '', '', ''] for r in pick])
    print(len(pick), 'dòng ->', D + '/3_kiem_tra_claude_60.csv')


def collect_check():
    rows = list(csv.reader(open(D + '/3_kiem_tra_claude_60.csv', encoding='utf-8-sig')))[1:]
    done = [r for r in rows if r[9].strip()]
    if not done: sys.exit('chưa có dòng nào được kiểm tra')
    agree = sum(r[9].strip().upper().startswith('D') for r in done)
    sc = [(r[7].strip(), (r[11].strip() or r[7].strip()) if not r[9].strip().upper().startswith('D') else r[7].strip()) for r in done]
    same = sum(a == b for a, b in sc)
    L = ['# Người kiểm tra phiếu chấm của Claude', '', f'- Số dòng đã kiểm tra: {len(done)} / {len(rows)}',
         f'- Đồng ý hoàn toàn với Claude: {agree} / {len(done)} = {agree / len(done):.3f}',
         f'- Trùng điểm chung 1-3: {same} / {len(done)} = {same / len(done):.3f}',
         f'- Người kiểm tra: {sorted({r[12].strip() for r in done if r[12].strip()})}']
    open(D + '/KIEM_TRA_CLAUDE_KETQUA.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[2:])  # vd: src=1_cham_caption_vlm_GEMINI.csv out=CHAM_CAPTION_GEMINI.md
    {'make': make, 'collect-caption': collect_caption, 'collect-grounding': collect_grounding,
     'make-check': make_check, 'collect-check': collect_check}[sys.argv[1]](**kw)
