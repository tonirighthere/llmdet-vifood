"""Chấm tự động phiếu 1 (caption VLM) bằng Gemini, cùng tiêu chí với HUONG_DAN.md.

Kết quả ghi vào file riêng (không đè phiếu người chấm):
  sessions/danh_gia_thu_cong/1_cham_caption_vlm_GEMINI.csv   (cùng cột với phiếu gốc, cột "Người chấm" = tên model)
  sessions/danh_gia_thu_cong/gemini_judge_cache.jsonl          (cache, chạy lại thì bỏ qua dòng đã chấm)
Sau đó: python scripts/vifood54/human_eval_kit.py collect-caption --src 1_cham_caption_vlm_GEMINI.csv
API key: GEMINI_API_KEY hoặc llmdet_vietnamese_food/.env / .gemini_key (không in ra).
"""
import csv, json, os, re, sys, time
from PIL import Image

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = R + '/sessions/danh_gia_thu_cong'
sys.path.insert(0, R + '/llmdet_vietnamese_food')
from vifood54_vlm import load_api_key  # noqa: E402

MODELS = [m for m in os.environ.get('JUDGE_MODELS', 'gemini-3.5-flash,gemini-flash-latest,gemini-3.6-flash').split(',')]
PROMPT = """You are grading an automatically generated English caption of a food photo.
The photo has labelled boxes drawn on it; each label is the ground-truth dish name.
The caption sentences are numbered. Grade strictly against what is visible in the photo.

Caption:
{cap}

Ground-truth dishes in the photo: {names}

Return JSON only, with keys:
- "wrong": list of sentence numbers that describe something NOT true for the photo (wrong colour, wrong ingredient, wrong arrangement, wrong position, wrong count by more than one). Empty list if none.
- "fabricated": true if the caption mentions an item that is completely absent from the photo, else false.
- "missing": true if the caption omits a main dish or an important visual detail, else false.
- "overall": 1 (poor), 2 (usable), or 3 (good).
- "note": one short sentence in Vietnamese explaining the main problem (empty if none)."""


def main():
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=load_api_key(), http_options=types.HttpOptions(timeout=90_000))
    src = D + '/1_cham_caption_vlm.csv'
    rows = list(csv.reader(open(src, encoding='utf-8-sig')))
    head, rows = rows[0], rows[1:]
    cache_p = D + '/gemini_judge_cache.jsonl'
    cache = {}
    if os.path.exists(cache_p):
        for l in open(cache_p, encoding='utf-8'):
            o = json.loads(l); cache[o['STT']] = o
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()

    def one(r):
        img = Image.open(D + '/' + r[1]).convert('RGB')
        prompt = PROMPT.format(cap=r[4], names='see the box labels on the photo')
        res = None
        for m in MODELS:
            for attempt in range(3):
                try:
                    out = client.models.generate_content(model=m, contents=[img, prompt],
                                                         config=types.GenerateContentConfig(response_mime_type='application/json', temperature=0))
                    res = json.loads(out.text); res['model'] = m; break
                except Exception as e:  # noqa: BLE001
                    print(r[0], m, type(e).__name__, str(e)[:120], flush=True)
                    if '429' in str(e): break  # hết hạn mức model này -> sang model kế
                    time.sleep(3 * (attempt + 1))
            if res: break
        if not res: print('bo', r[0], flush=True); return
        res['STT'] = r[0]
        with lock:
            cache[r[0]] = res
            with open(cache_p, 'a', encoding='utf-8') as f: f.write(json.dumps(res, ensure_ascii=False) + '\n')
        print(r[0], res['model'], res.get('wrong'), res.get('overall'), flush=True)

    with ThreadPoolExecutor(int(os.environ.get('JUDGE_WORKERS', 8))) as ex:
        list(ex.map(one, [r for r in rows if r[0] not in cache]))
    out_rows = []
    for r in rows:
        o = cache.get(r[0])
        if o:
            n = int(r[3]); wrong = sorted({int(x) for x in o.get('wrong', []) if str(x).isdigit() and 1 <= int(x) <= n})
            r = r[:6] + [', '.join(map(str, wrong)), 'C' if o.get('fabricated') else 'K', 'C' if o.get('missing') else 'K',
                         str(int(o.get('overall', 0))), 'Gemini (' + o['model'] + ')']
        out_rows.append(r)
    head = head + ['Ghi chú của Gemini']
    out_rows = [r + [cache.get(r[0], {}).get('note', '')] for r in out_rows]
    with open(D + '/1_cham_caption_vlm_GEMINI.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(out_rows)
    print('xong', sum(1 for r in rows if r[0] in cache), '/', len(rows))


if __name__ == '__main__':
    main()
