#!/usr/bin/env python3
"""G4 p4g — tách cụm danh từ (CPU) + Gemma kiểm chứng từng cụm (GPU, vLLM) cho caption chỉ-từ-ảnh D1 và D2.

Cụm dùng cho: (1) prompt teacher vẽ pseudo-box D2 (p4h); (2) grounding text khi train (R3); (3) region caption (R1/R2).
Kiểm chứng: mô hình KHÁC mô hình sinh caption (Gemma ≠ Qwen) xem cả ảnh, trả lời yes/no cho TỪNG cụm; điểm = P(yes)
từ logprob token đầu (cách tốt nhất đo được ở sessions/2026-11-16_caption_v3.md). Ngưỡng ghi trước: 0,5 (plan 9.6).
Cụm bị bác bị bỏ; câu caption chứa nguyên văn cụm bị bác bị bỏ.

    python verify_phrases.py extract  --set D1 --captions <train_B.jsonl> --out <dir>      # CPU
    python verify_phrases.py verify   --set D1 --out <dir> [--url http://localhost:8001]  # GPU (vLLM Gemma)
    python verify_phrases.py finalize --out <dir>                                         # CPU -> phrases_final_*.jsonl
Ra trong <dir>: phrases_<set>.jsonl, verify_<set>.jsonl, phrases_final_<set>.jsonl, VERIFY_REPORT.md. Chạy lại an toàn.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
from gen_caption_imgonly import SENT, open_image, read_jsonl  # noqa: E402

THR = 0.5            # ghi trước (plan 9.6); không dò trên kết quả
MAX_PHRASES = 10     # mỗi ảnh: ưu tiên dish > component > chunk
MAX_WORDS = 8
VERIFY_PROMPT = 'Is this visible in the image (fully or partly): "{p}"? Answer yes or no.'
ARTICLE = re.compile(r'^(a|an|the|some|two|three|several|many|few)\s+', re.I)
VAGUE = {'image', 'photo', 'picture', 'scene', 'background', 'food', 'dish', 'meal', 'item', 'items', 'thing', 'things',
         'variety', 'top', 'side', 'center', 'left', 'right', 'front', 'part', 'piece', 'pieces', 'surface', 'view',
         'close-up', 'closeup', 'shot', 'color', 'colors', 'texture', 'appearance', 'arrangement', 'portion'}
SPEC = re.compile(r'\b(possibl\w*|likely|probabl\w*|perhaps|maybe|appear\w*|seem\w*|suggest\w*|indicat\w*|'
                  r'delicious|tasty|flavou?r\w*|aroma\w*|fragran\w*|fresh|appetizing|inviting)\b', re.I)
_LOCK = threading.Lock()


def append_jsonl(path: str, row: dict) -> None:
    with _LOCK, open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def norm(p: Any) -> Optional[str]:
    """chuẩn hóa một cụm; None nếu không dùng được (quá dài, mơ hồ, suy đoán)."""
    if not isinstance(p, str):
        return None
    p = re.sub(r'\s+', ' ', p.strip().lower().strip('.,;:!"\'()'))
    p = ARTICLE.sub('', p)
    if not p or not re.fullmatch(r"[a-z][a-z0-9 ,'\-]*", p) or len(p.split()) > MAX_WORDS:
        return None
    if SPEC.search(p) or p in VAGUE or all(w in VAGUE for w in p.split()):
        return None
    return p


def load_spacy():
    try:
        import spacy
    except ImportError:
        print('!! không có spaCy -> bỏ cụm danh từ từ câu caption (vẫn còn dishes/components)')
        return None
    try:
        return spacy.load('en_core_web_sm', disable=['ner', 'lemmatizer'])
    except OSError:
        subprocess.run([sys.executable, '-m', 'spacy', 'download', 'en_core_web_sm', '-q'], check=False)
        try:
            return spacy.load('en_core_web_sm', disable=['ner', 'lemmatizer'])
        except OSError:
            print('!! không tải được en_core_web_sm -> bỏ cụm danh từ từ câu caption')
            return None


# ───────────────────────────── extract (CPU) ─────────────────────────────

def cmd_extract(a: argparse.Namespace) -> None:
    rows = read_jsonl(a.captions)
    nlp = load_spacy()
    docs = nlp.pipe((r.get('caption') or '' for r in rows), batch_size=256) if nlp else (None for _ in rows)
    out_p = os.path.join(a.out, f'phrases_{a.set}.jsonl')
    n_kind: dict[str, int] = {'dish': 0, 'component': 0, 'chunk': 0}
    with open(out_p, 'w', encoding='utf-8') as f:
        for r, doc in zip(rows, docs):
            items: list[dict[str, Any]] = []
            seen: set[str] = set()

            def add(text: Any, kind: str, dish: int) -> None:
                t = norm(text)
                if t and t not in seen:
                    seen.add(t)
                    items.append({'text': t, 'kind': kind, 'dish': dish})
            dishes = [d for d in (r.get('dishes') or []) if isinstance(d, dict)]
            for i, d in enumerate(dishes):
                add(d.get('phrase'), 'dish', i)
            for i, d in enumerate(dishes):
                for c in (d.get('components') or [])[:6]:
                    add(c, 'component', i)
            if doc is not None:
                for ch in doc.noun_chunks:
                    if any(t.pos_ in ('NOUN', 'PROPN') for t in ch) and 1 <= len(ch) <= 6:
                        add(ch.text, 'chunk', -1)
            order = {'dish': 0, 'component': 1, 'chunk': 2}
            items = sorted(items, key=lambda x: order[x['kind']])[:MAX_PHRASES]
            for it in items:
                n_kind[it['kind']] += 1
            f.write(json.dumps({'filename': r['filename'], 'set': a.set, 'gt': r.get('gt', []),
                                'caption': r.get('caption', ''), 'phrases': items}, ensure_ascii=False) + '\n')
    print(f'{a.set}: {len(rows)} ảnh -> {out_p} · cụm {n_kind} · TB {sum(n_kind.values()) / max(len(rows), 1):.1f}/ảnh')


# ───────────────────────────── verify (GPU) ─────────────────────────────

class YesNo:
    """P(yes) qua vLLM /v1/chat/completions (logprobs token đầu); an toàn đa luồng."""

    def __init__(self, url: str, max_side: int) -> None:
        self.base = url.rstrip('/') + ('' if url.rstrip('/').endswith('/v1') else '/v1')
        with urllib.request.urlopen(self.base + '/models', timeout=30) as r:
            self.model = json.load(r)['data'][0]['id']
        self.max_side = max_side

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode()
        last: Optional[Exception] = None
        for k in range(3):
            try:
                rq = urllib.request.Request(self.base + '/chat/completions', data=data,
                                            headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(rq, timeout=300) as r:
                    return json.load(r)
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                last = e
                time.sleep(3 * (k + 1))
        raise RuntimeError(f'vLLM {self.base}: {last}')

    def score(self, img_url: str, phrase: str) -> Optional[float]:
        msg = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': img_url}},
                                            {'type': 'text', 'text': VERIFY_PROMPT.format(p=phrase)}]}]
        r = self._post({'model': self.model, 'messages': msg, 'temperature': 0.0, 'max_tokens': 1,
                        'logprobs': True, 'top_logprobs': 20})
        try:
            tops = r['choices'][0]['logprobs']['content'][0]['top_logprobs']
        except (KeyError, IndexError, TypeError):
            tops = []
        py = sum(math.exp(t['logprob']) for t in tops if t['token'].strip().lower() in ('yes', 'y'))
        pn = sum(math.exp(t['logprob']) for t in tops if t['token'].strip().lower() in ('no', 'n'))
        if py + pn > 0.05:
            return py / (py + pn)
        # token đầu không phải yes/no (vd. mô hình mở đầu bằng ký tự khác): hỏi lại, đọc chữ
        r = self._post({'model': self.model, 'messages': msg, 'temperature': 0.0, 'max_tokens': 8})
        txt = (r['choices'][0]['message']['content'] or '').strip().lower()
        return 1.0 if txt.startswith('yes') else 0.0 if txt.startswith('no') else None


def img_data_url(filename: str, max_side: int) -> str:
    img = open_image(ROOT, filename, max_side)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def cmd_verify(a: argparse.Namespace) -> None:
    src = os.path.join(a.out, f'phrases_{a.set}.jsonl')
    dst = os.path.join(a.out, f'verify_{a.set}.jsonl')
    rows = read_jsonl(src)
    done = {r['filename'] for r in read_jsonl(dst)} if os.path.exists(dst) else set()
    rows = [r for r in rows if r['filename'] not in done and r['phrases']][: a.limit or None]
    yn = YesNo(a.url, a.max_side)
    if 'qwen' in yn.model.lower():
        print(f'!! CẢNH BÁO: mô hình kiểm chứng ({yn.model}) cùng dòng Qwen với mô hình sinh caption')
    print(f'{yn.model}: {a.set} còn {len(rows)} ảnh, {sum(len(r["phrases"]) for r in rows)} cụm -> {dst}', flush=True)

    def work(r: dict) -> dict:
        url = img_data_url(r['filename'], a.max_side)
        return {'filename': r['filename'], 'model': yn.model,
                'scores': {p['text']: (None if (s := yn.score(url, p['text'])) is None else round(s, 4))
                           for p in r['phrases']}}
    t0, n_err = time.time(), 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, r): r['filename'] for r in rows}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                append_jsonl(dst, fu.result())
            except (OSError, RuntimeError, ValueError) as e:
                n_err += 1
                print(f'!! {futs[fu]}: {type(e).__name__}: {str(e)[:120]}', flush=True)
            if k % 200 == 0 or k == len(rows):
                el = time.time() - t0
                print(f'{k}/{len(rows)} · {el / k:.2f}s/ảnh · còn ~{el / k * (len(rows) - k) / 60:.0f} phút · lỗi {n_err}',
                      flush=True)


# ───────────────────────────── finalize (CPU) ─────────────────────────────

def cmd_finalize(a: argparse.Namespace) -> None:
    trust = {x.strip() for x in a.trust_dish.split(',') if x.strip()}
    lines = ['# Kiểm chứng cụm (p4g)', '', f'Ngưỡng ghi trước: P(yes) ≥ {THR}. Cổng (plan mục 3): tỉ lệ cụm bị bác ≤ 10%.',
             f'Cụm dish không theo Gemma (plan 9.7, soát tay): {sorted(trust) or "không"}', '',
             '| Tập | Ảnh | Cụm | Bị bác (Gemma → sau 9.7) | dish bị bác (Gemma → sau 9.7) | component bị bác | '
             'chunk bị bác | Không đọc được | Câu caption bị bỏ | Ảnh còn ≥ 1 cụm dish |', '|' + '---|' * 10]
    for s in ('D1', 'D2'):
        pp, vp = os.path.join(a.out, f'phrases_{s}.jsonl'), os.path.join(a.out, f'verify_{s}.jsonl')
        if not (os.path.exists(pp) and os.path.exists(vp)):
            continue
        ver = {r['filename']: r['scores'] for r in read_jsonl(vp)}
        tot = rej = unk = drop_sent = has_dish = overridden = 0
        by_kind: dict[str, list[int]] = {'dish': [0, 0], 'component': [0, 0], 'chunk': [0, 0]}
        rows = [r for r in read_jsonl(pp) if r['filename'] in ver]
        with open(os.path.join(a.out, f'phrases_final_{s}.jsonl'), 'w', encoding='utf-8') as f:
            for r in rows:
                sc = ver[r['filename']]
                keep, bad = [], []
                for p in r['phrases']:
                    v = sc.get(p['text'])
                    tot += 1
                    by_kind[p['kind']][1] += 1
                    if v is None:
                        unk += 1  # không đọc được -> giữ, ghi nhận
                        keep.append({**p, 'p_yes': None})
                    elif v >= THR:
                        keep.append({**p, 'p_yes': v})
                    elif p['kind'] == 'dish' and s in trust:
                        # plan 9.7: soát tay cho thấy Gemma bác nhầm cụm dish (không biết tên món Việt) -> giữ;
                        # D2: tên món đã được người duyệt xác nhận; D1: p4i chỉ nhận khi cụm khớp box GT (need_gt)
                        overridden += 1
                        keep.append({**p, 'p_yes': v, 'gemma_overridden': True, 'need_gt': s == 'D1'})
                    else:
                        rej += 1
                        by_kind[p['kind']][0] += 1
                        bad.append(p['text'])
                sents = SENT.split((r.get('caption') or '').strip())
                kept_s = [x for x in sents if not any(b in x.lower() for b in bad)]
                drop_sent += len(sents) - len(kept_s)
                has_dish += any(p['kind'] == 'dish' for p in keep)
                f.write(json.dumps({'filename': r['filename'], 'set': s, 'gt': r['gt'], 'phrases': keep,
                                    'rejected': bad, 'caption': ' '.join(kept_s).strip()}, ensure_ascii=False) + '\n')
        pct = lambda x, y: f'{100 * x / max(y, 1):.1f}%'  # noqa: E731
        raw_dish = by_kind['dish'][0] + (overridden if s in trust else 0)
        lines.append(f'| {s} | {len(rows)} | {tot} | **{pct(rej + overridden, tot)}** → sau 9.7: {pct(rej, tot)} | '
                     f'{pct(raw_dish, by_kind["dish"][1])} → {pct(by_kind["dish"][0], by_kind["dish"][1])} | '
                     + ' | '.join(pct(*by_kind[k]) for k in ('component', 'chunk'))
                     + f' | {unk} | {drop_sent} | {pct(has_dish, len(rows))} |')
    lines += ['', 'Cụm bị bác bị bỏ khỏi prompt teacher, grounding text và region caption; câu caption chứa nguyên văn '
              'cụm bị bác bị bỏ. "Không đọc được" = mô hình không trả yes/no -> giữ cụm.']
    with open(os.path.join(a.out, 'VERIFY_REPORT.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--set', choices=['D1', 'D2'], required=True)
    e.add_argument('--captions', required=True)
    e.add_argument('--out', required=True)
    v = sub.add_parser('verify')
    v.add_argument('--set', choices=['D1', 'D2'], required=True)
    v.add_argument('--out', required=True)
    v.add_argument('--url', default='http://localhost:8001')
    v.add_argument('--workers', type=int, default=48)
    v.add_argument('--max-side', type=int, default=896)
    v.add_argument('--limit', type=int, default=0)
    fz = sub.add_parser('finalize')
    fz.add_argument('--out', required=True)
    fz.add_argument('--trust-dish', default='', help='vd. D1,D2: cụm dish không theo Gemma (plan 9.7)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {'extract': cmd_extract, 'verify': cmd_verify, 'finalize': cmd_finalize}[a.cmd](a)


if __name__ == '__main__':
    main()
