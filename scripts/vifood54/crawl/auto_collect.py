#!/usr/bin/env python3
"""G4.1 bán tự động — bước 1: thu URL ảnh 8 món novel từ nguồn MỞ, có giấy phép (Openverse + Wikimedia Commons).

Không cào Google/Bing (vi phạm điều khoản, IP Colab bị chặn bằng CAPTCHA). Người thu ảnh vẫn có thể dán thêm URL vào
<RAW>/<lớp>/urls.txt; script này chỉ ghi <RAW>/<lớp>/auto_urls.txt và <RAW>/auto_meta.jsonl (giấy phép, tác giả,
trang gốc, từ khóa) để fetch_urls.py ghi nguồn đầy đủ.

    python scripts/vifood54/crawl/auto_collect.py --raw crawl_raw                 # mọi lớp, mọi nguồn
    python scripts/vifood54/crawl/auto_collect.py --raw crawl_raw --cls oc --sources commons

Openverse ẩn danh: ≤ 20 kết quả/trang, tối đa ~240 kết quả mỗi từ khóa, giới hạn tốc độ thấp. Có token thì nhanh hơn:
đặt biến môi trường OPENVERSE_CLIENT_ID / OPENVERSE_CLIENT_SECRET (để trong Colab Secrets, không ghi vào code).
Chạy lại an toàn: URL đã có (auto_urls.txt, urls.txt, sources.csv) thì bỏ qua.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dish_specs import DISHES  # noqa: E402

UA = 'ViFood54-thesis-crawler/1.0 (research dataset; https://github.com/tonirighthere/llmdet-vifood)'
OV_API = 'https://api.openverse.org/v1'
WM_API = 'https://commons.wikimedia.org/w/api.php'
MIN_SIDE = 300
OK_EXT = ('.jpg', '.jpeg', '.png', '.webp')


def http_json(url: str, data: Optional[bytes] = None, headers: Optional[dict[str, str]] = None,
              tries: int = 5) -> Optional[dict[str, Any]]:
    """GET/POST trả JSON; 429/5xx thì chờ (Retry-After) rồi thử lại; 4xx khác trả None (vd. vượt trang cuối)."""
    h = {'User-Agent': UA, 'Accept': 'application/json', **(headers or {})}
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=30) as r:  # noqa: S310
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = float(e.headers.get('Retry-After') or 0) or min(60.0, 5.0 * 2 ** t)
                print(f'    HTTP {e.code}, chờ {wait:.0f}s', flush=True)
                time.sleep(wait)
                continue
            return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            print(f'    lỗi mạng {type(e).__name__}: {str(e)[:80]}', flush=True)
            time.sleep(3.0 * (t + 1))
    return None


def openverse_token() -> Optional[str]:
    cid, sec = os.environ.get('OPENVERSE_CLIENT_ID'), os.environ.get('OPENVERSE_CLIENT_SECRET')
    if not (cid and sec):
        return None
    body = urllib.parse.urlencode({'grant_type': 'client_credentials', 'client_id': cid,
                                   'client_secret': sec}).encode()
    d = http_json(f'{OV_API}/auth_tokens/token/', body, {'Content-Type': 'application/x-www-form-urlencoded'})
    if not d or 'access_token' not in d:
        print('!! không lấy được token Openverse (đã xác minh email chưa?) -> chạy ẩn danh', flush=True)
        return None
    return str(d['access_token'])


def search_openverse(q: str, limit: int, token: Optional[str], sleep: float) -> Iterator[dict[str, Any]]:
    size = 50 if token else 20
    hdr = {'Authorization': f'Bearer {token}'} if token else {}
    page, got = 1, 0
    while got < limit:
        params = urllib.parse.urlencode({'q': q, 'page': page, 'page_size': size, 'mature': 'false'})
        d = http_json(f'{OV_API}/images/?{params}', headers=hdr)
        time.sleep(sleep)
        res = (d or {}).get('results') or []
        if not res:
            return
        for r in res:
            w, h = r.get('width') or 0, r.get('height') or 0
            ext = os.path.splitext(urllib.parse.urlparse(r.get('url') or '').path)[1].lower()
            if (w and h and min(w, h) < MIN_SIDE) or (ext and ext not in OK_EXT) or not r.get('url'):
                continue
            got += 1
            yield {'url': r['url'], 'page': r.get('foreign_landing_url') or '', 'source': 'openverse:' +
                   str(r.get('source') or r.get('provider') or ''), 'license': f"cc-{r.get('license', '')} "
                   f"{r.get('license_version', '')}".strip(), 'creator': r.get('creator') or '',
                   'title': r.get('title') or '', 'width': w, 'height': h}
        if page >= int((d or {}).get('page_count') or 0):
            return
        page += 1


def strip_html(s: str) -> str:
    return html.unescape(re.sub(r'<[^>]+>', '', s or '')).strip()


def search_commons(q: str, limit: int, sleep: float) -> Iterator[dict[str, Any]]:
    cont: dict[str, str] = {}
    got = 0
    while got < limit:
        params = {'action': 'query', 'format': 'json', 'generator': 'search', 'gsrsearch': f'{q} filetype:bitmap',
                  'gsrnamespace': '6', 'gsrlimit': '50', 'prop': 'imageinfo', 'iiurlwidth': '1280',
                  'iiprop': 'url|size|mime|extmetadata', **cont}
        d = http_json(f'{WM_API}?{urllib.parse.urlencode(params)}')
        time.sleep(sleep)
        pages = ((d or {}).get('query') or {}).get('pages') or {}
        if not pages:
            return
        for p in pages.values():
            ii = (p.get('imageinfo') or [{}])[0]
            w, h = ii.get('width') or 0, ii.get('height') or 0
            if ii.get('mime') not in ('image/jpeg', 'image/png', 'image/webp') or min(w, h) < MIN_SIDE:
                continue
            meta = ii.get('extmetadata') or {}
            got += 1
            yield {'url': ii.get('thumburl') or ii.get('url'), 'page': ii.get('descriptionurl') or '',
                   'source': 'wikimedia_commons', 'license': strip_html(meta.get('LicenseShortName', {}).get('value', '')),
                   'creator': strip_html(meta.get('Artist', {}).get('value', ''))[:200], 'title': p.get('title', ''),
                   'width': w, 'height': h}
        if 'continue' not in (d or {}):
            return
        cont = {k: str(v) for k, v in d['continue'].items()}


def known_urls(raw: str, cls: str) -> set[str]:
    seen: set[str] = set()
    cdir = os.path.join(raw, cls)
    names = [f for f in os.listdir(cdir) if f.lower().endswith('.txt')] if os.path.isdir(cdir) else []
    for name in names:
        p = os.path.join(cdir, name)
        if os.path.exists(p):
            with open(p, encoding='utf-8-sig') as f:
                seen |= {ln.split()[0] for ln in f if ln.strip() and not ln.lstrip().startswith('#')}
    src = os.path.join(raw, 'sources.csv')
    if os.path.exists(src):
        with open(src, encoding='utf-8-sig', newline='') as f:
            seen |= {r['url'] for r in csv.DictReader(f)}
    return seen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--cls', choices=sorted(DISHES), default=None)
    ap.add_argument('--sources', default='openverse,commons')
    ap.add_argument('--per-query', type=int, default=150, help='tối đa URL mới mỗi từ khóa mỗi nguồn')
    ap.add_argument('--per-class', type=int, default=600, help='tối đa URL mới mỗi lớp trong một lần chạy')
    ap.add_argument('--sleep', type=float, default=1.2, help='giây nghỉ giữa hai lần gọi API (lịch sự, tránh 429)')
    a = ap.parse_args()
    raw = os.path.abspath(a.raw)
    srcs = [s.strip() for s in a.sources.split(',') if s.strip()]
    bad = set(srcs) - {'openverse', 'commons'}
    if bad:
        raise SystemExit(f'!! nguồn không hỗ trợ: {sorted(bad)}')
    token = openverse_token() if 'openverse' in srcs else None
    print(f"Openverse: {'có token' if token else 'ẩn danh'} · nguồn {srcs}", flush=True)
    summary: dict[str, dict[str, int]] = {}
    for cls in ([a.cls] if a.cls else list(DISHES)):
        os.makedirs(os.path.join(raw, cls), exist_ok=True)
        seen = known_urls(raw, cls)
        new: list[dict[str, Any]] = []
        per_src: dict[str, int] = {}
        for q in DISHES[cls].queries:
            for s in srcs:
                if len(new) >= a.per_class:
                    break
                it = (search_openverse(q, a.per_query, token, a.sleep) if s == 'openverse'
                      else search_commons(q, a.per_query, a.sleep))
                n0 = len(new)
                for r in it:
                    if r['url'] in seen:
                        continue
                    seen.add(r['url'])
                    new.append({**r, 'cls': cls, 'query': q})
                    if len(new) >= a.per_class:
                        break
                per_src[s] = per_src.get(s, 0) + len(new) - n0
                print(f'  [{cls}] {s:9s} "{q}": +{len(new) - n0}', flush=True)
        with open(os.path.join(raw, cls, 'auto_urls.txt'), 'a', encoding='utf-8') as f:
            f.writelines(f"{r['url']} {r['page']}".rstrip() + '\n' for r in new)
        with open(os.path.join(raw, 'auto_meta.jsonl'), 'a', encoding='utf-8') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in new)
        summary[cls] = {**per_src, 'tổng': len(new)}
        print(f'{cls}: +{len(new)} URL mới {per_src}', flush=True)
    print('\nTÓM TẮT (URL mới, CHƯA lọc):')
    for c, s in summary.items():
        flag = '  <- ít: cần người dán thêm URL vào urls.txt' if s['tổng'] < 200 else ''
        print(f'  {c:9s} {s}{flag}')


if __name__ == '__main__':
    main()
