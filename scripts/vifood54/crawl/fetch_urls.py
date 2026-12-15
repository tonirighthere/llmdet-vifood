#!/usr/bin/env python3
"""G4.1 — tải ảnh từ danh sách URL do người thu ảnh tự chọn, đặt tên và ghi nguồn đúng định dạng clean_crawl.py.

Người thu ảnh mở trang, chọn ảnh đạt yêu cầu (sessions/HUONG_DAN_THU_ANH_G4.md), rồi dán vào
<RAW>/<lớp>/urls.txt mỗi dòng một ảnh (auto_collect.py ghi thêm <RAW>/<lớp>/auto_urls.txt cùng định dạng,
giấy phép/tác giả trong <RAW>/auto_meta.jsonl — được chép vào cột note):
    <URL ảnh>                      (link trực tiếp tới file ảnh: chuột phải -> "Sao chép địa chỉ hình ảnh")
    <URL ảnh> <URL trang chứa ảnh>  (nên có: để trích nguồn)
Dòng trống và dòng bắt đầu bằng # bị bỏ qua.

    python scripts/vifood54/crawl/fetch_urls.py --raw <RAW>            # mọi lớp có urls.txt
    python scripts/vifood54/crawl/fetch_urls.py --raw <RAW> --cls com_tam

Ảnh lưu thành <RAW>/<lớp>/NNNN.<đuôi> (số tiếp theo), thêm dòng vào <RAW>/sources.csv. Chạy lại an toàn: URL đã có
trong sources.csv thì bỏ qua. Chỉ dùng thư viện chuẩn + Pillow. Không tải từ trang cấm sao chép.
"""
from __future__ import annotations

import argparse
import csv
import json
import io
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, UnidentifiedImageError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_crawl import NOVEL  # noqa: E402

FIELDS = ['filename', 'class', 'url', 'site', 'note']
UA = 'ViFood54-thesis-crawler/1.0 (research dataset; https://github.com/tonirighthere/llmdet-vifood)'
MAX_BYTES = 20 * 2 ** 20
EXT = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp'}


def read_sources(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def fetch(url: str, timeout: int = 20, referer: str = '') -> bytes:
    h = {'User-Agent': UA, **({'Referer': referer} if referer else {})}  # nhiều CDN chặn ảnh không có Referer
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - URL do người dùng chọn
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('ảnh > 20 MB')
    return data


def next_index(cls_dir: str) -> int:
    nums = [int(m.group(1)) for f in os.listdir(cls_dir) if (m := re.match(r'(\d{4})\.', f))]
    return max(nums, default=0) + 1


def load_meta(raw: str) -> dict[str, dict]:
    p = os.path.join(raw, 'auto_meta.jsonl')
    if not os.path.exists(p):
        return {}
    with open(p, encoding='utf-8') as f:
        return {(d := json.loads(ln))['url']: d for ln in f if ln.strip()}


def download(url: str, page: str = '') -> tuple[str, bytes | str]:
    """-> (định dạng, bytes) hoặc ('', thông báo lỗi). Chạy trong luồng phụ: không ghi file."""
    try:
        data = fetch(url, referer=page)
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
        if fmt not in EXT:
            return '', f'định dạng {fmt} không nhận'
        return fmt, data
    except (urllib.error.URLError, TimeoutError, ValueError, OSError, UnidentifiedImageError) as e:
        return '', f'{type(e).__name__} {str(e)[:60]}'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--cls', choices=sorted(NOVEL), default=None)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    raw = os.path.abspath(a.raw)
    src_path = os.path.join(raw, 'sources.csv')
    seen = {r['url'] for r in read_sources(src_path)}
    meta = load_meta(raw)
    total = 0
    for cls in ([a.cls] if a.cls else sorted(NOVEL)):
        cdir = os.path.join(raw, cls)
        if not os.path.isdir(cdir):
            continue
        todo: list[tuple[str, str]] = []
        # urls*.txt (người dán; Drive đổi tên file tải lên trùng thành "urls (1).txt") trước, rồi auto_urls.txt
        names = sorted(f for f in os.listdir(cdir) if f.lower().startswith('urls') and f.lower().endswith('.txt'))
        for name in names + ['auto_urls.txt']:
            ufile = os.path.join(cdir, name)
            if not os.path.exists(ufile):
                continue
            with open(ufile, encoding='utf-8-sig') as f:
                for ln in f:
                    parts = ln.split()
                    if parts and not parts[0].startswith('#') and parts[0] not in seen:
                        seen.add(parts[0])
                        todo.append((parts[0], parts[1] if len(parts) > 1 else ''))
        if not todo:
            continue
        ok = fail = 0
        idx = next_index(cdir)
        for k in range(0, len(todo), 64):  # theo khối: giữ RAM thấp, ghi sources.csv dần (đứt giữa chừng không mất)
            chunk = todo[k:k + 64]
            with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
                results = list(ex.map(lambda t: download(t[0], t[1]), chunk))
            rows: list[dict[str, str]] = []
            for (img_url, page), (fmt, data) in zip(chunk, results):
                if not fmt:
                    fail += 1
                    continue
                name = f'{idx:04d}{EXT[fmt]}'
                with open(os.path.join(cdir, name), 'wb') as out:
                    out.write(data)  # type: ignore[arg-type]
                m = meta.get(img_url, {})
                page = page or m.get('page', '')
                note = ';'.join(x for x in (f'page={page}' if page else '',
                                            f"license={m['license']}" if m.get('license') else '',
                                            f"creator={str(m['creator'])[:80]}" if m.get('creator') else '',
                                            f"via={m['source']}" if m.get('source') else '') if x)
                rows.append({'filename': f'{cls}/{name}', 'class': cls, 'url': img_url,
                             'site': urllib.parse.urlparse(page or img_url).netloc, 'note': note})
                idx += 1
                ok += 1
            if rows:
                write_header = not os.path.exists(src_path)
                with open(src_path, 'a', encoding='utf-8', newline='') as f:
                    w = csv.DictWriter(f, FIELDS)
                    if write_header:
                        w.writeheader()
                    w.writerows(rows)
            print(f'  [{cls}] {min(k + 64, len(todo))}/{len(todo)} · tải {ok} · lỗi {fail}', flush=True)
        print(f'{cls}: tải {ok}, lỗi {fail}', flush=True)
        total += ok
    print(f'thêm {total} ảnh, nguồn ghi ở {src_path}')


if __name__ == '__main__':
    main()
