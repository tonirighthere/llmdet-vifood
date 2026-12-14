#!/usr/bin/env python3
"""G4.1 — tải ảnh từ danh sách URL do người thu ảnh tự chọn, đặt tên và ghi nguồn đúng định dạng clean_crawl.py.

Người thu ảnh mở trang, chọn ảnh đạt yêu cầu (sessions/HUONG_DAN_THU_ANH_G4.md), rồi dán vào
<RAW>/<lớp>/urls.txt mỗi dòng một ảnh:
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
import io
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image, UnidentifiedImageError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_crawl import NOVEL  # noqa: E402

FIELDS = ['filename', 'class', 'url', 'site', 'note']
UA = 'Mozilla/5.0 (research dataset collection; ViFood-54 thesis)'
MAX_BYTES = 20 * 2 ** 20
EXT = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp'}


def read_sources(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def fetch(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - URL do người dùng chọn
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('ảnh > 20 MB')
    return data


def next_index(cls_dir: str) -> int:
    nums = [int(m.group(1)) for f in os.listdir(cls_dir) if (m := re.match(r'(\d{4})\.', f))]
    return max(nums, default=0) + 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--cls', choices=sorted(NOVEL), default=None)
    a = ap.parse_args()
    raw = os.path.abspath(a.raw)
    src_path = os.path.join(raw, 'sources.csv')
    rows = read_sources(src_path)
    seen = {r['url'] for r in rows}
    new_rows: list[dict[str, str]] = []
    for cls in ([a.cls] if a.cls else sorted(NOVEL)):
        cdir = os.path.join(raw, cls)
        ufile = os.path.join(cdir, 'urls.txt')
        if not os.path.exists(ufile):
            continue
        ok = fail = skip = 0
        idx = next_index(cdir)
        with open(ufile, encoding='utf-8-sig') as f:
            lines = [ln.split() for ln in f if ln.strip() and not ln.lstrip().startswith('#')]
        for parts in lines:
            img_url, page = parts[0], (parts[1] if len(parts) > 1 else '')
            if img_url in seen:
                skip += 1
                continue
            try:
                data = fetch(img_url)
                with Image.open(io.BytesIO(data)) as im:
                    fmt = im.format
                    im.verify()
                if fmt not in EXT:
                    raise ValueError(f'định dạng {fmt} không nhận')
            except (urllib.error.URLError, TimeoutError, ValueError, OSError, UnidentifiedImageError) as e:
                print(f'  [{cls}] lỗi {img_url[:80]}: {type(e).__name__} {str(e)[:60]}')
                fail += 1
                continue
            name = f'{idx:04d}{EXT[fmt]}'
            with open(os.path.join(cdir, name), 'wb') as out:
                out.write(data)
            site = urllib.parse.urlparse(page or img_url).netloc
            new_rows.append({'filename': f'{cls}/{name}', 'class': cls, 'url': img_url, 'site': site,
                             'note': f'page={page}' if page else ''})
            seen.add(img_url)
            idx += 1
            ok += 1
        print(f'{cls}: tải {ok}, lỗi {fail}, đã có {skip}')
    if new_rows:
        write_header = not os.path.exists(src_path)
        with open(src_path, 'a', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, FIELDS)
            if write_header:
                w.writeheader()
            w.writerows(new_rows)
    print(f'thêm {len(new_rows)} dòng vào {src_path}')


if __name__ == '__main__':
    main()
