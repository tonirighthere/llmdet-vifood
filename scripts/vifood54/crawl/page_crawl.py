#!/usr/bin/env python3
"""G4.1 bán tự động — bước 1b: lấy URL ảnh từ TRANG WEB món ăn (trang tìm kiếm/danh sách + bài viết liên quan).

Nguồn:
  (a) trang tìm kiếm cài sẵn (SEEDS: Điện máy XANH Vào bếp, Foody, Cookpad) theo từng món;
  (b) mọi trang người dán vào <RAW>/<lớp>/pages*.txt (mỗi dòng một URL trang: bài công thức, bài báo, danh sách...).
Mỗi trang gốc: lấy ảnh trong trang + đi tiếp 1 tầng sang liên kết CÙNG tên miền có tên món trong đường dẫn
(LINK_KEYS), tối đa --max-follow trang. Ghi "URL_ảnh URL_trang" vào <RAW>/<lớp>/urls_pages.txt (fetch_urls.py đọc).

Lịch sự & hợp lệ: tôn trọng robots.txt (trang cấm -> bỏ qua, có báo), ≥ 1 giây giữa hai lần gọi cùng tên miền,
User-Agent ghi rõ mục đích. Trang dựng bằng JavaScript (Pinterest, Tripadvisor, Instagram...) thường ra 0 ảnh: với các
trang đó dùng tiện ích trình duyệt chép URL ảnh rồi dán vào urls*.txt. Ảnh rác (quảng cáo, nồi hấp, nguyên liệu)
được clean_crawl + VLM + người duyệt lọc sau.

    python scripts/vifood54/crawl/page_crawl.py --raw crawl_raw            # mọi lớp
    python scripts/vifood54/crawl/page_crawl.py --raw crawl_raw --cls oc --no-seeds   # chỉ pages*.txt
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import zlib
from html.parser import HTMLParser
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auto_collect import UA, known_urls  # noqa: E402
from dish_specs import DISHES  # noqa: E402

# đoạn đường dẫn (không dấu) chứng tỏ trang nói về món -> được đi tiếp
LINK_KEYS: dict[str, tuple[str, ...]] = {
    'banh_gio': ('banh-gio',),
    'banh_pia': ('banh-pia',),
    'cao_lau': ('cao-lau',),
    'com_tam': ('com-tam',),
    'nem_chua': ('nem-chua',),
    'sup_cua': ('sup-cua',),
    'oc': ('oc-len', 'oc-huong', 'oc-luoc', 'oc-xao', 'oc-nuong', 'oc-buou', 'oc-mong-tay', 'oc-gioi', 'oc-hap',
           'quan-oc', 'oc-dua', 'oc-mit', 'cac-mon-oc', 'mon-oc'),
    'quay': ('quay-gion', 'dau-chao-quay', 'gio-chao-quay', 'banh-quay', 'quay-nong', 'pho-quay', 'chao-quay'),
}
# từ khóa (slug) cho trang tìm kiếm cài sẵn
SEED_SLUGS: dict[str, tuple[str, ...]] = {
    'banh_gio': ('banh-gio', 'cach-lam-banh-gio'),
    'banh_pia': ('banh-pia', 'cach-lam-banh-pia'),
    'cao_lau': ('cao-lau',),
    'com_tam': ('com-tam', 'cach-lam-com-tam'),
    'nem_chua': ('nem-chua', 'cach-lam-nem-chua'),
    'sup_cua': ('sup-cua', 'cach-nau-sup-cua'),
    'oc': ('oc-len-xao-dua', 'oc-huong', 'oc-xao', 'oc-luoc', 'oc-nuong'),
    'quay': ('dau-chao-quay', 'quay-gion', 'banh-quay'),
}
FOODY_CITIES = ('ho-chi-minh', 'ha-noi', 'da-nang', 'hue')


def seeds_for(cls: str) -> list[str]:
    out: list[str] = []
    for s in SEED_SLUGS[cls]:
        out.append(f'https://www.dienmayxanh.com/vao-bep/tim-kiem/{s}')
        out.append(f'https://cookpad.com/vn/tim-kiem/{urllib.parse.quote(s.replace("-", " "))}')
    for c in FOODY_CITIES:
        out.append(f'https://www.foody.vn/{c}/tim-kiem/{SEED_SLUGS[cls][0]}')
    return out


def ascii_path(url: str) -> str:
    p = urllib.parse.unquote(urllib.parse.urlparse(url).path).lower().replace('đ', 'd')
    p = ''.join(ch for ch in unicodedata.normalize('NFD', p) if unicodedata.category(ch) != 'Mn')
    return re.sub(r'[\s_+]+', '-', p)


BAD_IMG = re.compile(r'(logo|icon|avatar|sprite|banner|/ads?/|advert|placeholder|blank|loading|emoji|badge|'
                     r'button|qr[-_]?code|/users/|\d{2}x\d{2}(cq|_)|favicon)', re.I)


class PageParser(HTMLParser):
    def __init__(self, base: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base, self.imgs, self.links = base, [], []

    def _abs(self, u: Optional[str]) -> Optional[str]:
        u = (u or '').strip()
        if not u or u.startswith(('data:', 'javascript:', '#', 'mailto:')):
            return None
        return urllib.parse.urljoin(self.base, u)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        a = {k.lower(): v for k, v in attrs}
        if tag == 'img' or tag == 'source':
            best = None
            for key in ('data-srcset', 'srcset'):  # chọn ứng viên rộng nhất
                if a.get(key):
                    cands = []
                    for part in a[key].split(','):
                        bits = part.strip().split()
                        if bits:
                            w = int(re.sub(r'\D', '', bits[1]) or 0) if len(bits) > 1 and bits[1].endswith('w') else 0
                            cands.append((w, bits[0]))
                    if cands:
                        best = max(cands)[1]
                        break
            for u in (best, a.get('data-original'), a.get('data-src'), a.get('data-lazy-src'), a.get('src')):
                if (x := self._abs(u)):
                    self.imgs.append(x)
                    break
        elif tag == 'meta' and (a.get('property') or a.get('name') or '').lower() in ('og:image', 'twitter:image'):
            if (x := self._abs(a.get('content'))):
                self.imgs.append(x)
        elif tag == 'a' and (x := self._abs(a.get('href'))):
            self.links.append(x.split('#')[0])


class Crawler:
    def __init__(self, delay: float) -> None:
        self.delay, self.last, self.robots = delay, {}, {}
        self.stats = {'trang tải': 0, 'robots chặn': 0, 'lỗi': 0}

    def allowed(self, url: str) -> bool:
        host = urllib.parse.urlparse(url).netloc
        if host not in self.robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                raw = self._get(f'{urllib.parse.urlparse(url).scheme}://{host}/robots.txt', 512 * 1024)
                rp.parse(raw.decode('utf-8', 'replace').splitlines())
            except urllib.error.HTTPError as e:
                rp.parse([] if e.code >= 400 and e.code not in (401, 403) else ['User-agent: *', 'Disallow: /'])
            except (urllib.error.URLError, TimeoutError, OSError):
                rp.parse(['User-agent: *', 'Disallow: /'])  # không đọc được robots -> không cào
            self.robots[host] = rp
        ok = self.robots[host].can_fetch(UA, url)
        self.stats['robots chặn'] += not ok
        return ok

    def _get(self, url: str, cap: int) -> bytes:
        host = urllib.parse.urlparse(url).netloc
        wait = self.delay - (time.time() - self.last.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        self.last[host] = time.time()
        req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': 'text/html,*/*;q=0.8',
                                                   'Accept-Encoding': 'gzip, deflate', 'Accept-Language': 'vi,en;q=0.8'})
        with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310
            data = r.read(cap)
            enc = (r.headers.get('Content-Encoding') or '').lower()
        if enc == 'gzip':
            data = gzip.decompress(data)
        elif enc == 'deflate':
            data = zlib.decompress(data)
        return data

    def page(self, url: str) -> Optional[PageParser]:
        if not self.allowed(url):
            return None
        try:
            html = self._get(url, 5 * 2 ** 20).decode('utf-8', 'replace')
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, EOFError, zlib.error) as e:
            self.stats['lỗi'] += 1
            print(f'    lỗi {url[:90]}: {type(e).__name__} {str(e)[:60]}', flush=True)
            return None
        self.stats['trang tải'] += 1
        p = PageParser(url)
        p.feed(html)
        return p


def good_img(u: str) -> bool:
    path = urllib.parse.urlparse(u).path.lower()
    ext = os.path.splitext(path)[1]
    return ext not in ('.svg', '.gif', '.ico') and not BAD_IMG.search(u) and u.startswith('http')


def user_pages(raw: str, cls: str) -> list[str]:
    cdir = os.path.join(raw, cls)
    out: list[str] = []
    if os.path.isdir(cdir):
        for f in sorted(os.listdir(cdir)):
            if f.lower().startswith('pages') and f.lower().endswith('.txt'):
                with open(os.path.join(cdir, f), encoding='utf-8-sig') as fh:
                    out += [m for ln in fh for m in re.findall(r'https?://[^\s,"\'<>]+', ln)]
    return list(dict.fromkeys(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--cls', choices=sorted(DISHES), default=None)
    ap.add_argument('--no-seeds', action='store_true', help='chỉ dùng pages*.txt người dán')
    ap.add_argument('--max-follow', type=int, default=30, help='số trang con tối đa đi tiếp từ mỗi trang gốc')
    ap.add_argument('--max-pages', type=int, default=200, help='số trang tối đa mỗi lớp mỗi lần chạy')
    ap.add_argument('--per-page', type=int, default=40, help='số ảnh tối đa lấy từ một trang')
    ap.add_argument('--delay', type=float, default=1.0)
    a = ap.parse_args()
    raw = os.path.abspath(a.raw)
    seen_p = os.path.join(raw, 'page_crawl_seen.txt')
    visited = set(open(seen_p, encoding='utf-8').read().split()) if os.path.exists(seen_p) else set()
    cr = Crawler(a.delay)
    summary: dict[str, dict[str, int]] = {}
    for cls in ([a.cls] if a.cls else list(DISHES)):
        os.makedirs(os.path.join(raw, cls), exist_ok=True)
        known = known_urls(raw, cls)
        keys = LINK_KEYS[cls]
        roots = user_pages(raw, cls) + ([] if a.no_seeds else seeds_for(cls))
        new: list[tuple[str, str]] = []
        n_pages = 0
        per_host: dict[str, int] = {}
        for root in roots:
            if n_pages >= a.max_pages:
                break
            queue, depth0 = [root], True
            followed = 0
            while queue and n_pages < a.max_pages:
                url = queue.pop(0)
                if url in visited:
                    continue
                visited.add(url)
                p = cr.page(url)
                n_pages += 1
                if p is None:
                    continue
                got = 0
                for img in dict.fromkeys(p.imgs):
                    if got >= a.per_page:
                        break
                    if good_img(img) and img not in known:
                        known.add(img)
                        new.append((img, url))
                        got += 1
                host = urllib.parse.urlparse(url).netloc
                per_host[host] = per_host.get(host, 0) + got
                if depth0:  # đi tiếp 1 tầng: cùng tên miền, đường dẫn có tên món
                    for ln in dict.fromkeys(p.links):
                        if followed >= a.max_follow:
                            break
                        if (urllib.parse.urlparse(ln).netloc == host and ln not in visited
                                and any(k in ascii_path(ln) for k in keys)):
                            queue.append(ln)
                            followed += 1
                    depth0 = False
            print(f'  [{cls}] {root[:95]} -> tổng mới {len(new)}', flush=True)
        with open(os.path.join(raw, cls, 'urls_pages.txt'), 'a', encoding='utf-8') as f:
            f.writelines(f'{i} {pg}\n' for i, pg in new)
        with open(seen_p, 'w', encoding='utf-8') as f:  # lưu sau mỗi lớp: đứt giữa chừng không cào lại
            f.write('\n'.join(sorted(visited)) + '\n')
        summary[cls] = {'trang': n_pages, 'URL ảnh mới': len(new), **{h: n for h, n in per_host.items() if n}}
        print(f'{cls}: {summary[cls]}', flush=True)
    with open(seen_p, 'w', encoding='utf-8') as f:
        f.write('\n'.join(sorted(visited)) + '\n')
    print('\nTÓM TẮT:', json.dumps(cr.stats, ensure_ascii=False))
    for c, s in summary.items():
        print(f'  {c:9s} {s}')


if __name__ == '__main__':
    main()
