#!/usr/bin/env python3
"""G4.1 bán tự động — bước 5: sinh trang duyệt ảnh (HTML tự chứa, mỗi món một file) từ manifest + kết quả VLM.

Người duyệt mở file bằng Chrome/Edge (không cần mạng), bấm vào ảnh để giữ/loại, rồi bấm "Xuất quyết định" để tải
review_<lớp>__<tên>.json và đưa lên Drive: <OUT>/review/decisions/. Trạng thái tự lưu trong trình duyệt.

    python scripts/vifood54/crawl/make_review.py --d2 grounding_data/vifood54/crawl_d2
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
from clean_crawl import GATE, NOVEL  # noqa: E402
from dish_specs import DISHES  # noqa: E402

ORDER = {'keep': 0, 'check': 1, 'reject': 2}


def item_key(filename: str) -> str:
    """khóa ổn định: <lớp>/<tên file> (không đổi khi lọc lại bằng clean_crawl --overwrite)."""
    p = filename.replace('\\', '/').split('/')
    return '/'.join(p[-2:])


def thumb(path: str, side: int = 320) -> str:
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    except (OSError, UnidentifiedImageError):
        return ''
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=72)
    return base64.b64encode(buf.getvalue()).decode()


PAGE = """<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Duyệt ảnh D2 · __TITLE__</title>
<style>
:root{--ink:#1b1f23;--mute:#5d6570;--rule:#d9dde2;--ok:#1f7a4d;--bad:#b3261e;--warn:#9a6700;--bg:#fff}
body{margin:0;font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;color:var(--ink);background:var(--bg)}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--rule);padding:12px 18px;z-index:2}
h1{font-size:20px;margin:0 0 4px}.def{color:var(--mute);font-size:14px;max-width:1100px}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:10px}
button,select,input{font:inherit;min-height:38px;padding:0 12px;border:1px solid var(--rule);border-radius:8px;background:#fff}
button.primary{background:var(--ink);color:#fff;border-color:var(--ink)}
.count{font-weight:600}.gate-ok{color:var(--ok)}.gate-no{color:var(--bad)}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px;padding:14px 18px}
.card{border:2px solid var(--ok);border-radius:10px;overflow:hidden;background:#fff;cursor:pointer;position:relative}
.card.drop{border-color:var(--bad);opacity:.45}.card img{width:100%;height:180px;object-fit:cover;display:block}
.card .m{padding:6px 8px;font-size:12px;color:var(--mute)}.card .k{font-weight:600;color:var(--ink)}
.tag{position:absolute;top:6px;left:6px;font:600 11px/1 system-ui;padding:4px 6px;border-radius:6px;color:#fff}
.t-keep{background:var(--ok)}.t-check{background:var(--warn)}.t-reject{background:var(--bad)}
.zoom{position:absolute;top:6px;right:6px;min-height:28px;padding:0 8px;font-size:12px}
.state{position:absolute;bottom:58px;right:8px;font:700 22px/1 system-ui}
#modal{position:fixed;inset:0;background:rgba(0,0,0,.8);display:none;align-items:center;justify-content:center;z-index:5}
#modal img{max-width:92vw;max-height:88vh}
</style></head><body>
<header><h1>__TITLE__</h1><div class="def"><b>Nhận:</b> __LOOK__<br><b>Dễ nhầm (loại):</b> __CONF__</div>
<div class="bar"><span class="count" id="cnt"></span>
<select id="flt"><option value="all">Tất cả</option><option value="keep">VLM: keep</option><option value="check">VLM: check</option>
<option value="reject">VLM: reject</option><option value="drop">Đang loại</option><option value="new">Ảnh MỚI (chưa xuất lần nào)</option></select>
<input id="who" placeholder="Tên người duyệt (bắt buộc)" size="22">
<button class="primary" id="exp">Xuất quyết định (.json)</button><button id="rst">Về gợi ý VLM</button>
<span class="def">Bấm vào ảnh để đổi Giữ ↔ Loại · nút 🔍 phóng to · tự lưu trên trình duyệt này</span></div></header>
<main id="g"></main><div id="modal"><img id="big" alt=""></div>
<script>
const CLS="__CLS__",GATE=__GATE__,ITEMS=__ITEMS__,KEY="d2review:"+CLS,SEEN="d2seen:"+CLS;
let st={};try{st=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){st={}}
let seen=new Set();try{seen=new Set(JSON.parse(localStorage.getItem(SEEN)||"[]"))}catch(e){}
const isNew=it=>seen.size>0&&!seen.has(it.key);
const def=it=>it.verdict==="reject"?0:1, val=it=>(it.key in st)?st[it.key]:def(it);
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}};
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function draw(){const f=document.getElementById("flt").value;
 document.getElementById("g").innerHTML=ITEMS.filter(it=>f==="all"||(f==="drop"?!val(it):f==="new"?isNew(it):it.verdict===f)).map(it=>
 `<div class="card${val(it)?"":" drop"}" data-k="${esc(it.key)}" title="${esc((it.why||[]).join(" · ")+" | "+(it.evidence||[]).join(", "))}">
 <span class="tag t-${it.verdict}">${it.verdict}${isNew(it)?" · MỚI":""}</span><button class="zoom" data-z="${esc(it.key)}">🔍</button>
 <img loading="lazy" src="data:image/jpeg;base64,${it.thumb}" alt=""><span class="state">${val(it)?"✔":"✘"}</span>
 <div class="m"><span class="k">${esc(it.key)}</span><br>${esc(it.choice==="target"?"VLM: đúng món":"VLM: "+it.choice)}${it.why&&it.why.length?" · "+esc(it.why.join(", ")):""}<br>${esc(it.site)} · ${esc(it.license||"")}</div></div>`).join("");
 const n=ITEMS.filter(val).length,c=document.getElementById("cnt");
 const nn=ITEMS.filter(isNew).length;c.textContent=`Giữ ${n}/${ITEMS.length} · cổng ≥ ${GATE}`+(nn?` · ${nn} ảnh MỚI chưa duyệt`:"");c.className="count "+(n>=GATE?"gate-ok":"gate-no");}
document.getElementById("g").addEventListener("click",e=>{const z=e.target.closest("[data-z]");
 if(z){const it=ITEMS.find(x=>x.key===z.dataset.z);document.getElementById("big").src="data:image/jpeg;base64,"+it.thumb;
  document.getElementById("modal").style.display="flex";return}
 const c=e.target.closest(".card");if(!c)return;const it=ITEMS.find(x=>x.key===c.dataset.k);st[it.key]=val(it)?0:1;save();draw();});
document.getElementById("modal").addEventListener("click",()=>document.getElementById("modal").style.display="none");
document.getElementById("flt").addEventListener("change",draw);
document.getElementById("rst").addEventListener("click",()=>{if(confirm("Xóa mọi thay đổi, về gợi ý VLM?")){st={};save();draw()}});
document.getElementById("exp").addEventListener("click",()=>{const who=document.getElementById("who").value.trim();
 if(!who){alert("Nhập tên người duyệt trước khi xuất");return}
 const out={cls:CLS,reviewer:who,exported_at:new Date().toISOString(),n_items:ITEMS.length,
  decisions:Object.fromEntries(ITEMS.map(it=>[it.key,val(it)])),changed:Object.keys(st).length};
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
 a.download=`review_${CLS}__${who.replace(/[^\\w-]+/g,"_")}.json`;a.click();
 ITEMS.forEach(it=>seen.add(it.key));try{localStorage.setItem(SEEN,JSON.stringify([...seen]))}catch(e){}draw();});
draw();
</script></body></html>"""


def page_of(r: dict[str, Any]) -> str:
    """nhóm nguồn: trang chứa ảnh (ảnh cùng một bài công thức thường là cùng một mẻ món)."""
    for x in (r.get('note') or '').split(';'):
        if x.startswith('page='):
            return x[5:]
    return r.get('src_url') or r['filename']


def tier(it: dict[str, Any]) -> str:
    """'soft' = VLM loại CHỈ vì chọn một món dễ nhầm (ảnh thật, không chữ lớn, chất lượng được): vòng 1 cho thấy VLM
    hay nhầm kiểu này (bánh giò bóc lá -> bánh chưng) nên vẫn cho người xem, xếp sau keep/check, mặc định Loại."""
    if it['verdict'] != 'reject':
        return it['verdict']
    why = it.get('why') or []
    if len(why) == 1 and why[0].startswith('VLM chọn:') and it.get('choice') not in ('other', 'not_food', 'invalid', ''):
        return 'soft'
    return 'reject'


def select_pool(items: list[dict[str, Any]], rows_by_key: dict[str, dict[str, Any]], cap: int, per_page: int
                ) -> list[dict[str, Any]]:
    """Nhóm cần người duyệt: ảnh VLM keep/check, rồi 'soft' (xem tier); tối đa per_page ảnh mỗi trang nguồn (đa dạng); lấy vòng tròn qua
    các trang (keep trước check), tất định theo tên; tối đa cap ảnh. Ảnh VLM reject không vào nhóm duyệt."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in sorted(items, key=lambda x: (ORDER.get(tier(x), 1), x['key'])):
        if tier(it) == 'reject':
            continue
        g = groups.setdefault(page_of(rows_by_key[it['key']]), [])
        if len(g) < per_page:
            g.append(it)
    pool: list[dict[str, Any]] = []
    for rank in range(per_page):
        for verdict in ('keep', 'check', 'soft'):
            for g in sorted(groups):
                if len(groups[g]) > rank and tier(groups[g][rank]) == verdict and len(pool) < cap:
                    pool.append(groups[g][rank])
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--d2', default=os.path.join(ROOT, 'grounding_data/vifood54/crawl_d2'))
    ap.add_argument('--screen', default='', help='mặc định <d2>/screen.jsonl')
    ap.add_argument('--cap', type=int, default=0, help='số ảnh tối đa mỗi món đưa vào trang duyệt (0 = tất cả)')
    ap.add_argument('--per-page', type=int, default=3, help='với --cap: tối đa ảnh mỗi trang nguồn')
    a = ap.parse_args()
    d2 = os.path.abspath(a.d2)
    with open(os.path.join(d2, 'manifest.jsonl'), encoding='utf-8') as f:
        rows = [json.loads(x) for x in f if x.strip()]
    scr: dict[str, dict[str, Any]] = {}
    sp = a.screen or os.path.join(d2, 'screen.jsonl')
    if os.path.exists(sp):
        with open(sp, encoding='utf-8') as f:
            scr = {(d := json.loads(x))['filename']: d for x in f if x.strip()}
    miss = sum(r['filename'] not in scr for r in rows)
    if miss:
        print(f'!! {miss}/{len(rows)} ảnh chưa có kết quả VLM -> hiện là "check"', flush=True)
    out_dir = os.path.join(d2, 'review')
    os.makedirs(out_dir, exist_ok=True)
    for cls in NOVEL:
        items = []
        for r in rows:
            if r['class_dir'] != cls:
                continue
            s = scr.get(r['filename'], {'verdict': 'check', 'why': ['chưa sàng lọc'], 'choice': '?', 'evidence': []})
            lic = next((x.split('=', 1)[1] for x in (r.get('note') or '').split(';') if x.startswith('license=')), '')
            items.append({'key': item_key(r['filename']), 'path': os.path.join(ROOT, r['filename']),
                          'verdict': s['verdict'], 'why': s.get('why', []), 'choice': s.get('choice', ''),
                          'evidence': s.get('evidence', []), 'site': r.get('site', ''), 'license': lic})
        n_all = len(items)
        if a.cap:
            by_key = {item_key(r['filename']): r for r in rows if r['class_dir'] == cls}
            items = select_pool(items, by_key, a.cap, a.per_page)
        items.sort(key=lambda x: (ORDER.get(x['verdict'], 1), x['key']))
        for it in items:
            it['thumb'] = thumb(it.pop('path'))
        d = DISHES[cls]
        page = (PAGE.replace('__TITLE__', f'{NOVEL[cls][0]} — {d.name}')
                .replace('__LOOK__', d.look).replace('__CONF__', '; '.join(f'{n} ({lk})' for n, lk in d.confusables))
                .replace('__CLS__', cls).replace('__GATE__', str(GATE))
                .replace('__ITEMS__', json.dumps(items, ensure_ascii=False).replace('</', '<\\/')))
        path = os.path.join(out_dir, f'review_{cls}.html')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(page)
        v = {k: sum(i['verdict'] == k for i in items) for k in ORDER}
        print(f'{cls:9s} duyệt {len(items):4d}/{n_all} ảnh · VLM {v} -> {path} ({os.path.getsize(path) / 2**20:.1f} MB)')


if __name__ == '__main__':
    main()
