#!/usr/bin/env python3
"""
vifood54_vlm.py
===============
Bước "nhìn ảnh trước" cho demo ViFood-54: Gemini liệt kê các món có trong ảnh (chọn trong 54 lớp của
taxonomy) và viết caption hình thái theo văn phong caption lúc train B3/B3b: số lượng + lượng từ + tên lớp +
vị trí (9 vùng) + đặc điểm nhìn thấy, không hương vị. Detector sau đó khoanh box cho từng tên món trong
caption (`vifood54_core.ground`, giống `eval_grounding.py`).

API key: biến môi trường GEMINI_API_KEY / GOOGLE_API_KEY, hoặc file `.env` / `.gemini_key` cạnh file
này (đã gitignore). Không có key mặc định trong mã, key không được in ra log.
Ảnh được gửi lên Google Gemini API; kết quả được nhớ theo ảnh + model. Câu người dùng sửa chỉ gửi phần chữ để dịch.
Cần google-genai >= 1.51 (thinking_level).
"""
import copy
import hashlib
import io
import json
import os
import re
import threading
import time

from PIL import Image

import vifood54_core as core

HERE = os.path.dirname(os.path.abspath(__file__))
# Model -> tên ngắn hiện trên giao diện. Hai model đầu chọn được trong Tùy chọn (đầu tiên = mặc định), còn lại chỉ để dự phòng.
MODELS = {'gemini-3.5-flash-lite': '3.5 Flash-Lite', 'gemini-helium': 'Helium', 'gemini-3.6-flash': '3.6 Flash',
          'gemini-flash-latest': 'Flash'}
CHOICES = list(MODELS)[:2]
TRANSLATOR = 'gemini-3.5-flash-lite'  # dịch câu người dùng sửa: việc ngắn, cần nhanh
_THINKING = {'gemini-helium': 'LOW'}  # mặc định của Helium là HIGH, dễ quá TIMEOUT_S; model khác giữ mặc định
TIMEOUT_S = int(os.environ.get('GEMINI_TIMEOUT_S', 20))  # mỗi model (bình thường 3–9 s; 503/504 thì đổi model sớm)
BUDGET_S = int(os.environ.get('GEMINI_BUDGET_S', 30))  # tổng mọi lần thử, quá thì bỏ (rơi về prompt 54 lớp)
_CACHE = {}
_CACHE_LOCK = threading.Lock()
_CACHE_LOADED = False
CACHE_VERSION = 3  # 3: khóa cache = ảnh + model (bản 2 chỉ theo ảnh)
MAX_CACHE_ENTRIES = 500
# Cache Gemini để trên ổ local (ổ mạng SMB hay treo); không có thư mục local thì về work_dirs/ của repo.
CACHE_PATH = os.environ.get('VIFOOD_VLM_CACHE') or os.path.join(
    core.LOCAL_ROOT if core.LOCAL_ROOT and os.path.isdir(core.LOCAL_ROOT) else os.path.join(core.ROOT, 'work_dirs'),
    'vlm_cache.json')
_TR_CACHE = {}  # (câu, ngôn ngữ đích) -> bản dịch, chỉ giữ trong phiên
_CACHE_FIELDS = ('dishes', 'other', 'other_open', 'caption', 'caption_en', 'description', 'model', 'ms', 'error')


def load_api_key():
    for k in ('GEMINI_API_KEY', 'GOOGLE_API_KEY'):
        if os.environ.get(k, '').strip():
            return os.environ[k].strip()
    for fn in ('.env', '.gemini_key'):
        p = os.path.join(HERE, fn)
        if not os.path.exists(p):
            continue
        with open(p, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith(('GEMINI_API_KEY=', 'GOOGLE_API_KEY=')):
                    return line.split('=', 1)[1].strip().strip('"\'')
                if line and '=' not in line and not line.startswith('#'):
                    return line
    return None


def _menu():
    lines = []
    for c in core.TAXONOMY:
        alias = f" (còn gọi: {', '.join(c['aliases'])})" if c['aliases'] else ''
        lines.append(f"- {c['name']} [EN: {core.PROMPT_EN[c['name']]}]{alias}: {c['visual']['definition']}")
    return '\n'.join(lines)


REGIONS = ['góc trên bên trái', 'phía trên', 'góc trên bên phải', 'bên trái', 'chính giữa', 'bên phải',
           'góc dưới bên trái', 'phía dưới', 'góc dưới bên phải']
# cùng thứ tự với REGIONS; đúng các cụm vị trí của caption tiếng Anh lúc train (scripts/vifood54/captions/builder_en.py)
REGIONS_EN = ['in the top left corner', 'at the top', 'in the top right corner', 'on the left', 'in the center',
              'on the right', 'in the bottom left corner', 'at the bottom', 'in the bottom right corner']
SCATTERED, SCATTERED_EN = 'rải rác trên bàn', 'across the table'

PROMPT = f"""Bạn nhận diện món ăn Việt Nam trong ảnh. Danh mục gồm 54 lớp (tên lớp [EN: tên tiếng Anh]: cách nhận biết bằng mắt):
{_menu()}

Nhìn kỹ ảnh rồi:
1. Liệt kê MỌI món thấy rõ, kể cả rau sống, rau luộc, chén nước chấm. "name" phải là đúng một tên lớp trong
   danh mục (viết y hệt, có dấu). Món không thuộc danh mục -> đưa vào "other" kèm tên tiếng Việt và tên tiếng Anh
   ngắn gọn mô tả đúng món (ví dụ {{"name_vi": "bún chả", "name_en": "grilled pork with rice noodles"}}).
   - "dishes" chỉ liệt kê đúng các món cũng được nhắc tới trong "caption" và "caption_en"; không đoán thêm món không tả.
   - Thành phần nằm chung trong một đĩa (như miếng sườn nướng, chả trứng, trứng ốp la trên đĩa cơm tấm) không tách
     riêng thành "heo quay" hay món khác.
   - Món ngoài 54 lớp (như thịt kho tàu, trứng hấp, trứng luộc, trứng ốp la, chả trứng...) bắt buộc đặt vào "other"
     kèm đủ cả "name_vi" và "name_en", KHÔNG đặt vào "dishes".
   - "count": số phần/đĩa/tô/chén/chiếc nhìn thấy. "position": vị trí theo người xem ảnh, chọn trong: {', '.join(REGIONS)}, "rải rác trên bàn".
2. Viết "caption" tiếng Việt mô tả ảnh cho mô hình khoanh vùng, mỗi món một câu ngắn, theo mẫu:
   "Ở bên trái có một tô phở, nước dùng trong, bánh phở trắng và thịt bò tái." /
   "Hai rổ rau sống nằm ở bên trái và bên phải, nhiều loại lá." /
   "Một chén đồ chấm nằm ở góc dưới bên trái, lát ớt đỏ nổi trên mặt."
   Quy tắc caption:
   - Gọi mỗi món bằng ĐÚNG tên lớp trong danh mục (không dùng tên gọi khác), kèm số lượng và lượng từ.
   - Vị trí dùng đúng các cụm ở trên. Đặc điểm chỉ là thứ nhìn thấy: màu, hình dạng, thành phần, cách bày.
   - Không nhắc tên lớp nào khác ngoài các món có trong ảnh. Không dùng từ "của".
   - Không dùng từ hương vị, mùi, cảm giác hay cảm xúc (thơm, ngon, đậm đà, cay, giòn, mềm, hấp dẫn...).
   - Tối đa 120 từ.
3. Viết "caption_en": bản tiếng Anh của caption (cùng các món, cùng thứ tự), theo mẫu:
   "In the center is a bowl of pho noodle soup, clear broth, white rice noodles and rare beef slices." /
   "Two baskets of fresh herbs and greens are on the left and on the right, many kinds of leaves." /
   "A small bowl of dipping sauce is in the bottom left corner, red chili slices floating on top."
   Quy tắc caption_en:
   - Gọi mỗi món bằng ĐÚNG tên tiếng Anh trong [EN: ...] của danh mục, viết thường, không đổi chữ nào,
     kèm số lượng và lượng từ (a bowl of, two plates of, a serving of, three pieces of...).
   - Vị trí chọn trong: {', '.join(REGIONS_EN)}, {SCATTERED_EN}.
   - Cùng quy tắc nội dung như caption tiếng Việt: chỉ thứ nhìn thấy, không hương vị, không nhắc món không có
     trong ảnh. Tối đa 120 từ.
   - Tên tiếng Anh của một lớp chỉ được dùng để gọi đúng món đó. Khi tả thành phần, không dùng tên tiếng Anh của lớp
     khác: tôm trên bánh khọt viết "small pink prawns" (không viết "shrimp"), thịt trong tô bún viết "beef slices"
     (không viết "sliced beef").
Trả về JSON thuần:
{{"dishes": [{{"name": "...", "count": 1, "position": "..."}}], "other": [{{"name_vi": "...", "name_en": "..."}}],
  "caption": "...", "caption_en": "...", "description": "một câu mô tả bữa ăn"}}"""

def _hash(pil):
    buf = io.BytesIO()
    pil.save(buf, format='PNG')
    return hashlib.sha1(buf.getvalue()).hexdigest()


def _build_exact_lookup():
    owners = {}
    for c in core.TAXONOMY:
        for a in c.get('aliases') or ():
            low = ' '.join(a.split()).strip().lower()
            if low:
                owners.setdefault(low, []).append(c['name'])
    lookup = {low: cs[0] for low, cs in owners.items() if len(cs) == 1}
    for c in core.TAXONOMY:
        en = ' '.join(core.PROMPT_EN.get(c['name'], '').split()).strip().lower()
        if en:
            lookup[en] = c['name']
    for c in core.TAXONOMY:
        lookup[c['name'].strip().lower()] = c['name']
    return lookup


_EXACT_LOOKUP = _build_exact_lookup()


def _exact_class(name):
    """Khớp đúng tên lớp (VI/EN) hoặc alias đơn nghĩa; tránh khớp chuỗi con kéo nhầm món `other`."""
    if not name:
        return None
    s = ' '.join(str(name).split()).strip()
    if s in core.BY_NAME:
        return s
    return _EXACT_LOOKUP.get(s.lower())


def _to_class(name):
    """Tên Gemini trả -> tên lớp (khớp đúng, rồi qua tên gọi khác/cụm con)."""
    cls = _exact_class(name)
    if cls is not None:
        return cls
    hits = core.parse_sentence(str(name or ''))
    return hits[0]['name'] if hits else None


def _ensure_cache_loaded_locked():
    global _CACHE_LOADED
    if _CACHE_LOADED:
        return
    _CACHE_LOADED = True
    if not os.path.isfile(CACHE_PATH):
        return
    try:
        with open(CACHE_PATH, encoding='utf-8') as f:
            payload = json.load(f)
        if not isinstance(payload, dict) or payload.get('version') not in (2, CACHE_VERSION):
            return
        entries = payload.get('entries')
        if not isinstance(entries, dict):
            return
        if payload['version'] == 2:
            entries = {f"{k}:{v.get('model')}": v for k, v in entries.items() if isinstance(v, dict)}
        for k, v in entries.items():
            if isinstance(k, str) and isinstance(v, dict) and k not in _CACHE:
                _CACHE[k] = {field: copy.deepcopy(v[field]) for field in _CACHE_FIELDS if field in v}
        while len(_CACHE) > MAX_CACHE_ENTRIES:
            _CACHE.pop(next(iter(_CACHE)))
    except Exception as e:
        print(f'[vifood54_vlm] bỏ qua cache hỏng ({type(e).__name__}): {e}', flush=True)


def _save_cache_locked():
    while len(_CACHE) > MAX_CACHE_ENTRIES:
        _CACHE.pop(next(iter(_CACHE)))
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        tmp = f'{CACHE_PATH}.{os.getpid()}.{threading.get_ident()}.tmp'
        payload = {
            'version': CACHE_VERSION,
            'entries': {k: {f: v.get(f) for f in _CACHE_FIELDS} for k, v in _CACHE.items()},
        }
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, CACHE_PATH)
    except Exception as e:
        print(f'[vifood54_vlm] không lưu được cache đĩa ({type(e).__name__}): {e}', flush=True)


def clear_cache(disk=False):
    """Xóa cache VLM trong RAM (và trên đĩa nếu disk=True)."""
    global _CACHE_LOADED
    with _CACHE_LOCK:
        _CACHE.clear()
        _TR_CACHE.clear()
        _CACHE_LOADED = False
        if disk and os.path.exists(CACHE_PATH):
            try:
                os.remove(CACHE_PATH)
            except OSError:
                pass


def _count(v):
    """count của Gemini -> số nguyên 1..20 (có lúc trả "2", "2 tô", 2.0 hoặc null)."""
    m = re.search(r'\d+', str(v if v is not None else ''))
    return max(1, min(20, int(m.group()))) if m else 1


def _parse_json(text):
    """JSON Gemini trả: đôi khi bọc ```json, có chữ thừa quanh object hoặc dấu phẩy thừa trước } / ] -> sửa rồi đọc,
    tránh bỏ cả câu trả lời và mất thêm một lượt gọi model khác."""
    t = re.sub(r'^```(json)?|```$', '', (text or '').strip()).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find('{'), t.rfind('}')
        if i >= 0 and j > i:
            t = t[i:j + 1]
        return json.loads(re.sub(r',\s*([}\]])', r'\1', t))


def _chain(model=None):
    """Thứ tự gọi: model được chọn trước, rồi tới các model còn lại."""
    first = model if model in MODELS else CHOICES[0]
    return [first] + [m for m in MODELS if m != first]


def _cached(key):
    """Kết quả đã lưu của cặp ảnh + model (hoặc None)."""
    with _CACHE_LOCK:
        _ensure_cache_loaded_locked()
        if key not in _CACHE:
            return None
        _CACHE[key] = _CACHE.pop(key)  # cập nhật LRU
        return dict(copy.deepcopy(_CACHE[key]), cached=True)


def _ask(contents, chain):
    """Hỏi lần lượt từng model tới khi nhận được một object JSON. -> (object, model, None) hoặc (None, None, lỗi)."""
    api_key = load_api_key()
    if not api_key:
        return None, None, 'Chưa có API key Gemini (đặt GEMINI_API_KEY hoặc file .gemini_key).'
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000))
    t0, last = time.time(), ''
    for m in chain + chain[:1]:  # hết lượt thì thử lại model đầu sau 3 s (503 thường thoáng qua)
        if last and time.time() - t0 > BUDGET_S:
            break
        if last and m == chain[0]:
            time.sleep(3)
        try:
            # Không gửi temperature/top_p/top_k: Gemini 3.5 Flash-Lite trở đi đã bỏ các tham số này (tài liệu API Gemini).
            think = {'thinking_config': types.ThinkingConfig(thinking_level=_THINKING[m])} if m in _THINKING else {}
            res = client.models.generate_content(
                model=m, contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type='application/json', **think,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)))
            data = _parse_json(res.text)
            if isinstance(data, list) and data and isinstance(data[0], dict):  # đôi khi Gemini bọc kết quả trong mảng
                data = data[0]
            if not isinstance(data, dict):
                raise ValueError('JSON Gemini trả về không phải object')
            return data, m, None
        except Exception as e:  # thử model tiếp theo
            code = re.search(r'\b(4\d\d|5\d\d)\b', str(e))
            last = f"{m}: {code.group(1) + ' ' if code else ''}{type(e).__name__}"
            print(f'[vifood54_vlm] {last}: {str(e)[:100]}', flush=True)
    return None, None, f'Gọi Gemini thất bại ({last}; 503 = Google quá tải, 429 = hết quota).'


def _open_names(rows):
    """Mục 'other' Gemini trả -> list (tên Việt, tên Anh); chấp nhận chuỗi (bản cũ) hoặc {name_vi, name_en}."""
    out = []
    for o in rows or []:
        vi = (o.get('name_vi') or o.get('name') or '').strip() if isinstance(o, dict) else str(o).strip()
        en = (o.get('name_en') or '').strip() if isinstance(o, dict) else ''
        out.append((vi, en))
    return out


def describe(img_rgb, model=None):
    """model: tên trong MODELS (mặc định CHOICES[0]); model đó lỗi thì tự sang model khác, 'model' trong kết quả là model
    đã trả lời. -> dict(dishes=[{'name','count','position','raw'}], other=[str], other_open=[{'name_vi','name_en'}],
    caption, caption_en, description, model, ms, cached, error)."""
    t0 = time.time()
    pil = Image.fromarray(img_rgb).convert('RGB')
    pil.thumbnail((1280, 1280))
    key, chain = _hash(pil), _chain(model)
    out = _cached(f'{key}:{chain[0]}')
    if out:
        return out
    data, m, error = _ask([pil, PROMPT], chain)
    if error:  # mất mạng / hết quota: dùng kết quả đã lưu của model khác nếu có
        return next((c for c in (_cached(f'{key}:{x}') for x in chain[1:]) if c), None) or dict(
            dishes=[], other=[], other_open=[], caption='', caption_en='', description='', model=None,
            ms=(time.time() - t0) * 1000, cached=False, error=error)
    dishes, other, other_open = {}, [], []
    for d in data.get('dishes') or []:
        raw = str(d.get('name', '') if isinstance(d, dict) else d).strip()
        cls = _to_class(raw)
        if cls is None:
            if raw and raw not in other:
                other.append(raw)
                other_open.append({'name_vi': raw, 'name_en': ''})
            continue
        cnt = _count(d.get('count')) if isinstance(d, dict) else 1
        if cls in dishes:
            dishes[cls]['count'] += cnt
        else:
            dishes[cls] = {'name': cls, 'count': cnt, 'raw': raw,
                           'position': str(d.get('position') or '').strip() if isinstance(d, dict) else ''}
    for vi, en in _open_names(data.get('other')):  # món ngoài 54 lớp
        cls = _exact_class(vi) or _exact_class(en)
        if cls is not None:
            if cls not in dishes:
                dishes[cls] = {'name': cls, 'count': 1, 'raw': vi or en, 'position': ''}
            continue
        if vi and vi not in other:
            other.append(vi)
            other_open.append({'name_vi': vi, 'name_en': en})
    out = dict(dishes=list(dishes.values()), other=other, other_open=other_open, caption=str(data.get('caption') or '').strip(),
               caption_en=str(data.get('caption_en') or '').strip(),
               description=str(data.get('description') or ''),
               model=m, ms=(time.time() - t0) * 1000, cached=False, error=None)
    with _CACHE_LOCK:
        _ensure_cache_loaded_locked()
        _CACHE[f'{key}:{m}'] = {f: copy.deepcopy(out[f]) for f in _CACHE_FIELDS}
        _save_cache_locked()
    return out


def _translate_prompt(text, to, known):
    if to == 'vi':  # không kèm tên gọi khác: Gemini hay chép cả phần trong ngoặc vào bản dịch
        names = '\n'.join(f'- {en} = {n}' for n, en in core.PROMPT_EN.items())
    else:
        names = '\n'.join(f"- {n}{' (' + ', '.join(core.BY_NAME[n]['aliases']) + ')' if core.BY_NAME[n]['aliases'] else ''} = {en}"
                          for n, en in core.PROMPT_EN.items())
    places = '; '.join(f'{v} = {e}' for v, e in zip(REGIONS + [SCATTERED], REGIONS_EN + [SCATTERED_EN]))
    named = '; '.join(f"{o['name_vi']} = {o['name_en']}" for o in known) or 'không có'
    sample = ('"A small bowl of pickled eggplants is in the bottom right corner, small round light brown fruits."' if to == 'en'
              else '"Ở góc dưới bên phải có một chén cà pháo, quả tròn nhỏ màu nâu nhạt."')
    return f"""Dịch đoạn mô tả bữa ăn dưới đây sang {'tiếng Anh' if to == 'en' else 'tiếng Việt'}. Chỉ dịch, không thêm, bớt hay sửa món.
Danh mục 54 món ({'tên Việt = tên Anh' if to == 'en' else 'tên Anh = tên Việt'}). Khi gọi món, dùng ĐÚNG tên {'tiếng Anh' if to == 'en' else 'tiếng Việt'} trong danh mục:
{names}
Món ngoài danh mục đã có tên: {named}. Món ngoài danh mục khác: tự đặt tên ngắn, tên Anh tả đúng thứ nhìn thấy
(ví dụ cà pháo = pickled eggplants), không gán sang món trong danh mục.
Vị trí: {places}.
Mỗi món một câu, giữ thứ tự, số lượng, vị trí, màu sắc. Gọi món luôn kèm số lượng và lượng từ {'("a bowl of ...", "two plates of ...")' if to == 'en' else '("một tô ...", "hai đĩa ...")'}. Câu mẫu: {sample}
Khi tả thành phần, không dùng tên món trong danh mục (tôm trong canh viết "prawns", không viết "shrimp").

Đoạn cần dịch:
{text}

Trả về JSON thuần: {{"text": "bản dịch", "other": [{{"name_vi": "...", "name_en": "..."}}]}}
"other" gồm MỌI món trong đoạn không thuộc danh mục, không gồm thành phần của món."""


def _names_to_vi(text, opens):
    """Bản dịch tiếng Việt còn sót tên món tiếng Anh ('một tô clear vegetable soup') -> đổi sang tên Việt."""
    for h in reversed(core.parse_sentence_en(text)):
        a, b = h['span']
        text = text[:a] + (h['name'][:1].upper() + h['name'][1:] if text[a].isupper() else h['name']) + text[b:]
    for o in opens:
        if o['name_vi'].lower() != o['name_en'].lower():
            text = re.sub(rf"(?<!\w){re.escape(o['name_en'])}(?!\w)", lambda _, vi=o['name_vi']: vi, text, flags=re.IGNORECASE)
    return text


_MANY_EN = r'two|three|four|five|six|seven|eight|nine|ten|several|many|some'


def _add_measure(text):
    """Thêm lượng từ cho tên món đứng trơ trong câu tiếng Anh: 'a clear vegetable soup' -> 'a bowl of clear vegetable soup'.
    Caption lúc train luôn có lượng từ; thiếu nó điểm của detector tụt hẳn (đo trên một mâm cơm: canh 0,86 -> 0,14)."""
    for h in reversed(core.parse_sentence_en(text)):
        a, b = h['span']
        kind = core.Nutrition.kind(h['name'])
        unit = {'bowl': 'bowl', 'dip': 'small bowl'}.get(kind, 'serving')
        m = re.search(rf'(?:\b(an?|one|the|{_MANY_EN})\s+|(^|[.!?]\s+))$', text[:a], re.IGNORECASE)
        if not m:
            continue
        word = m.group(1) or 'A'
        many = re.fullmatch(_MANY_EN, word, re.IGNORECASE)
        word = word if many else ('A' if word[0].isupper() else 'a')
        text = f"{text[:m.start()]}{m.group(2) or ''}{word} {unit}{'s' if many else ''} of {text[a].lower()}{text[a + 1:b]}{text[b:]}"
    return text


def translate(text, to, known=()):
    """Dịch câu người dùng vừa sửa sang ngôn ngữ kia (chỉ gửi chữ, không gửi ảnh). to: 'en' | 'vi'; known: món ngoài 54 lớp
    đã có tên hai thứ tiếng. -> dict(text, other_open=[{'name_vi','name_en'}], error)."""
    key = (text, to)
    if key in _TR_CACHE:
        return copy.deepcopy(_TR_CACHE[key])
    data, _, error = _ask([_translate_prompt(text, to, [o for o in known if o.get('name_vi') and o.get('name_en')])],
                          _chain(TRANSLATOR))
    done = ' '.join(str((data or {}).get('text') or '').split())
    if to == 'vi':
        extra = [{'name_vi': vi, 'name_en': en} for vi, en in _open_names((data or {}).get('other'))]
        done = _names_to_vi(done, [o for o in [*known, *extra] if o.get('name_vi') and o.get('name_en')])
    else:
        done = _add_measure(done)
    if not error and (not done or (to == 'en') != core.is_english_text(done)):
        error = 'Gemini trả bản dịch không dùng được.'
    if error:
        return dict(text='', other_open=[], error=error)
    out = dict(text=done, error=None, other_open=[
        {'name_vi': vi, 'name_en': en} for vi, en in _open_names(data.get('other'))
        if vi and en and not _exact_class(vi) and not _exact_class(en)])
    _TR_CACHE[key] = copy.deepcopy(out)
    return out


# ───────────────────────────── caption -> prompt grounding ─────────────────────────────

MAX_TOKENS = 250  # 256 token BERT trừ [CLS]/[SEP]; dài hơn thì điểm ra NaN
_TOKENIZER = None
_LINTER = None
_LINTER_EN = None
_LINT_LOCK = threading.Lock()


def _init_linters():
    global _TOKENIZER, _LINTER, _LINTER_EN
    if _LINTER is not None and _LINTER_EN is not None:
        return
    with _LINT_LOCK:
        if _LINTER is not None and _LINTER_EN is not None:
            return
        import sys
        from transformers import AutoTokenizer
        cap_dir = os.path.join(core.ROOT, 'scripts/vifood54/captions')
        if cap_dir not in sys.path:
            sys.path.insert(0, cap_dir)
        from lint import CaptionLinter, TASTE_ALLOW_EN, TASTE_WORDS_EN
        if _TOKENIZER is None:
            _TOKENIZER = AutoTokenizer.from_pretrained(core.local_path(os.path.join(core.ROOT, 'huggingface/bert-base-uncased')))
        if _LINTER is None:
            _LINTER = CaptionLinter(_TOKENIZER, core.CLASS_NAMES, max_tokens=MAX_TOKENS)
        if _LINTER_EN is None:
            _LINTER_EN = CaptionLinter(
                _TOKENIZER, [core.PROMPT_EN[c] for c in core.CLASS_NAMES],
                max_tokens=MAX_TOKENS, taste_words=TASTE_WORDS_EN, taste_allow=TASTE_ALLOW_EN,
            )


def _linter():
    _init_linters()
    return _LINTER


def _linter_en():
    _init_linters()
    return _LINTER_EN


def _spans(text):
    return [(e['span'][0], e['span'][1], e['surface']) for e in core.parse_sentence(text)]


def _spans_en(text):
    return [(e['span'][0], e['span'][1], e['surface']) for e in core.parse_sentence_en(text)]


def _split_sents(caption):
    raw = [x.strip() for x in re.split(r'(?<=[.!?])\s+', ' '.join((caption or '').split())) if x.strip()]
    return [x if x[-1] in '.!?' else x + '.' for x in raw]


def _truncate_sentences(sents, extra_sents, n_tokens):
    trimmed = False
    while len(sents) + len(extra_sents) > 1 and n_tokens(' '.join(sents + extra_sents)) > MAX_TOKENS:
        if sents:
            sents.pop()
        else:
            extra_sents.pop()
        trimmed = True
    joined = ' '.join(sents + extra_sents).strip()
    if joined and n_tokens(joined) > MAX_TOKENS:
        words = joined.split()
        while len(words) > 1 and n_tokens(' '.join(words)) > MAX_TOKENS:
            words.pop()
        joined = ' '.join(words).rstrip(',;:') + '.'
        trimmed = True
    return joined, trimmed


def _catch_all(name):
    """Lớp gom chung (món ăn khác, món tráng miệng): không tự thêm câu khi caption không nhắc, vì câu kiểu
    'five servings of other dish' làm detector khoanh cả mâm và cộng trùng dinh dưỡng."""
    return core.BY_NAME.get(name, {}).get('group') == 'catch_all'


def prepare_caption(caption, dishes=()):
    """Caption Gemini -> caption đưa vào detector: thêm câu cho món Gemini liệt kê mà caption không nhắc,
    bỏ bớt câu cuối nếu quá MAX_TOKENS. -> (caption, cảnh báo lint)."""
    lint = _linter()
    sents = [x for x in _split_sents(caption) if core.parse_sentence(x) or not lint.check(x, [])]
    named = {e['name'] for e in core.parse_sentence(' '.join(sents))}
    extra_sents, warnings = [], []
    for d in dishes:
        if d['name'] not in named and not _catch_all(d['name']):
            where = f" ở {d['position']}" if d.get('position') and d['position'] in REGIONS else ''
            extra_sents.append(f"Có {d['count']} phần {d['name']}{where}.")
            warnings.append(f'caption thiếu {d["name"]}: đã thêm câu')
    text, trimmed = _truncate_sentences(sents, extra_sents, lint.n_tokens)
    if trimmed:
        warnings.append('caption quá dài: đã bỏ bớt câu cuối')
    warnings.extend(w for w in lint.check(text, _spans(text)) if not w.startswith('span lệch'))
    return text, list(dict.fromkeys(warnings))


_COUNT_EN = {2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten'}


def prepare_caption_en(caption, dishes=()):
    """caption_en của Gemini -> caption đưa nguyên vào mô hình *-EN: thêm câu cho món Gemini liệt kê mà caption không
    nhắc (theo văn phong caption tiếng Anh lúc train), bỏ bớt câu cuối nếu quá MAX_TOKENS. -> (caption, cảnh báo)."""
    lint = _linter_en()
    sents = [
        x for x in _split_sents(caption)
        if core.parse_sentence_en(x) or not any(w.startswith('từ không nhìn thấy được') for w in lint.check(x, []))
    ]
    named = {e['name'] for e in core.parse_sentence_en(' '.join(sents))}
    warnings, extra_sents = [], []
    for d in dishes:
        if d['name'] in named or _catch_all(d['name']):
            continue
        n, en = int(d.get('count') or 1), core.PROMPT_EN[d['name']]
        pos = d.get('position') or ''
        where = REGIONS_EN[REGIONS.index(pos)] if pos in REGIONS else (SCATTERED_EN if pos == SCATTERED else '')
        qty = 'A serving of' if n == 1 else f"{_COUNT_EN.get(n, str(n)).capitalize()} servings of"
        verb = 'is' if n == 1 else 'are'
        extra_sents.append(f"{qty} {en} {verb} {where}." if where else f"There {verb} {qty.lower()} {en}.")
        warnings.append(f'caption tiếng Anh thiếu {d["name"]}: đã thêm câu')
    text, trimmed = _truncate_sentences(sents, extra_sents, lint.n_tokens)
    if trimmed:
        warnings.append('caption quá dài: đã bỏ bớt câu cuối')
    warnings.extend(w for w in lint.check(text, _spans_en(text)) if not w.startswith('span lệch'))
    return text, list(dict.fromkeys(warnings))


def keep_counts(items, dishes):
    """Giữ tối đa `count` box mỗi món (theo điểm), count lấy từ Gemini; món không có count giữ nguyên.
    Box bị cắt được nhớ ở 'alt' của box cùng tên, để core.settle_open() dùng khi box được giữ hóa ra là món khác."""
    cap = {d['name']: d['count'] for d in dishes}
    out, used, cut = [], {}, {}
    for it in sorted(items, key=lambda x: -x['score']):
        n = used.get(it['name'], 0)
        if it['name'] in cap and n >= cap[it['name']]:
            cut.setdefault(it['name'], []).append(it)
            continue
        used[it['name']] = n + 1
        out.append(it)
    return [dict(it, alt=cut[it['name']]) if it['name'] in cut else it for it in out]


if __name__ == '__main__':
    import sys
    import numpy as np
    r = describe(np.array(Image.open(sys.argv[1]).convert('RGB')))
    print(json.dumps(r, ensure_ascii=False, indent=2))
    print(prepare_caption(r['caption'], r['dishes']))
