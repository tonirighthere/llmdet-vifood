#!/usr/bin/env python3
"""
scripts/vifood54/captions/caption_v2.py
=======================================
Caption ảnh v2 cho loss LLM (B5b, OV-W): dài và riêng theo ảnh hơn bản template (~40 từ), ít ảo giác hơn bản VLM tự do.

Nguyên tắc (ánh xạ paper LLMDet, mục 3 + Table 7):
  - VLM KHÔNG đặt tên món, KHÔNG nói vị trí / số lượng: ba thứ này lấy từ nhãn (box GT).
  - VLM chỉ trả lời câu hỏi hẹp trên CROP từng món (dụng cụ, màu, thành phần lộ ra, cách bày) và trên ảnh gốc (bối cảnh).
  - Mỗi chi tiết phải qua lượt kiểm chứng có/không (nên dùng model KHÁC lượt mô tả) trước khi vào caption.
  - Caption train là tiếng Anh; bản tiếng Việt dịch TỪNG CÂU 1:1 chỉ để người duyệt đọc. Duyệt bản Việt = duyệt bản Anh.

Các bước (mỗi bước chạy lại được giữa chừng; 1, 2, 3b, 4 cần GPU, 3 chỉ CPU). Mỗi lần chạy nằm trong
captions_v2/<run>/ (--run), để so nhiều model trên cùng ảnh:
  1) describe   VLM mô tả từng món + bối cảnh           -> <run>/describe.jsonl
  2) verify     VLM (model khác) xác nhận từng chi tiết  -> <run>/verify.jsonl
  3) compose    ghép đoạn văn EN theo mẫu, lọc, gắn cờ  -> <run>/composed.jsonl
  3b) rewrite   Gemma (chỉ văn bản) viết lại thành đoạn tự nhiên, kiểm không thêm chi tiết -> <run>/composed.jsonl
  4) translate  dịch từng câu sang tiếng Việt            -> <run>/translated.jsonl
  5) compare    so nhiều run trên cùng ảnh               -> captions_v2/COMPARE.md + compare_scores.csv
  6) publish    chép run được chọn sang annotations_en/vlm_captions.jsonl
  rồi: VIFOOD_LANG=en review_captions.py  ->  VIFOOD_LANG=en vlm_captions.py attach --suffix _lmm_v2

Gọi model (--backend):
  vllm (mặc định)  máy chủ vLLM chạy riêng (`vllm serve`, API kiểu OpenAI); --workers yêu cầu song song, vLLM tự gom lô.
                   Xem scripts/vifood54/captions/vast/RUNBOOK.md.
  hf               transformers trên GPU máy này, tuần tự (dự phòng khi vLLM chưa hỗ trợ model).

    C=scripts/vifood54/captions/caption_v2.py
    python $C describe  --run q32 --url http://localhost:8000 --limit 50 --workers 32
    python $C verify    --run q32 --url http://localhost:8001 --workers 32
    python $C compose   --run q32 && python $C stats --run q32
    python $C translate --run q32 --url http://localhost:8001 --workers 32
    python $C compare   --runs q8,q32,q72
    python $C publish   --run q32
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Iterator, Optional

os.environ['VIFOOD_LANG'] = 'en'  # caption v2 chỉ có bản tiếng Anh (annotations_en/)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
from builder_en import COUNT_WORDS, SIZE_EN, _article, _cap, location_en  # noqa: E402
from en_names import CONTAINER_EN  # noqa: E402
from layout import group_instances  # noqa: E402
from vlm_captions import ANN, RAW, CaptionFilter, load_taxonomy, read_jsonl  # noqa: E402

OUT_DIR = os.path.join(ROOT, 'grounding_data/vifood54/captions_v2')
# đường dẫn của run hiện tại; set_run() gán lại khi có --run
DESCRIBE = VERIFY = COMPOSED = TRANSLATED = ''


def set_run(run: str) -> None:
    global DESCRIBE, VERIFY, COMPOSED, TRANSLATED
    d = os.path.join(OUT_DIR, run)
    DESCRIBE, VERIFY, COMPOSED, TRANSLATED = (os.path.join(d, f) for f in (
        'describe.jsonl', 'verify.jsonl', 'composed.jsonl', 'translated.jsonl'))


set_run('default')
MAX_SIDE_CROP, MAX_SIDE_SCENE = 768, 1280  # cạnh dài tối đa (px) ảnh gửi VLM: giới hạn số token ảnh -> lô lớn hơn
CONTAINERS = sorted({u[0] for u in CONTAINER_EN.values()} | {'banana leaf'})  # plate, bowl, small bowl, basket...
MAX_PHRASE_WORDS = 8

# v3 (sau audit 150 ảnh, captions_v2/run1_v2prompt/AUDIT.md): LLaVA chép ví dụ của prompt vào ảnh không có
# (đũa gỗ, ly nước, "blurred restaurant interior" bị Gemma bác 76-84%, kiểm tay xác nhận bác đúng) -> ví dụ món lấy từ
# đồ ăn KHÔNG có trong ViFood (chép thì luật bỏ), prompt cảnh không có ví dụ. Thêm trường hình thức (dấu nướng, bóng,
# cách cắt) và topping để caption giàu hơn; vẫn cấm vị/mùi/cảm giác khi ăn (không thấy được trên ảnh).
DISH_PROMPT = """This crop shows a Vietnamese dish labeled "{name}" ({definition}).
Describe only what you can SEE in this crop. Use short lowercase English phrases of 2-6 words, one item per string.
Do not name the dish. Do not mention taste, smell, temperature or mouthfeel. Do not guess hidden ingredients.
The examples below are about other foods: they only show the format, never copy them.
Return JSON only:
{{"container": "one of: {containers}, none, unclear",
  "colors": ["up to 3, each a color word plus the food part it describes (never a color alone), e.g. 'orange cheese sauce'"],
  "components": ["up to 6 visible ingredients or pieces, each with its color, cut or size, e.g. 'thin slices of salami'"],
  "appearance": ["up to 3 visible signs of cooking, shape or surface, e.g. 'charred edges on the crust'"],
  "toppings": ["up to 3 things sprinkled or placed on top, e.g. 'grated parmesan cheese'"],
  "arrangement": "how the pieces are placed, 3-8 words, e.g. 'stacked in a tall pile', or ''"}}"""

SCENE_PROMPT = """This photo shows a Vietnamese meal. Ignore the food itself.
Describe only setting details you can clearly SEE, and leave a field empty when it is not visible.
Use short lowercase English phrases of 2-6 words. Do not name any dish. Do not guess.
Return JSON only:
{{"surface": "material and color of the table, tray or cloth under the dishes, or ''",
  "utensils": ["eating utensils that are actually visible, or nothing"],
  "other_objects": ["non-food objects that are actually visible, or nothing"],
  "background": "what is visible behind the dishes, or ''"}}"""

# Kiểm chứng v3: hỏi TỪNG cụm, lấy P(yes) từ logit token đầu (không sinh JSON). Đo trên 47 cụm món gán nhãn tay
# (sessions/2026-11-16_caption_v3.md): gộp JSON yes/no acc 0.81 / recall 0.73; từng cụm + tên món, ngưỡng 0.3: acc 0.85 /
# recall 0.88 / precision 0.85 (gộp JSON bác nhầm 'fried tofu', 'meat', 'sliced sausage' thấy rõ). Cảnh không đưa tên món.
VERIFY_DISH = 'The image shows the Vietnamese dish "{name}". Is this visible in the image (fully or partly): "{p}"? Answer yes or no.'
VERIFY_SCENE = 'Is this visible in the image: "{p}"? Answer yes or no.'
DISH_THR, SCENE_THR = 0.3, 0.5

# Ví dụ trong prompt: LLaVA hay chép nguyên văn -> bỏ bằng luật (cả ví dụ của prompt v2 cũ).
DISH_EXAMPLES = {'clear brown broth', 'sliced green onions', 'halved boiled egg', 'cut into thick slices',
                 'orange cheese sauce', 'thin slices of salami', 'charred edges on the crust', 'grated parmesan cheese',
                 'stacked in a tall pile'}
SCENE_EXAMPLES = {'dark wooden table', 'wooden chopsticks', 'metal spoon', 'glass of water', 'paper napkins',
                  'blurred restaurant interior'}
COLOR_WORDS = {'red', 'green', 'white', 'brown', 'yellow', 'orange', 'black', 'blue', 'pink', 'purple', 'golden', 'beige',
               'cream', 'gray', 'grey', 'tan', 'dark', 'light', 'pale', 'bright', 'deep', 'and', 'with', 'or', 'colored',
               'reddish', 'greenish', 'yellowish', 'brownish', 'whitish', 'translucent', 'clear', 'silver', 'gold',
               'amber', 'olive', 'crimson', 'maroon', 'multicolored'}


# Đồ đựng nằm lẫn vào màu/thành phần ('white bowl' 300 lần ở nửa đầu): đồ đựng đã có ở câu giới thiệu món -> bỏ.
CONTAINER_WORDS = {'bowl', 'bowls', 'plate', 'plates', 'tray', 'trays', 'basket', 'baskets', 'pot', 'pots', 'cup',
                   'cups', 'platter', 'platters', 'dish', 'dishes', 'pan', 'glass', 'rim', 'rims', 'lid'}
VAGUE_NOUNS = {'food', 'foods', 'item', 'items', 'thing', 'things', 'stuff', 'object', 'objects', 'ingredients'}
PREPOSITIONS = {'in', 'on', 'with', 'of', 'into', 'onto', 'at', 'to', 'and', 'or'}
# chạy thử v3: 'fresh and vibrant', 'boiling', 'neatly arranged' (đánh giá, không phải thứ thấy được), 'red tablecloth' làm
# thành phần của rổ rau (đồ bày bàn lẫn vào món), cách bày 'mixed together' / 'randomly placed ingredients in pot'
JUDGE_WORDS = {'fresh', 'vibrant', 'colorful', 'colourful', 'appealing', 'attractive', 'neat', 'neatly', 'nicely',
               'beautifully', 'boiling', 'bubbling', 'steaming', 'steamy', 'hot', 'raw', 'randomly', 'various', 'assorted'}
SCENE_WORDS = {'table', 'tablecloth', 'napkin', 'napkins', 'chopsticks', 'spoon', 'spoons', 'fork', 'hand', 'hands',
               'cloth', 'mat', 'background', 'wall'}
VAGUE_ARR = {'mixed', 'arranged', 'placed', 'served', 'presented', 'combined', 'put'}


def rule_keep(key: str, phrase: str) -> bool:
    """Luật CPU áp TRƯỚC kiểm chứng: bỏ cụm chép ví dụ của prompt món, màu không gắn với bộ phận nào ('green',
    'blue and white'), thành phần chỉ là tên màu, đồ đựng lẫn vào màu/thành phần; cách bày một từ không phải
    phân từ ('mound') hoặc vô nghĩa ('arranged'), cụm cụt ở giới từ ('mixed in')."""
    words = phrase.split()
    parts = re.split(r'[\s,/-]+', phrase)  # 'reddish-brown', 'green, brown' cũng là màu trơ trọi
    if phrase in DISH_EXAMPLES:
        return False
    food = ('colors', 'components', 'appearance', 'toppings')
    if key in food and all(w in COLOR_WORDS for w in parts if w):
        return False
    if key in food and CONTAINER_WORDS & set(words):
        return False
    if key in food + ('arrangement',) and (JUDGE_WORDS | SCENE_WORDS) & set(parts):
        return False
    if key in food and parts[-1] in VAGUE_NOUNS:  # 'green food', 'small round items'
        return False
    if key == 'other_objects' and (CONTAINER_WORDS - {'glass', 'cup', 'cups'}) & set(parts):
        return False  # 'bowl with soup', 'plate with greens': là món khác trên bàn, không phải đồ vật
    if key == 'appearance' and len(words) < 2:  # 'grilled', 'steamed': cách nấu suy ra, không phải thứ nhìn thấy
        return False
    if key == 'arrangement':
        if not words or words[-1] in PREPOSITIONS or words[0] in VAGUE_ARR:
            return False
        if not (words[0].endswith('ed') or words[0] in ('cut', 'spread', 'laid', 'split', 'set')):
            return False  # phải mở đầu bằng phân từ để ghép 'It is ...' đúng ngữ pháp
        if len(words) == 1 and (not phrase.endswith('ed') or phrase == 'arranged'):
            return False
    return True


def ruled(items: Any, key: str) -> list[str]:
    xs = items if isinstance(items, list) else ([items] if items else [])
    return list(dict.fromkeys(x for x in xs if rule_keep(key, x)))  # bỏ trùng ('brown liquid and brown liquid')


TRANSLATE_PROMPT = """Translate each numbered English sentence into natural Vietnamese. Translate faithfully, add nothing.
Keep every placeholder like [[3]] exactly as it is. Return a JSON list of {n} strings in the same order, nothing else.
{items}"""


# ───────────────────────────── tiện ích ─────────────────────────────

_WRITE_LOCK = threading.Lock()


def append_jsonl(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _WRITE_LOCK, open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def done_files(path: str) -> set[str]:
    return {r['filename'] for r in read_jsonl(path)} if os.path.exists(path) else set()


def parse_json(text: str) -> Optional[Any]:
    m = re.search(r'[\[{].*[\]}]', text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


def shrink(img, max_side: int):
    """Thu nhỏ (giữ tỉ lệ) để cạnh dài <= max_side; không phóng to."""
    if max(img.size) <= max_side:
        return img
    img = img.copy()
    img.thumbnail((max_side, max_side))
    return img


def crop_box(img, box: list[float], margin: float = 0.15):
    x1, y1, x2, y2 = box
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    return shrink(img.crop((max(0, x1 - mw), max(0, y1 - mh), min(img.width, x2 + mw), min(img.height, y2 + mh))),
                  MAX_SIDE_CROP)


def largest_boxes(row: dict) -> dict[int, list[float]]:
    """class id -> box lớn nhất của lớp đó trong ảnh (crop đại diện, như vlm_attrs.py)."""
    best: dict[int, tuple[float, list[float]]] = {}
    for inst in row['detection']['instances']:
        b = inst['bbox']
        area = (b[2] - b[0]) * (b[3] - b[1])
        if inst['label'] not in best or area > best[inst['label']][0]:
            best[inst['label']] = (area, b)
    return {k: v[1] for k, v in best.items()}


NONE_WORDS = {'none', 'unclear', 'n/a', 'nothing', 'nothing visible', 'none visible', 'not visible', 'no background',
              'not applicable', 'empty'}
TRAILING_CONTAINER = re.compile(r'\s+(?:in|on|inside) (?:a |an |the )?(?:small |large |white |blue )?'
                                r'(?:bowl|plate|tray|basket|cup|dish|pot|platter|glass)s?$')


class PhraseCleaner:
    """Chuẩn hóa + loại cụm VLM trả về: quá dài, có tên món, từ hương vị, từ suy đoán."""

    def __init__(self, classes: list[dict]):
        self.filt = CaptionFilter(classes)

    def clean(self, phrase: Any) -> Optional[str]:
        if not isinstance(phrase, str):
            return None
        p = re.sub(r'\s+', ' ', phrase.strip().lower().strip('.,;:!"\''))
        p = TRAILING_CONTAINER.sub('', p)  # 'red sauce in a bowl' -> 'red sauce' (đồ đựng đã ở câu giới thiệu món)
        if not p or p in NONE_WORDS or not re.fullmatch(r"[a-z][a-z0-9 ,'\-]*", p):
            return None
        if len(p.split()) > MAX_PHRASE_WORDS or self.filt.dishes_in(p):
            return None
        if self.filt.spec_re.search(p) or self.filt.taste_re.search(self.filt.allow_re.sub(' ', p)):
            return None
        return p

    def clean_list(self, items: Any, k: int) -> list[str]:
        """Không có ví dụ trong prompt, LLaVA hay gộp nhiều cụm vào một chuỗi ('noodles, red sauce') -> tách theo dấu phẩy."""
        out: list[str] = []
        xs = [y for x in (items if isinstance(items, list) else [items]) if isinstance(x, str) for y in re.split(r'[,;]', x)]
        for x in xs:
            c = self.clean(x)
            if c and c not in out:
                out.append(c)
        return out[:k]


class OpenAIVLM:
    """Gọi máy chủ vLLM (`vllm serve`, API /v1/chat/completions kiểu OpenAI). An toàn khi gọi từ nhiều luồng:
    mỗi luồng gửi một yêu cầu, vLLM tự gom các yêu cầu đang chờ thành lô trên GPU."""

    def __init__(self, url: str, model: Optional[str] = None, timeout: int = 300, retries: int = 3):
        import urllib.request
        self.req = urllib.request
        self.base = url.rstrip('/')
        if not self.base.endswith('/v1'):
            self.base += '/v1'
        self.timeout, self.retries = timeout, retries
        if model is None:  # tên model vLLM đang phục vụ
            with self.req.urlopen(self.base + '/models', timeout=30) as r:
                model = json.load(r)['data'][0]['id']
        self.name = model

    @staticmethod
    def _data_url(img) -> str:
        import base64
        import io
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=90)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

    def ask(self, images: list, text: str, max_new_tokens: int = 200) -> str:
        content = [{'type': 'image_url', 'image_url': {'url': self._data_url(im)}} for im in images]
        content.append({'type': 'text', 'text': text})
        body = json.dumps({'model': self.name, 'messages': [{'role': 'user', 'content': content}],
                           'temperature': 0.0, 'max_tokens': max_new_tokens}).encode()
        last: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                rq = self.req.Request(self.base + '/chat/completions', data=body,
                                      headers={'Content-Type': 'application/json'})
                with self.req.urlopen(rq, timeout=self.timeout) as r:
                    return (json.load(r)['choices'][0]['message']['content'] or '').strip()
            except Exception as e:  # mạng / máy chủ quá tải: thử lại có giãn cách
                last = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f'vLLM {self.base}: {last}')


class VLM:
    """Model ảnh-văn bản của HF (LLaVA-OneVision-hf, Gemma...) qua chat template; ask() trả chuỗi sinh ra."""

    def __init__(self, model: str, load_4bit: bool):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        quant = None
        if load_4bit:
            from transformers import BitsAndBytesConfig
            # phần thị giác/âm thanh giữ bf16: với Gemma 4 (transformers 5.x), matmul 4-bit ở embed_vision.patch_dense
            # lỗi CUBLAS_STATUS_NOT_SUPPORTED; các module này nhỏ nên giữ nguyên gần như không tốn thêm VRAM
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                       llm_int8_skip_modules=['embed_vision', 'embed_audio', 'vision_tower',
                                                              'audio_tower', 'multi_modal_projector', 'lm_head'])
        self.torch = torch
        self.name = model
        self.proc = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map='cuda', quantization_config=quant).eval()

    def _inputs(self, convs: list):
        tok = getattr(self.proc, 'tokenizer', self.proc)
        tok.padding_side = 'left'  # batch: token cuối của mọi dòng ở cùng vị trí -1
        return self.proc.apply_chat_template(convs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                             return_tensors='pt', processor_kwargs={'padding': True}).to(self.model.device,
                                                                                   dtype=self.torch.bfloat16)

    @staticmethod
    def _conv(images: list, text: str) -> list:
        content = [{'type': 'image', 'image': im} for im in images] + [{'type': 'text', 'text': text}]
        return [{'role': 'user', 'content': content}]

    def ask(self, images: list, text: str, max_new_tokens: int = 200) -> str:
        return self.ask_batch([(images, text)], max_new_tokens)[0]

    def ask_batch(self, items: list[tuple[list, str]], max_new_tokens: int = 200, temperature: float = 0.0,
                  seed: int = 0) -> list[str]:
        """Sinh cho nhiều prompt cùng lúc; temperature > 0 thì lấy mẫu (bước viết lại: câu đa dạng hơn)."""
        inputs = self._inputs([self._conv(im, t) for im, t in items])
        kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
        self.torch.manual_seed(seed)
        with self.torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **kw)
        n = inputs['input_ids'].shape[1]
        return [self.proc.decode(g[n:], skip_special_tokens=True).strip() for g in gen]

    def ask_batch_safe(self, items: list[tuple[list, str]], batch: int, **kw) -> list[str]:
        """ask_batch theo lô; OOM (GPU dùng chung, ảnh nhiều món) thì chia đôi lô; 1 prompt vẫn OOM thì trả '' (-> lỗi JSON)."""
        out: list[str] = []
        for i in range(0, len(items), batch):
            part = items[i:i + batch]
            try:
                out += self.ask_batch(part, **kw)
                continue
            except self.torch.OutOfMemoryError:
                pass  # thử lại NGOÀI except: trong except traceback còn giữ tensor của lô lỗi -> empty_cache không giải phóng được
            self.torch.cuda.empty_cache()
            if len(part) == 1:
                print('OOM với 1 prompt, bỏ qua', flush=True)
                out.append('')
            else:
                out += self.ask_batch_safe(part, max(1, len(part) // 2), **kw)
        return out

    def p_yes(self, image, texts: list[str], chunk: int = 8) -> list[float]:
        """P(yes) / (P(yes) + P(no)) ở token trả lời đầu tiên cho từng câu hỏi có/không về cùng một ảnh."""
        if not hasattr(self, '_yn'):
            tok = getattr(self.proc, 'tokenizer', self.proc)
            ids = lambda ws: sorted({tok.encode(w, add_special_tokens=False)[0] for w in ws})  # noqa: E731
            self._yn = ids(['yes', 'Yes', ' yes', ' Yes']), ids(['no', 'No', ' no', ' No'])
        y, n = self._yn
        out: list[float] = []
        for i in range(0, len(texts), chunk):
            part = texts[i:i + chunk]
            try:
                inputs = self._inputs([self._conv([image], t) for t in part])
                with self.torch.no_grad():
                    lg = self.model(**inputs).logits[:, -1].float()
            except self.torch.OutOfMemoryError:  # GPU dùng chung: chia nhỏ lô; 1 câu vẫn OOM thì để lỗi lên (step chạy lại)
                if len(part) == 1:
                    raise
                lg = None
            if lg is None:  # thử lại ngoài except (xem ask_batch_safe)
                self.torch.cuda.empty_cache()
                out += self.p_yes(image, part, max(1, len(part) // 2))
                continue
            out += self.torch.sigmoid(self.torch.logsumexp(lg[:, y], 1) - self.torch.logsumexp(lg[:, n], 1)).tolist()
        return out


def make_vlm(args: argparse.Namespace):
    if args.backend == 'vllm':
        return OpenAIVLM(args.url, args.served_model)
    if args.workers != 1:
        print('backend hf: chạy tuần tự (--workers bị bỏ qua)')
        args.workers = 1
    return VLM(args.model, args.load_4bit)


def run_parallel(items: list, work: Callable[[Any], dict], out_path: str, workers: int, label: str) -> None:
    """Chạy work(item) song song, ghi từng kết quả ngay khi xong (dừng giữa chừng không mất việc).
    Lỗi ở một ảnh chỉ in ra, ảnh đó chạy lại ở lần sau (vì chưa có trong file)."""
    t0, n_ok, n_err = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(work, it): it for it in items}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                append_jsonl(out_path, f.result())
                n_ok += 1
            except Exception as e:  # không dừng cả đợt vì một ảnh
                n_err += 1
                print(f'!! {label}: {futs[f].get("filename", "?")}: {type(e).__name__}: {str(e)[:160]}', flush=True)
            if k % 50 == 0 or k == len(items):
                el = time.time() - t0
                print(f'{label} {k}/{len(items)} · {el / k:.2f}s/ảnh (thực tế, đã song song) · '
                      f'còn ~{el / k * (len(items) - k) / 60:.0f} phút · lỗi {n_err}', flush=True)


def load_rows(args: argparse.Namespace, done: set[str]) -> list[dict]:
    rows = [r for r in read_jsonl(args.ann) if r['detection']['instances']]
    if args.upto:  # cố định N ảnh đầu (vd. nửa đầu tập train), chạy lại nhiều lần vẫn đúng tập đó
        rows = rows[:args.upto]
    rows = [r for r in rows if r['filename'] not in done]
    return rows[:args.limit] if args.limit else rows


def open_image(filename: str):
    from PIL import Image, ImageOps
    path = os.path.join(ROOT, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f'không thấy ảnh {path} (giải nén gói ảnh vào gốc repo, giữ nguyên đường dẫn)')
    return ImageOps.exif_transpose(Image.open(path)).convert('RGB')


# ───────────────────────────── 1) describe ─────────────────────────────

def describe_row(vlm, row: dict, classes: list[dict], cleaner: PhraseCleaner) -> dict:
    img = open_image(row['filename'])
    dishes: dict[str, dict] = {}
    for label, box in largest_boxes(row).items():
        c = classes[label]
        if not c['visual']['attrs']:  # lớp gom (other dish, dessert): không có hình thái chung -> không hỏi
            continue
        ans = parse_json(vlm.ask([crop_box(img, box)], DISH_PROMPT.format(
            name=c['name'], definition=c['visual']['definition'], containers=', '.join(CONTAINERS)),
            max_new_tokens=220))
        if not isinstance(ans, dict):
            dishes[str(label)] = {'error': 'json'}
            continue
        cont = str(ans.get('container', '')).strip().lower()
        dishes[str(label)] = {
            'container': cont if cont in CONTAINERS else '',
            'colors': cleaner.clean_list(ans.get('colors'), 3),
            'components': cleaner.clean_list(ans.get('components'), 6),
            'appearance': cleaner.clean_list(ans.get('appearance'), 3),
            'toppings': cleaner.clean_list(ans.get('toppings'), 3),
            'arrangement': cleaner.clean(str(ans.get('arrangement') or '').split(',')[0]) or '',
            'box': box,
        }
    sc = parse_json(vlm.ask([shrink(img, MAX_SIDE_SCENE)], SCENE_PROMPT, max_new_tokens=200))
    scene = {'error': 'json'} if not isinstance(sc, dict) else {
        'surface': cleaner.clean(str(sc.get('surface') or '').split(',')[0]) or '',
        'utensils': cleaner.clean_list(sc.get('utensils'), 3),
        'other_objects': cleaner.clean_list(sc.get('other_objects'), 4),
        'background': cleaner.clean(str(sc.get('background') or '').split(',')[0]) or '',
    }
    return {'filename': row['filename'], 'model': vlm.name, 'dishes': dishes, 'scene': scene}


def cmd_describe(args: argparse.Namespace) -> None:
    classes = load_taxonomy()
    cleaner = PhraseCleaner(classes)
    rows = load_rows(args, done_files(DESCRIBE))
    print(f'describe [{os.path.relpath(DESCRIBE, ROOT)}]: còn {len(rows)} ảnh')
    if not rows:
        return
    if args.backend == 'hf':
        vlm = VLM(args.model, args.load_4bit)
        t0 = time.time()
        for k, row in enumerate(rows, 1):
            img = open_image(row['filename'])
            dishes: dict[str, dict] = {}
            todo = [(label, box) for label, box in largest_boxes(row).items()
                    if classes[label]['visual']['attrs']]  # lớp gom (other dish, dessert): không có hình thái chung -> không hỏi
            prompts = [([crop_box(img, box)], DISH_PROMPT.format(name=classes[label]['name'],
                                                                definition=classes[label]['visual']['definition'],
                                                                containers=', '.join(CONTAINERS))) for label, box in todo]
            batch_sz = getattr(args, 'batch', 6)
            answers = vlm.ask_batch_safe(prompts, batch_sz, max_new_tokens=300)  # các món của một ảnh sinh cùng lúc
            for (label, box), text in zip(todo, answers):
                ans = parse_json(text)
                if not isinstance(ans, dict):
                    dishes[str(label)] = {'error': 'json'}
                    continue
                cont = str(ans.get('container', '')).strip().lower()
                dishes[str(label)] = {
                    'container': cont if cont in CONTAINERS else '',
                    'colors': cleaner.clean_list(ans.get('colors'), 3),
                    'components': cleaner.clean_list(ans.get('components'), 6),
                    'appearance': cleaner.clean_list(ans.get('appearance'), 3),
                    'toppings': cleaner.clean_list(ans.get('toppings'), 3),
                    'arrangement': cleaner.clean(str(ans.get('arrangement') or '').split(',')[0]) or '',
                    'box': box,
                }
            sc = parse_json(vlm.ask_batch_safe([([img], SCENE_PROMPT)], 1, max_new_tokens=200)[0])
            scene = {'error': 'json'} if not isinstance(sc, dict) else {
                'surface': cleaner.clean(str(sc.get('surface') or '').split(',')[0]) or '',
                'utensils': cleaner.clean_list(sc.get('utensils'), 3),
                'other_objects': cleaner.clean_list(sc.get('other_objects'), 4),
                'background': cleaner.clean(str(sc.get('background') or '').split(',')[0]) or '',
            }
            append_jsonl(DESCRIBE, {'filename': row['filename'], 'model': vlm.name, 'dishes': dishes, 'scene': scene})
            if k % 20 == 0:
                print(f'{k}/{len(rows)} · {(time.time() - t0) / k:.1f}s/ảnh', flush=True)
    else:
        vlm = make_vlm(args)
        run_parallel(rows, lambda r: describe_row(vlm, r, classes, cleaner), DESCRIBE, args.workers, 'describe')


# ───────────────────────────── 2) verify ─────────────────────────────

def phrases_of(d: dict, keys: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for key in keys:
        out += ruled(d.get(key), key)  # cụm bị luật loại thì không cần hỏi kiểm chứng
    return out


DISH_KEYS = ('colors', 'components', 'appearance', 'toppings', 'arrangement')
SCENE_KEYS = ('surface', 'utensils', 'other_objects', 'background')


def ask_yes_no(vlm: Any, image, phrases: list[str], name: Optional[str] = None) -> dict[str, Any]:
    """P(yes) cho từng cụm (lưu điểm, ngưỡng áp ở compose -> đổi ngưỡng không phải chạy lại GPU).
    Nếu backend vLLM không có p_yes, hỏi dạng prompt có/không trả về bool."""
    if not phrases:
        return {}
    if hasattr(vlm, 'p_yes'):
        texts = [VERIFY_DISH.format(name=name, p=p) if name else VERIFY_SCENE.format(p=p) for p in phrases]
        return {p: round(s, 4) for p, s in zip(phrases, vlm.p_yes(image, texts))}
    items = '\n'.join(f'{i}. {p}' for i, p in enumerate(phrases, 1))
    ans = parse_json(vlm.ask([image], VERIFY_PROMPT.format(items=items), max_new_tokens=16 * len(phrases) + 16))
    if not isinstance(ans, dict):
        return {p: False for p in phrases}  # không đọc được -> coi như chưa xác nhận
    return {p: str(ans.get(str(i), 'no')).strip().lower().startswith('y') for i, p in enumerate(phrases, 1)}


def verify_row(vlm: Any, row: dict, classes: list[dict]) -> dict:
    img = open_image(row['filename'])
    ok: dict[str, dict[str, Any]] = {}
    for label, d in row['dishes'].items():
        if 'error' not in d:
            name = classes[int(label)]['name'] if int(label) < len(classes) else None
            ok[label] = ask_yes_no(vlm, crop_box(img, d['box']), phrases_of(d, DISH_KEYS), name)
    scene_ok = {} if 'error' in row['scene'] else ask_yes_no(vlm, shrink(img, MAX_SIDE_SCENE),
                                                              phrases_of(row['scene'], SCENE_KEYS))
    return {'filename': row['filename'], 'model': vlm.name, 'dishes': ok, 'scene': scene_ok}


def cmd_verify(args: argparse.Namespace) -> None:
    classes = load_taxonomy()
    done = done_files(VERIFY)
    rows = [r for r in read_jsonl(DESCRIBE) if r['filename'] not in done]
    if args.limit:
        rows = rows[:args.limit]
    print(f'verify [{os.path.relpath(VERIFY, ROOT)}]: còn {len(rows)} ảnh')
    if not rows:
        return
    if args.backend == 'hf':
        vlm = VLM(args.model, args.load_4bit)
        t0 = time.time()
        for k, row in enumerate(rows, 1):
            img = open_image(row['filename'])
            ok: dict[str, dict[str, float]] = {}
            for label, d in row['dishes'].items():
                if 'error' not in d:
                    ok[label] = ask_yes_no(vlm, crop_box(img, d['box']), phrases_of(d, DISH_KEYS), classes[int(label)]['name'])
            scene_ok = {} if 'error' in row['scene'] else ask_yes_no(vlm, img, phrases_of(row['scene'], SCENE_KEYS))
            append_jsonl(VERIFY, {'filename': row['filename'], 'model': vlm.name, 'dishes': ok, 'scene': scene_ok})
            if k % 20 == 0:
                print(f'{k}/{len(rows)} · {(time.time() - t0) / k:.1f}s/ảnh', flush=True)
    else:
        vlm = make_vlm(args)
        desc_model = rows[0].get('model', '')
        if desc_model and desc_model == vlm.name:
            print(f'!! CẢNH BÁO: model kiểm chứng trùng model mô tả ({desc_model}) -> kiểm chứng chéo mất tác dụng')
        run_parallel(rows, lambda r: verify_row(vlm, r, classes), VERIFY, args.workers, 'verify')


# ───────────────────────────── 3) compose ─────────────────────────────

def plural_name(name: str) -> bool:
    """Tên lớp là danh từ số nhiều ('cao lau noodles', 'spring rolls') -> động từ 'are' dù chỉ một phần."""
    last = name.split()[-1]
    return last.endswith('s') and not last.endswith(('ss', 'us'))


def join_and(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def relation(a, b) -> Optional[str]:
    """Quan hệ vị trí của 2 nhóm lớp theo tâm box lớn nhất (mặt phẳng ảnh); None nếu quá gần nhau."""
    (ax, ay), (bx, by) = a.center, b.center
    dx, dy = ax - bx, ay - by
    if max(abs(dx), abs(dy)) < 0.12:
        return None
    if abs(dx) >= abs(dy):
        return 'to the left of' if dx < 0 else 'to the right of'
    return 'above' if dy < 0 else 'below'


SCENE_WORDS = {'tablecloth', 'table', 'surface', 'spoon', 'spoons', 'chopstick', 'chopsticks', 'fork', 'knife',
               'napkin', 'rim', 'plate', 'plates', 'bowl', 'tray', 'basket', 'placemat', 'mat', 'saucer',
               'glass', 'glasses', 'mug', 'mugs', 'cup', 'cups', 'bottle', 'teapot', 'beer'}
STOP_WORDS = {'a', 'an', 'the', 'and', 'of', 'with', 'on', 'in'}


def clean_details(phrases: list[str]) -> list[str]:
    """Chi tiết của MÓN: bỏ cụm tả bàn / bát đĩa / dụng cụ (thuộc bối cảnh) và cụm trùng (cùng tập từ hoặc tập con)."""
    out: list[str] = []
    seen: list[set[str]] = []
    for p in phrases:
        words = set(re.findall(r"[a-z]+", p.lower()))
        if words & SCENE_WORDS:
            continue
        key = words - STOP_WORDS
        if not key or any(key <= k or k <= key for k in seen):
            continue
        seen.append(key)
        out.append(p)
    return out


def compose_row(row: dict, desc: dict, ver: Optional[dict], classes: list[dict], filt: CaptionFilter,
                max_words: int) -> dict:
    names = [c['name'] for c in classes]
    groups = group_instances(row['detection']['instances'], names, row['width'], row['height'])
    for g in groups:  # tâm (0..1) của box lớn nhất
        b = max(g.boxes, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]))
        g.center = ((b[0] + b[2]) / 2 / row['width'], (b[1] + b[3]) / 2 / row['height'])
    issues: list[str] = []
    n_claim = n_kept = 0

    def confirmed(label: Optional[str], phrases: list[str]) -> list[str]:
        nonlocal n_claim, n_kept
        n_claim += len(phrases)
        if ver is None:
            kept = phrases
        else:  # verify v2 lưu bool, v3 lưu P(yes): float(True) = 1.0 nên dùng chung ngưỡng
            table = ver['scene'] if label is None else ver['dishes'].get(label, {})
            thr = SCENE_THR if label is None else DISH_THR
            kept = [p for p in phrases if float(table.get(p, 0.0)) >= thr]
        n_kept += len(kept)
        return kept

    per_dish = 5 if len(groups) <= 3 else 3  # ảnh nhiều món: bớt chi tiết mỗi món để không quá dài
    sentences: list[str] = []
    intros: set[str] = set()
    for g in groups:
        c = classes[g.label]
        d = desc['dishes'].get(str(g.label), {})
        if 'error' in d:
            issues.append(f'FLAG VLM lỗi JSON: {g.name}')
            d = {}
        units = c['visual']['units'] if g.n == 1 else c['visual'].get('multi_units') or c['visual']['units']
        sing, plur = units[0]
        cont = d.get('container', '')
        if g.n == 1 and cont in CONTAINERS and cont != 'banana leaf':
            sing = cont
        size = SIZE_EN[g.size()] if 'small' not in sing and c['visual']['attrs'] else ''
        head = f'{size} {sing}'.strip()
        np_ = f'{_article(head)} {head} of {g.name}' if g.n == 1 else f'{COUNT_WORDS.get(g.n, "several")} {plur} of {g.name}'
        loc, _ = location_en(g)
        verb = 'is' if g.n == 1 else 'are'
        sentences.append(f'{_cap(loc)} there {verb} {np_}.')
        intros.add(sentences[-1])
        details = confirmed(str(g.label), list(dict.fromkeys(ruled(d.get('colors'), 'colors')
                                                             + ruled(d.get('components'), 'components'))))
        details = [x for x in details if not any(y != x and y.endswith(' ' + x) for y in details)]  # 'brown broth', 'broth'
        details = details[:per_dish]
        looks = [x for x in confirmed(str(g.label), ruled(d.get('appearance'), 'appearance'))
                 if x not in details][:2 if len(groups) <= 3 else 1]
        tops = [x for x in confirmed(str(g.label), ruled(d.get('toppings'), 'toppings'))
                if not any(x in y or y in x for y in details)][:3 if len(groups) <= 3 else 2]
        arr = confirmed(str(g.label), ruled(d.get('arrangement'), 'arrangement'))
        pron = 'It' if g.n == 1 else 'They'
        if details:
            sentences.append(f'{pron} {"shows" if g.n == 1 else "show"} {join_and(details)}.')
        if looks:
            sentences.append(f'Visible on {"it" if g.n == 1 else "them"}: {join_and(looks)}.')
        if tops:
            sentences.append(f'{pron} {verb} topped with {join_and(tops)}.')
        if arr:
            sentences.append(f'{pron} {verb} {arr[0]}.')
    def subject(g) -> str:  # 'the clear vegetable soup are' (77 câu ở run1) -> 'the bowls of clear vegetable soup are'
        if g.n == 1:
            return f'the {g.name} {"are" if plural_name(g.name) else "is"}'
        plur = (classes[g.label]['visual'].get('multi_units') or classes[g.label]['visual']['units'])[0][1]
        return f'the {g.name} are' if plural_name(g.name) else f'the {plur} of {g.name} are'

    for a, b in zip(groups, groups[1:3]):  # tối đa 2 quan hệ giữa các món lớn nhất
        rel = relation(a, b)
        if rel:
            sentences.append(f'{_cap(subject(a))} {rel} the {b.name}.')
    sc = desc['scene'] if 'error' not in desc['scene'] else {}
    surface = confirmed(None, [sc['surface']] if sc.get('surface') else [])
    if surface:
        sentences.append(f'The dishes are set on {_article(surface[0])} {surface[0]}.')
    objs = confirmed(None, sc.get('utensils', []) + sc.get('other_objects', []))
    if objs:
        sentences.append(f'Also visible: {join_and(objs)}.')
    bg = confirmed(None, [sc['background']] if sc.get('background') else [])
    if bg:
        sentences.append(f'The background shows {_article(bg[0])} {bg[0]}.')

    while len(' '.join(sentences).split()) > max_words:  # bỏ câu chi tiết từ cuối, KHÔNG bao giờ bỏ câu giới thiệu món
        extra = [i for i, x in enumerate(sentences) if x not in intros]
        if not extra:
            break
        sentences.pop(extra[-1])
    caption = ' '.join(sentences)
    gt = {g.name for g in groups}
    if filt.dishes_in(caption) != gt:
        issues.append('FLAG tên món trong caption khác nhãn')
    n_words = len(caption.split())
    if n_words < 50:
        issues.append(f'FLAG caption ngắn ({n_words} từ)')
    if ver is not None and n_claim >= 4 and n_kept / n_claim < 0.5:
        issues.append(f'FLAG kiểm chứng loại {n_claim - n_kept}/{n_claim} chi tiết')
    return {'filename': row['filename'], 'gt': sorted(gt), 'sentences': sentences, 'caption': caption,
            'raw': json.dumps({'describe': desc, 'verify': ver}, ensure_ascii=False),
            'status': 'flagged' if any(i.startswith('FLAG') for i in issues) else 'auto', 'issues': issues,
            'model': desc.get('model', '') + (' + ' + ver['model'] if ver else ' (chưa kiểm chứng)'),
            'n_words': n_words, 'n_claim': n_claim, 'n_kept': n_kept}


def cmd_compose(args: argparse.Namespace) -> None:
    classes = load_taxonomy()
    filt = CaptionFilter(classes)
    desc = {r['filename']: r for r in read_jsonl(DESCRIBE)}
    ver = {r['filename']: r for r in read_jsonl(VERIFY)} if os.path.exists(VERIFY) else {}
    out = []
    for row in read_jsonl(args.ann):
        f = row['filename']
        if f not in desc or (f not in ver and not args.allow_unverified):
            continue
        out.append(compose_row(row, desc[f], ver.get(f), classes, filt, args.max_words))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(COMPOSED, 'w', encoding='utf-8') as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{os.path.relpath(COMPOSED, ROOT)}: {len(out)} ảnh')
    print_stats(out)


def print_stats(rows: list[dict]) -> None:
    if not rows:
        print('chưa có caption nào')
        return
    words = [r['n_words'] for r in rows]
    claim, kept = sum(r['n_claim'] for r in rows), sum(r['n_kept'] for r in rows)
    st = collections.Counter(r['status'] for r in rows)
    flags = collections.Counter(i.split(':')[0].split('(')[0].strip() for r in rows for i in r['issues'])
    print(f'số từ: TB {statistics.mean(words):.0f} · trung vị {statistics.median(words):.0f} · '
          f'min {min(words)} · max {max(words)} (paper LLMDet ~115)')
    print(f'chi tiết VLM: {claim} nêu ra, {kept} qua kiểm chứng ({kept / max(claim, 1):.0%}); '
          f'TB {kept / len(rows):.1f} chi tiết / ảnh')
    print(f'trạng thái: {dict(st)}; cờ: {dict(flags)}')


# ───────────────────────────── 3b) rewrite ─────────────────────────────
# Câu ghép theo mẫu đúng nhưng đơn điệu (622 từ khác nhau trên 1569 caption, ~15 kiểu mở câu lặp lại hàng trăm lần) ->
# loss LLM dễ học khuôn câu thay vì ảnh. Gemma (chỉ văn bản, KHÔNG nhìn ảnh) viết lại các câu đã kiểm chứng thành đoạn văn
# tự nhiên; nó không có nguồn để thêm chi tiết. check_rewrite() chặn bản viết lại thêm từ nội dung mới, làm rơi chi tiết,
# đổi/thiếu tên món, có từ vị giác / suy đoán; không qua thì giữ caption ghép theo mẫu.
REWRITE = os.path.join(OUT_DIR, 'rewrite.jsonl')
REWRITE_PROMPT = """Below are facts about one photo of Vietnamese food. Rewrite them as one fluent, natural English paragraph.
Rules:
- Keep every fact. Do not add any object, ingredient, color, number, position or detail that is not in the facts.
- Write these dish names exactly as given: {names}.
- Do not mention taste, smell or temperature, and do not judge the food (no "delicious", "fresh", "appetizing").
- Vary the sentence structure; do not start with "This image" or "The image", and avoid the phrases "It shows"
  and "Visible on it". {opening}
- Output only the paragraph.

Facts:
{facts}"""
OPENINGS = ['Begin with the most prominent dish.', 'Begin with where the dishes are placed in the photo.',
            'Begin with the dish that has the most visible details.', 'Begin with the dish listed last.']
# từ nối / khung câu bản viết lại được dùng dù facts không có; mọi từ nội dung khác phải có trong facts
REWRITE_ALLOW = set("""a an the and or but with of on in at to into onto from by for as is are was were be being been it its
they them their there here this these that those which who whose while where when also both each plus alongside beside
besides next near nearby along together around over under across between among within inside atop upon s
photo photograph image picture frame scene view shows show showing shown displays display displaying features feature
featuring contains contain containing includes include including holds hold holding has have having sits sit sitting
rests rest resting placed set served serving presented appears appear seen see visible can
vietnamese meal dish dishes food spread portion portions part parts some several assortment variety selection
positioned position located location situated lies lie lying found all whole entire consisting consists composed
made surface appearance arranged arrangement component components mixture mix""".split())


def stem(w: str) -> str:
    w = re.sub(r"[^a-z]", '', w.lower().replace("'s", ''))
    for suf, rep in (('ies', 'y'), ('ches', 'ch'), ('shes', 'sh'), ('es', 'e'), ('ing', ''), ('ed', ''), ('s', '')):
        if w.endswith(suf) and len(w) > len(suf) + 2 and not (suf == 's' and w.endswith('ss')):
            w = w[:-len(suf)] + rep
            break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in 'aeiouls':  # topped -> topp -> top
        w = w[:-1]
    return w[:-1] if len(w) > 3 and w.endswith('e') else w  # slice / sliced / slicing -> slic


def content_stems(text: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[A-Za-z][A-Za-z'-]*", text) for w in w.split('-')
            if w.lower() not in REWRITE_ALLOW} - {''}


def check_rewrite(src: str, out: str, gt: set[str], filt: CaptionFilter) -> Optional[str]:
    """None nếu bản viết lại dùng được, ngược lại trả lý do."""
    out = out.strip()
    if not out or '\n\n' in out or out.startswith(('{', '[', '-', '*', '#')):
        return 'không phải một đoạn văn'
    if filt.dishes_in(out) != gt:
        return 'tên món khác nhãn'
    if filt.spec_re.search(out) or filt.taste_re.search(filt.allow_re.sub(' ', filt.dish_re.sub(' ', out))):
        return 'từ suy đoán / vị giác'
    a, b = content_stems(src), content_stems(out)
    new = b - a - {stem(w) for n in gt for w in n.split()}
    if new:
        return 'thêm từ mới: ' + ', '.join(sorted(new)[:6])
    if len(a & b) < 0.85 * len(a):
        return f'rơi chi tiết: thiếu {", ".join(sorted(a - b)[:6])}'
    grams = lambda t: collections.Counter(zip(*[t.lower().split()[i:] for i in range(6)]))  # noqa: E731
    if any(c > 1 and grams(src)[g] < c for g, c in grams(out).items()):
        return 'lặp câu'
    n_src, n_out = len(src.split()), len(out.split())
    if not 0.7 * n_src <= n_out <= 1.4 * n_src + 15:
        return f'độ dài lệch ({n_out} so với {n_src} từ)'
    return None


def src_key(r: dict) -> str:
    import hashlib
    return hashlib.sha1((r['filename'] + '\n' + r.get('caption_template', r['caption'])).encode()).hexdigest()[:16]


def cmd_rewrite(args: argparse.Namespace) -> None:
    """Viết lại caption trong composed.jsonl (cache theo filename + caption mẫu ở rewrite.jsonl, chạy lại không tốn GPU
    cho ảnh đã xong), rồi ghi đè composed.jsonl: caption = bản viết lại nếu qua kiểm tra, caption_template = bản mẫu."""
    classes = load_taxonomy()
    filt = CaptionFilter(classes)
    rows = list(read_jsonl(COMPOSED))
    cache = {r['key']: r for r in read_jsonl(REWRITE)} if os.path.exists(REWRITE) else {}
    todo = [r for r in rows if src_key(r) not in cache]
    if args.limit:
        todo = todo[:args.limit]
    print(f'rewrite: {len(rows)} caption, còn {len(todo)} chưa viết lại')
    if todo:
        vlm = VLM(args.model, args.load_4bit)
        t0 = time.time()
        for i in range(0, len(todo), args.batch):
            batch = todo[i:i + args.batch]
            res: dict[str, dict] = {}
            for attempt, temp in enumerate((0.7, 0.7, 0.3)):
                left = [r for r in batch if src_key(r) not in res or res[src_key(r)]['reason']]
                if not left:
                    break
                prompts = []
                for r in left:
                    h = int(src_key(r), 16)
                    src = r.get('caption_template', r['caption'])
                    prompts.append(([], REWRITE_PROMPT.format(names=', '.join(f'"{n}"' for n in r['gt']),
                                                              opening=OPENINGS[(h + attempt) % len(OPENINGS)],
                                                              facts=src)))
                outs = vlm.ask_batch(prompts, max_new_tokens=320, temperature=temp, seed=i * 7 + attempt)
                for r, o in zip(left, outs):
                    o = re.sub(r'\s+', ' ', o.replace('**', '')).strip()
                    reason = check_rewrite(r.get('caption_template', r['caption']), o, set(r['gt']), filt)
                    res[src_key(r)] = {'key': src_key(r), 'filename': r['filename'], 'text': o, 'reason': reason,
                                       'attempt': attempt + 1, 'model': vlm.name}
            for v in res.values():
                append_jsonl(REWRITE, v)
                cache[v['key']] = v
            k = i + len(batch)
            if k % (args.batch * 10) < args.batch or k == len(todo):
                ok = sum(1 for v in cache.values() if not v['reason'])
                print(f'{k}/{len(todo)} · {(time.time() - t0) / k:.1f}s/ảnh · đạt {ok}/{len(cache)}', flush=True)
    n_ok = 0
    with open(COMPOSED, 'w', encoding='utf-8') as fo:
        for r in rows:
            v = cache.get(src_key(r))
            tmpl = r.get('caption_template', r['caption'])
            issues = [x for x in r['issues'] if not x.startswith('viết lại')]
            if v and not v['reason']:
                n_ok += 1
                r = dict(r, caption=v['text'], caption_template=tmpl, n_words=len(v['text'].split()), issues=issues)
            else:
                why = v['reason'] if v else 'chưa chạy'
                r = dict(r, caption=tmpl, caption_template=tmpl, issues=issues + [f'viết lại không đạt ({why}), giữ bản mẫu'])
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{os.path.relpath(COMPOSED, ROOT)}: {n_ok}/{len(rows)} caption dùng bản viết lại')
    reasons = collections.Counter((cache[src_key(r)]['reason'] or 'đạt').split(':')[0] for r in rows if src_key(r) in cache)
    print('kết quả kiểm tra:', dict(reasons))


# ───────────────────────────── 4) translate ─────────────────────────────

def protect(sentences: list[str], name_vi: dict[str, str], filt: CaptionFilter) -> tuple[list[str], list[str]]:
    """Thay tên món EN bằng [[k]] để model không tự dịch tên; trả (câu đã che, tên Việt theo k)."""
    table: list[str] = []

    def sub(m: re.Match) -> str:
        vi = name_vi[filt.surface[m.group(1).lower()]]
        if vi not in table:
            table.append(vi)
        return f'[[{table.index(vi)}]]'

    return [filt.dish_re.sub(sub, s) for s in sentences], table


def restore(sentences: list[str], table: list[str]) -> Optional[list[str]]:
    out = []
    for s in sentences:
        ids = re.findall(r'\[\[(\d+)\]\]', s)
        if any(int(i) >= len(table) for i in ids):
            return None
        out.append(re.sub(r'\[\[(\d+)\]\]', lambda m: table[int(m.group(1))], s))
    return out


def translate_row(vlm: Any, sentences: list[str], name_vi: dict[str, str], filt: CaptionFilter) -> Optional[list[str]]:
    masked, table = protect(sentences, name_vi, filt)
    items = '\n'.join(f'{i}. {s}' for i, s in enumerate(masked, 1))
    ans = parse_json(vlm.ask([], TRANSLATE_PROMPT.format(n=len(masked), items=items), max_new_tokens=60 * len(masked)))
    if not isinstance(ans, list) or len(ans) != len(masked) or not all(isinstance(x, str) for x in ans):
        return None
    for src, dst in zip(masked, ans):  # số placeholder phải giữ nguyên ở từng câu -> bản Việt khớp 1:1 bản Anh
        if sorted(re.findall(r'\[\[\d+\]\]', src)) != sorted(re.findall(r'\[\[\d+\]\]', dst)):
            return None
    return restore(ans, table)


def translate_one(vlm, r: dict, name_vi: dict[str, str], filt: CaptionFilter) -> dict:
    vi = None if vlm is None else translate_row(vlm, r['sentences'], name_vi, filt)
    if vi is None and vlm is not None:  # thử lại từng câu
        parts = [translate_row(vlm, [s], name_vi, filt) for s in r['sentences']]
        vi = [p[0] for p in parts] if all(parts) else None
    if vi is None:
        return dict(r, status='flagged', issues=r['issues'] + ['FLAG chưa có bản dịch tiếng Việt'])
    return dict(r, sentences_vi=vi, caption_vi=' '.join(vi))


def cmd_translate(args: argparse.Namespace) -> None:
    classes = load_taxonomy()
    filt = CaptionFilter(classes)
    name_vi = {c['name']: c['name_vi'] for c in classes}
    done = done_files(TRANSLATED)
    rows = [r for r in read_jsonl(COMPOSED) if r['filename'] not in done]
    if args.limit:
        rows = rows[:args.limit]
    print(f'translate [{os.path.relpath(TRANSLATED, ROOT)}]: còn {len(rows)} ảnh')
    if not rows:
        return
    vlm = None if args.skip else make_vlm(args)
    run_parallel(rows, lambda r: translate_one(vlm, r, name_vi, filt), TRANSLATED, args.workers, 'translate')


# ───────────────────────────── 5) compare / 6) publish ─────────────────────────────

def cmd_compare(args: argparse.Namespace) -> None:
    """Đặt caption của nhiều run cạnh nhau trên CÙNG ảnh cho người chấm; kèm số liệu tự động mỗi run."""
    runs = [r.strip() for r in args.runs.split(',') if r.strip()]
    data: dict[str, dict[str, dict]] = {}
    for run in runs:
        set_run(run)
        path = TRANSLATED if os.path.exists(TRANSLATED) else COMPOSED
        if not os.path.exists(path):
            raise SystemExit(f'run {run}: chưa có {os.path.relpath(path, ROOT)}')
        data[run] = {r['filename']: r for r in read_jsonl(path)}
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    if args.limit:
        common = common[:args.limit]
    if not common:
        raise SystemExit('các run không có ảnh chung')
    L = [f'# So sánh caption v2 giữa các model ({len(common)} ảnh chung)', '',
         '| Run | Model mô tả + kiểm chứng | Số từ TB | Chi tiết nêu / qua kiểm chứng | Tỉ lệ bị loại | Chi tiết qua kiểm chứng / ảnh | Ảnh bị gắn cờ |',
         '|---|---|---|---|---|---|---|']
    for run in runs:
        rows = [data[run][f] for f in common]
        claim, kept = sum(r['n_claim'] for r in rows), sum(r['n_kept'] for r in rows)
        L.append(f'| {run} | {rows[0].get("model", "")} | {statistics.mean(r["n_words"] for r in rows):.0f} | '
                 f'{claim} / {kept} | {1 - kept / max(claim, 1):.0%} | {kept / len(rows):.1f} | '
                 f'{sum(r["status"] == "flagged" for r in rows)} |')
    L += ['', 'Người chấm: đọc bản tiếng Việt (bản Anh để đối chiếu), điền `compare_scores.csv`: số câu SAI so với ảnh, '
          'số chi tiết CHUNG CHUNG (vd "green leaves" thay vì gọi đúng loại rau), điểm tổng 1–5. '
          'Thứ tự các run trong từng ảnh được giữ cố định; nên chấm mà không nhìn tên run.', '']
    for f in common:
        L += [f'## `{os.path.basename(f)}`', '', f'Món (nhãn): {", ".join(data[runs[0]][f]["gt"])}', '']
        for i, run in enumerate(runs):
            r = data[run][f]
            L += [f'**[{chr(65 + i)}]** ({r["n_words"]} từ, {r["n_kept"]}/{r["n_claim"]} chi tiết)', '',
                  '> ' + (r.get('caption_vi') or '(chưa dịch)'), '', f'<sub>EN: {r["caption"]}</sub>', '']
    out_md = os.path.join(OUT_DIR, 'COMPARE.md')
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_md, 'w', encoding='utf-8') as fo:
        fo.write('\n'.join(L) + '\n')
    out_csv = os.path.join(OUT_DIR, 'compare_scores.csv')
    if not os.path.exists(out_csv):  # không ghi đè điểm đã chấm
        with open(out_csv, 'w', encoding='utf-8') as fo:
            fo.write('filename,run_letter,run,n_wrong_sentences,n_generic_details,overall_1to5,note\n')
            for f in common:
                for i, run in enumerate(runs):
                    fo.write(f'{os.path.basename(f)},{chr(65 + i)},{run},,,,\n')
    print(f'-> {os.path.relpath(out_md, ROOT)}, {os.path.relpath(out_csv, ROOT)}')
    print('\n'.join(L[:3 + len(runs)]))


def cmd_publish(args: argparse.Namespace) -> None:
    """Chép bản dịch của run được chọn sang annotations_en/vlm_captions.jsonl (đầu vào review_captions / attach)."""
    if not os.path.exists(TRANSLATED):
        raise SystemExit(f'chưa có {os.path.relpath(TRANSLATED, ROOT)} -> chạy translate trước')
    rows = list(read_jsonl(TRANSLATED))
    if os.path.exists(RAW) and not args.force:
        raise SystemExit(f'{os.path.relpath(RAW, ROOT)} đã có; thêm --force để ghi đè (bản cũ đổi tên .bak)')
    if os.path.exists(RAW):
        os.replace(RAW, RAW + '.bak')
    with open(RAW, 'w', encoding='utf-8') as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(rows)} caption -> {os.path.relpath(RAW, ROOT)}')
    print_stats(rows)


# ───────────────────────────── audit ─────────────────────────────

def cmd_audit(args: argparse.Namespace) -> None:
    """Đo độ tin của model mô tả trên các ảnh ĐÃ kiểm chứng: tỉ lệ chi tiết (sau luật) bị model kiểm chứng trả "no",
    theo trường; riêng các cụm trùng ví dụ của prompt cảnh. In dòng REJECT_RATE=<x> cho script chạy đọc."""
    ver = {r['filename']: r for r in read_jsonl(VERIFY)} if os.path.exists(VERIFY) else {}
    rows = [r for r in read_jsonl(DESCRIBE) if r['filename'] in ver]
    by = collections.defaultdict(lambda: [0, 0])  # trường -> [nêu sau luật, bị loại]
    n_rule = n_raw = 0
    ex = [0, 0]
    for r in rows:
        v = ver[r['filename']]
        parts = [(k, d.get(k), v['dishes'].get(lbl, {})) for lbl, d in r['dishes'].items() if 'error' not in d
                 for k in DISH_KEYS]
        if 'error' not in r['scene']:
            parts += [(k, r['scene'].get(k), v['scene']) for k in SCENE_KEYS]
        for key, items, table in parts:
            xs = items if isinstance(items, list) else ([items] if items else [])
            kept = ruled(xs, key)
            n_raw += len(xs)
            n_rule += len(xs) - len(kept)
            thr = SCENE_THR if key in SCENE_KEYS else DISH_THR
            for p in kept:
                bad = float(table.get(p, 0.0)) < thr
                by[key][0] += 1
                by[key][1] += bad
                if p in SCENE_EXAMPLES:
                    ex[0] += 1
                    ex[1] += bad
    tot = [sum(a for a, _ in by.values()), sum(b for _, b in by.values())]
    rate = tot[1] / max(tot[0], 1)
    L = [f'# Audit caption v2: {len(rows)} ảnh đã kiểm chứng', '',
         f'- mô tả: {rows[0]["model"] if rows else "?"}; kiểm chứng: {next(iter(ver.values()))["model"] if ver else "?"}',
         f'- luật CPU loại {n_rule}/{n_raw} cụm ({n_rule / max(n_raw, 1):.0%}) trước kiểm chứng',
         f'- **kiểm chứng trả "no" cho {tot[1]}/{tot[0]} cụm còn lại = {rate:.1%}**',
         f'- riêng cụm trùng ví dụ prompt cảnh: {ex[1]}/{ex[0]} bị loại', '',
         '| trường | số cụm | bị loại | tỉ lệ |', '|---|---|---|---|']
    L += [f'| {k} | {a} | {b} | {b / max(a, 1):.0%} |' for k, (a, b) in sorted(by.items())]
    out = os.path.join(OUT_DIR, 'AUDIT.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print(f'REJECT_RATE={rate:.4f}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('describe', 'verify', 'translate', 'rewrite'):
        s = sub.add_parser(name)
        s.add_argument('--run', default='default', help='tên lần chạy: captions_v2/<run>/')
        s.add_argument('--backend', choices=['vllm', 'hf'], default='vllm')
        s.add_argument('--url', default='http://localhost:8000', help='máy chủ vLLM (backend vllm)')
        s.add_argument('--served-model', default=None, help='tên model trên máy chủ vLLM (mặc định: hỏi /v1/models)')
        s.add_argument('--workers', type=int, default=32, help='số yêu cầu gửi song song (backend vllm)')
        s.add_argument('--model', default='llava-hf/llava-onevision-qwen2-7b-ov-hf', help='backend hf: model HF')
        s.add_argument('--load-4bit', action='store_true', help='backend hf')
        s.add_argument('--limit', type=int, default=0, help='chỉ chạy N ảnh (thử)')
        s.add_argument('--upto', type=int, default=0, help='describe: chỉ xét N ảnh đầu của --ann (0 = tất cả)')
        s.add_argument('--ann', default=os.path.join(ANN, 'train_od.jsonl'), help='mỗi ảnh một dòng, đủ 54 lớp GT')
    sub.choices['translate'].add_argument('--skip', action='store_true',
                                          help='không dịch (không cần GPU): chép sang vlm_captions.jsonl, giữ trạng thái (train chỉ cần bản Anh)')
    sub.choices['rewrite'].add_argument('--batch', type=int, default=8, help='số caption sinh cùng lúc')
    sub.choices['describe'].add_argument('--batch', type=int, default=6, help='số crop món sinh cùng lúc')
    c = sub.add_parser('compose')
    c.add_argument('--run', default='default')
    c.add_argument('--ann', default=os.path.join(ANN, 'train_od.jsonl'))
    c.add_argument('--max-words', type=int, default=170)
    c.add_argument('--allow-unverified', action='store_true', help='ghép cả ảnh chưa qua bước verify (chỉ để thử)')
    st = sub.add_parser('stats')
    st.add_argument('--run', default='default')
    sub.add_parser('audit')
    cp = sub.add_parser('compare')
    cp.add_argument('--runs', required=True, help='vd q8,q32,q72')
    cp.add_argument('--limit', type=int, default=0)
    pb = sub.add_parser('publish')
    pb.add_argument('--run', required=True)
    pb.add_argument('--force', action='store_true')
    args = p.parse_args()
    if getattr(args, 'run', None):
        set_run(args.run)
    if args.cmd == 'stats':
        print_stats(list(read_jsonl(COMPOSED)) if os.path.exists(COMPOSED) else [])
        return
    {'describe': cmd_describe, 'verify': cmd_verify, 'compose': cmd_compose, 'translate': cmd_translate,
     'audit': cmd_audit, 'rewrite': cmd_rewrite, 'compare': cmd_compare, 'publish': cmd_publish}[args.cmd](args)


if __name__ == '__main__':
    main()
