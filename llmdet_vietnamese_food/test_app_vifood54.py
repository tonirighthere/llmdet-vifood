#!/usr/bin/env python3
"""Kiểm thử tự động cho ViFood-54 demo (core, VLM cache/lint, xử lý và HTML của 4 trang)."""
import json
import os
import re
import sys
import types

import gradio as gr
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import vifood54_core as core  # noqa: E402
import vifood54_vlm as vlm_mod  # noqa: E402
import app_vifood54 as app  # noqa: E402


def _model(short):
    for k in core.MODELS:
        if app.short_model(k).split(' (', 1)[0].strip() == short:
            return k
    raise KeyError(short)


def _rgb(w=320, h=240):
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


# ───────────────────────────── vifood54_core ─────────────────────────────

def test_model_registry_and_flags():
    assert app.short_model(next(iter(core.MODELS))) == 'B3b-EN-lr'
    for expected in ('B3b-EN-lr', 'B3b2-EN-lr', 'B1-EN-lr', 'B1ft-EN-lr', 'B0'):
        _model(expected)
    assert core.supports_caption(_model('B3b-EN-lr')) is True
    assert core.supports_caption(_model('B3b2-EN-lr')) is True
    assert core.supports_caption(_model('B5b-EN-lr')) is True
    assert core.supports_caption(_model('B1-EN-lr')) is False
    assert core.supports_caption(_model('B1ft-EN-lr')) is False
    assert core.supports_caption(_model('B0')) is False
    assert core.is_en(_model('B3b-EN-lr')) is True
    assert len(core.CLASS_NAMES) == 54
    assert len(core.PROMPT_EN) == 54


def test_en_forms_roundtrip_and_compound_plurals():
    assert len(core._EN_FORM2CLS) >= 150
    for cls in core.CLASS_NAMES:
        hits = core.parse_sentence_en(f'A serving of {core.PROMPT_EN[cls]} is on the table.')
        assert cls in {h['name'] for h in hits}, f'Failed EN roundtrip for {cls}'

    plurals = {
        'Two plates of clams and scallops are on the left.': 'ngao sò',
        'Baskets of fresh herbs and greens sit on the right.': 'rau sống',
        'Steamed tapioca dumplings are in the center.': 'bánh bột lọc',
        'Two pho noodle soups are here.': 'phở',
    }
    for sent, expected in plurals.items():
        assert expected in {h['name'] for h in core.parse_sentence_en(sent)}


def test_ground_deduplicates_vi_and_en_and_respects_top1_thr(monkeypatch):
    seen = []

    def fake_run(model_name, img_rgb, text, tokens_positive=None):
        seen.append((model_name, text, tokens_positive))
        boxes = np.array([[10.0, 10.0, 100.0, 100.0], [120.0, 10.0, 220.0, 100.0]], dtype=np.float32)
        scores = np.array([0.25, 0.45], dtype=np.float32)
        labels = np.array([0, 1], dtype=np.int64)
        return boxes, scores, labels

    monkeypatch.setattr(core, '_run', fake_run)
    img = _rgb()
    m_b3b = _model('B3b-EN-lr')

    ents_vi, items_vi = core.ground(img, m_b3b, 'Bên trái có phở, bên phải cũng có phở và đồ chấm.', thr=0.3, top1_thr=0.1)
    assert [e['name'] for e in ents_vi] == ['phở', 'đồ chấm']
    assert len(seen[-1][2]) == 2  # mỗi lớp 1 entity span list
    assert len(items_vi) == 2

    ents_en, _ = core.ground(
        img, m_b3b,
        'On the left is pho noodle soup, and on the right is pho noodle soup with dipping sauce.',
        thr=0.3, top1_thr=0.1,
    )
    assert [e['name'] for e in ents_en] == ['phở', 'đồ chấm']
    assert len(seen[-1][2][0]) == 2  # phở nhắc 2 lần -> 2 spans gộp chung 1 entity

    # top1_thr=0.3 phải lọc box điểm 0.25 của entity 0
    _, strict_items = core.ground(img, m_b3b, 'Phở và đồ chấm.', thr=0.3, top1_thr=0.3)
    assert [it['name'] for it in strict_items] == ['đồ chấm']


def test_nutrition_and_draw_edge_cases():
    nut = core.Nutrition()
    assert nut.kind('đồ chấm') == 'dip'
    assert nut.kind('phở') == 'bowl'
    assert nut.kind('rau sống') == 'side'
    assert nut.kind('cơm tấm') == 'plate'
    p1 = nut.portion('phở', [10, 10, 200, 180], (240, 320, 3))
    p2 = nut.portion('đồ chấm', [5, 5, 40, 40], (240, 320, 3))
    summary = nut.summarize([p1, p2])
    assert summary['kcal'] == round(p1['kcal'] + p2['kcal'], 1)

    img = _rgb(80, 60)
    empty_out = core.draw(img, [], [])
    assert empty_out.shape == img.shape
    np.testing.assert_array_equal(empty_out, img)

    items = [
        {'name': 'phở', 'box': [-50.0, -20.0, 500.0, 500.0], 'score': 0.91},
        {'name': 'bún đậu mắm tôm', 'box': [0.0, 0.0, 79.0, 59.0], 'score': 0.55},
    ]
    labels = ['#1 phở · 0,91', '#2 bún đậu mắm tôm · 0,55']
    drawn = core.draw(img, items, labels)
    assert drawn.shape == img.shape and drawn.dtype == np.uint8

    tiny = _rgb(3, 3)
    tiny_drawn = core.draw(tiny, [{'name': 'phở', 'box': [10, 10, 20, 20], 'score': 0.5}], ['#1 phở'])
    assert tiny_drawn.shape == tiny.shape


def test_local_path_resolution(tmp_path, monkeypatch):
    root_dir = tmp_path / 'remote'
    local_dir = tmp_path / 'local'
    src = root_dir / 'work_dirs' / 'w.pth'
    dst = local_dir / 'work_dirs' / 'w.pth'
    src.parent.mkdir(parents=True)
    dst.parent.mkdir(parents=True)
    src.write_bytes(b'remote-data')
    dst.write_bytes(b'remote-data')

    monkeypatch.setattr(core, 'ROOT', str(root_dir))
    monkeypatch.setattr(core, 'LOCAL_ROOT', str(local_dir))
    assert core.local_path(str(src)) == str(src)  # chưa có .sync_done -> không dùng

    (local_dir / '.sync_done').write_text('ok', encoding='utf-8')
    assert core.local_path(str(src)) == str(dst)

    dst.write_bytes(b'mismatch')
    assert core.local_path(str(src)) == str(src)  # lệch dung lượng -> quay về ổ gốc


# ───────────────────────────── vifood54_vlm ─────────────────────────────

def test_exact_class_vs_substring_leak():
    assert vlm_mod._exact_class('bánh tráng') == 'bánh tráng'
    assert vlm_mod._exact_class('  Rice   Paper ') == 'bánh tráng'
    assert vlm_mod._exact_class('nước chấm') == 'đồ chấm'
    assert vlm_mod._exact_class('cá tươi nhúng lẩu') is None
    # 'sườn nướng' không còn bị gộp vào 'heo quay' (tránh nhầm sườn của cơm tấm thành đĩa heo quay 602 kcal)
    assert 'sườn nướng' not in core.BY_NAME['heo quay']['aliases']
    assert core.parse_sentence('một miếng sườn nướng trên cơm tấm') == [{'surface': 'cơm tấm', 'name': 'cơm tấm', 'span': [26, 33]}]
    assert vlm_mod._to_class('sườn nướng') is None
    heo_line = next(line for line in vlm_mod.PROMPT.splitlines() if line.startswith('- heo quay '))
    assert 'sườn nướng' not in heo_line


def test_describe_promotes_exact_other_and_persists_disk_cache(tmp_path, monkeypatch):
    cache_file = tmp_path / 'vlm_cache.json'
    monkeypatch.setattr(vlm_mod, 'CACHE_PATH', str(cache_file))
    vlm_mod.clear_cache(disk=True)

    calls, asked = {'n': 0}, []

    class _FakeModels:
        def generate_content(self, **kwargs):
            calls['n'] += 1
            asked.append((kwargs['model'], kwargs['config'].get('thinking_config')))
            payload = {
                'dishes': [{'name': 'phở', 'count': '2 tô', 'position': 'chính giữa'}],
                'other': [
                    {'name_vi': 'bánh tráng', 'name_en': 'rice paper'},
                    {'name_vi': 'cá tươi nhúng lẩu', 'name_en': 'fresh fish slices'},
                ],
                'caption': 'Ở chính giữa có hai tô phở.',
                'caption_en': 'Two bowls of pho noodle soup are in the center.',
                'description': 'Bữa ăn có phở và đồ nhúng.',
            }
            return types.SimpleNamespace(text=json.dumps(payload, ensure_ascii=False))

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    fake_types = types.ModuleType('google.genai.types')
    fake_types.HttpOptions = lambda **kw: kw
    fake_types.GenerateContentConfig = lambda **kw: kw
    fake_types.AutomaticFunctionCallingConfig = lambda **kw: kw
    fake_types.ThinkingConfig = lambda **kw: kw
    fake_genai = types.ModuleType('google.genai')
    fake_genai.Client = _FakeClient
    fake_genai.types = fake_types
    fake_google = types.ModuleType('google')
    fake_google.__path__ = []
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, 'google', fake_google)
    monkeypatch.setitem(sys.modules, 'google.genai', fake_genai)
    monkeypatch.setitem(sys.modules, 'google.genai.types', fake_types)
    monkeypatch.setattr(vlm_mod, 'load_api_key', lambda: 'super-secret-api-key-test')

    img = _rgb(160, 120)
    r1 = vlm_mod.describe(img)
    assert calls['n'] == 1
    assert r1['cached'] is False
    assert r1['error'] is None
    names = [d['name'] for d in r1['dishes']]
    assert 'phở' in names and 'bánh tráng' in names
    assert r1['other'] == ['cá tươi nhúng lẩu']
    assert cache_file.is_file()
    raw_cache = cache_file.read_text(encoding='utf-8')
    assert 'super-secret-api-key-test' not in raw_cache

    # Xóa RAM cache, đọc lại từ đĩa -> không gọi lại Gemini
    vlm_mod.clear_cache(disk=False)
    r2 = vlm_mod.describe(img)
    assert calls['n'] == 1
    assert r2['cached'] is True
    assert {d['name'] for d in r2['dishes']} == {'phở', 'bánh tráng'}

    # Mặc định là 3.5 Flash-Lite; đổi sang Helium (mức suy luận LOW) thì hỏi lại, không lấy kết quả của model khác
    assert asked == [('gemini-3.5-flash-lite', None)] and r1['model'] == 'gemini-3.5-flash-lite'
    r3 = vlm_mod.describe(img, 'gemini-helium')
    assert calls['n'] == 2 and r3['cached'] is False and asked[-1] == ('gemini-helium', {'thinking_level': 'LOW'})
    # Mất kết nối: model chưa có kết quả thì dùng kết quả đã lưu của model khác
    monkeypatch.setattr(vlm_mod, 'load_api_key', lambda: None)
    assert vlm_mod.describe(img, 'gemini-3.6-flash')['cached'] is True
    vlm_mod.clear_cache(disk=True)


def test_describe_missing_key(monkeypatch):
    vlm_mod.clear_cache(disk=False)
    monkeypatch.setattr(vlm_mod, 'load_api_key', lambda: None)
    r = vlm_mod.describe(_rgb(80, 60))
    assert r['error']
    assert r['dishes'] == []
    assert r['other_open'] == []


def test_prepare_caption_vi_truncation_and_lint():
    cap, warns = vlm_mod.prepare_caption(
        'Món ăn rất thơm ngon và hấp dẫn. Bên trái có một tô phở.',
        dishes=[{'name': 'phở', 'count': 1, 'position': 'bên trái'},
                {'name': 'gỏi cuốn', 'count': 2, 'position': 'bên phải'}],
    )
    assert 'thơm ngon' not in cap
    assert 'phở' in cap and 'gỏi cuốn' in cap
    assert any('gỏi cuốn' in w for w in warns)

    # Double dot + nhiều câu dài hơn 250 token: không bị xóa trắng toàn bộ caption
    long_cap, long_warns = vlm_mod.prepare_caption(
        'Bên trái có một tô phở.. ' + ' '.join(['Ở góc bàn đặt một chiếc bát men trắng nhỏ.'] * 35),
        dishes=[{'name': 'phở', 'count': 1, 'position': 'bên trái'}],
    )
    assert long_cap
    assert 'phở' in long_cap
    assert vlm_mod._linter().n_tokens(long_cap) <= vlm_mod.MAX_TOKENS
    assert any('quá dài' in w for w in long_warns)


def test_prepare_caption_en_lint_and_missing_dish():
    cap, warns = vlm_mod.prepare_caption_en(
        'The meal looks delicious and cozy. A bowl of pho noodle soup is in the center. Sweet potato pieces sit nearby.',
        dishes=[{'name': 'phở', 'count': 1, 'position': 'chính giữa'},
                {'name': 'bánh tráng', 'count': 1, 'position': 'bên phải'}],
    )
    assert 'delicious and cozy' not in cap
    assert 'pho noodle soup' in cap
    assert 'rice paper' in cap
    assert 'Sweet potato' in cap
    assert any('bánh tráng' in w for w in warns)

    _, taste_warns = vlm_mod.prepare_caption_en('A delicious bowl of pho noodle soup is on the left.', dishes=[])
    assert any('delicious' in w for w in taste_warns)


# ───────────────────────────── app_vifood54 ─────────────────────────────

def _kcal(name, boxes, vi='', en=''):
    """Tổng kcal của các hộp (tọa độ theo phần trăm ảnh 1000 x 1000)."""
    items = [{'name': name, 'box': [v * 10 for v in b], 'score': 0.9} for b in boxes]
    return sum(p['kcal'] for p in core.Nutrition().portions(items, (1000, 1000, 3), (vi, en)))


def _grid(n, size=15):
    """n miếng xếp sát nhau như trên một đĩa."""
    s = size + 1
    return [[(k % 5) * s, (k // 5) * s, (k % 5) * s + size, (k // 5) * s + size] for k in range(n)]


def test_pieces_are_not_counted_as_whole_servings():
    db = core.Nutrition().db
    serving = {n: d['calories_kcal'] for n, d in db.items()}
    # đủ số cái của một khẩu phần thì ra đúng một khẩu phần, dù hộp to hay nhỏ
    for name, n in (('bánh khọt', 7), ('bánh bột lọc', 9), ('nem rán', 4), ('gỏi cuốn', 2), ('quẩy', 2), ('bánh căn', 12)):
        for size in (8, 15):
            assert _kcal(name, _grid(n, size)) == pytest.approx(serving[name], rel=0.01), name
    assert _kcal('bánh bèo', _grid(9), 'Chín đĩa nhỏ bánh bèo.') == pytest.approx(9 / 5.5 * serving['bánh bèo'], rel=0.01)
    # món bán theo cái: mỗi hộp một cái, chụp gần cũng không tăng
    assert _kcal('bánh mì', [[5, 5, 95, 95]]) == _kcal('bánh mì', [[5, 5, 20, 20]]) == serving['bánh mì']
    assert _kcal('bánh pía', _grid(6)) == 6 * serving['bánh pía']
    # số cái khớp trường serving của bảng dinh dưỡng
    for n, d in db.items():
        if 'pieces' in d:
            nums = [float(x) for x in re.findall(r'\d+', d['serving'].split('≈')[0])] or [1]
            assert d['piece_unit'] in d['serving'] or n == 'bánh căn', n
            assert d['pieces'] in (1, 2, 4) or n == 'bánh căn' or min(nums) <= d['pieces'] <= max(nums), n


def test_plates_and_pieces_are_told_apart():
    serving = {n: d['calories_kcal'] for n, d in core.Nutrition().db.items()}
    plate = [10, 10, 60, 60]
    # một hộp quanh cả đĩa: vẫn theo diện tích; câu nói rõ một chiếc thì tính một chiếc
    assert _kcal('bánh khọt', [plate]) == 1.5 * serving['bánh khọt']
    assert _kcal('bánh khọt', [plate], 'Một chiếc bánh khọt ở giữa.') == pytest.approx(serving['bánh khọt'] / 7, abs=0.1)
    # câu nói rõ là đĩa: mỗi hộp một đĩa
    two = [[0, 0, 30, 30], [50, 50, 80, 80]]
    assert _kcal('gỏi cuốn', two, 'Hai đĩa gỏi cuốn ở bàn.') == _kcal('gỏi cuốn', two, '', 'Two plates of fresh spring rolls.') == 2 * serving['gỏi cuốn']
    assert _kcal('gỏi cuốn', two, 'Hai cuốn gỏi cuốn ở bàn.') == serving['gỏi cuốn']
    # đĩa có hộp miếng bên trong: không tính hai lần
    inner = [[12, 12, 24, 24], [26, 12, 38, 24], [12, 26, 24, 38]]
    assert _kcal('bánh căn', [plate, inner[0]]) == _kcal('bánh căn', [plate])
    assert _kcal('bánh khọt', [plate, *inner]) == pytest.approx(3 / 7 * serving['bánh khọt'], abs=0.3)
    # ba cuốn lẻ và một đĩa đầy
    assert _kcal('nem rán', [[0, 0, 10, 10], [12, 0, 22, 10], [24, 0, 34, 10], [50, 50, 80, 80]]) == pytest.approx(1.75 * serving['nem rán'], abs=0.3)
    # tôm rời trong đĩa: gộp diện tích, không thành bốn nửa đĩa; hai tô phở vẫn là hai tô
    assert _kcal('tôm', _grid(4, 12)) == serving['tôm']
    assert _kcal('phở', two) == 2 * serving['phở']


def test_measure_words_in_caption():
    s = {n: d['calories_kcal'] for n, d in core.Nutrition().db.items()}
    k7, far = _grid(7), [[0, 0, 20, 20], [40, 0, 60, 20], [0, 40, 20, 60], [40, 40, 60, 60]]
    # câu nói một đĩa mà hộp là từng miếng: không quay lại lỗi 7 x nửa đĩa
    for vi, en in (('Một đĩa bánh khọt ở giữa, bảy chiếc.', ''), ('', 'A plate of mini crispy pancakes is in the center.'),
                   ('7 cái bánh khọt.', ''), ('Bảy phần bánh khọt.', ''), ('', 'Seven servings of mini crispy pancakes.')):
        assert _kcal('bánh khọt', k7, vi, en) == pytest.approx(s['bánh khọt'], rel=0.01), (vi, en)
    assert _kcal('bánh khọt', _grid(14, 12), 'Hai đĩa bánh khọt.') == pytest.approx(2 * s['bánh khọt'], rel=0.01)
    assert _kcal('tôm', _grid(8, 8), 'Một đĩa tôm.') == pytest.approx(s['tôm'], rel=0.01)
    # đĩa rời nhau: có câu hay không cũng tính theo đĩa
    plates = _kcal('bánh khọt', far, 'Bốn đĩa bánh khọt.')
    assert plates == 4 * s['bánh khọt'] == _kcal('bánh khọt', far) == _kcal('bánh khọt', far, 'Bốn phần bánh khọt.')
    # một đĩa đầy cạnh một miếng lẻ
    assert _kcal('nem rán', [[0, 0, 30, 30], [32, 0, 40, 8]]) == pytest.approx(1.25 * s['nem rán'], abs=0.3)
    # món bán theo cái: hai cái trên một khay là hai cái; lát cắt thì gộp lại
    assert _kcal('bánh xèo', [[0, 0, 70, 70], [2, 2, 34, 60], [36, 2, 68, 60]]) == 2 * s['bánh xèo']
    assert _kcal('bánh mì', _grid(5, 10), 'Năm lát bánh mì.') == pytest.approx(s['bánh mì'], rel=0.01) and _kcal('bánh mì', _grid(5, 10), 'Năm ổ bánh mì.') == 5 * s['bánh mì']
    # bánh bèo tính theo chén kể cả khi chỉ có một, hai chén
    assert _kcal('bánh bèo', _grid(2), 'Hai chén bánh bèo.') == pytest.approx(2 / 5.5 * s['bánh bèo'], abs=0.2)
    assert _kcal('bánh bèo', far[:3], 'Ba đĩa lớn bánh bèo.') == 3 * s['bánh bèo']


def test_nutrition_rows_add_up_to_total():
    boxes = [[0, 0, 200, 200], [5, 5, 60, 60], [65, 5, 120, 60], [5, 65, 60, 120]]
    items = [{'name': 'bánh khọt', 'box': b, 'score': 0.9} for b in boxes] + [{'name': 'bánh bèo', 'box': [210 + 30 * k, 0, 235 + 30 * k, 25], 'score': 0.9} for k in range(3)]
    page = app.nutrition_view(items, app.colors_for(i['name'] for i in items), (240, 320, 3))
    rows = [int(x) for x in re.findall(r"</small><b>(\d+)</b></div>", page)]
    assert len(rows) == 2 and f"<span class='hi n'>{sum(rows)}</span>" in page
    assert page.count('×3') == 2 and '×4' not in page  # hộp quanh đĩa không được đếm thành một cái bánh


def test_nutrition_view_says_what_is_not_counted():
    known, extra = {'name': 'canh', 'box': [0, 0, 100, 100], 'score': 0.9}, {'name': 'cơm <b>trắng', 'box': [150, 0, 250, 100], 'score': 0.8, 'open': True}
    page = app.nutrition_view([known, extra], app.colors_for(['canh', extra['name']]), (240, 320, 3))
    assert 'Chưa tính kcal của cơm &lt;b&gt;trắng' in page and "class='nt'" in page
    assert "class='nt'" not in app.nutrition_view([known], app.colors_for(['canh']), (240, 320, 3))
    only = app.nutrition_view([extra], app.colors_for([extra['name']]), (240, 320, 3))
    assert "<span class='hi n'>–</span>" in only and '>0<' not in only  # không có số liệu thì không ghi 0 kcal


def _clash_case(monkeypatch, joint):
    """Ảnh thịt kho + đậu cô ve: hộp điểm cao nhất của 'rau luộc' rơi vào đĩa thịt kho, đĩa rau thật đứng thứ hai.
    joint: điểm của (rau luộc, thịt kho) trên đĩa thịt kho khi hai tên nằm chung một prompt."""
    pork, greens, prompts = [0, 160, 285, 460], [109, 0, 410, 119], []

    def _run(m, im, text, tokens_positive=None):
        prompts.append(text)
        return np.array([pork, pork], dtype=float), np.array(joint), np.array([0, 1])

    monkeypatch.setattr(core, '_run', _run)
    known = vlm_mod.keep_counts([{'name': 'rau luộc', 'box': pork, 'score': 0.47}, {'name': 'rau luộc', 'box': greens, 'score': 0.40}],
                                [{'name': 'rau luộc', 'count': 1}])
    assert [i['box'] for i in known] == [pork]
    opens = [{'name': 'thịt kho tàu', 'box': [1, 160, 282, 456], 'score': 0.62, 'open': True}]
    extra = [{'name_vi': 'thịt kho tàu', 'name_en': 'Braised pork belly with eggs'}]
    out = core.settle_open(_rgb(), _model('B3b-EN-lr'), known, opens, extra)
    return {(i['name'], tuple(i['box'])) for i in out}, prompts, (tuple(pork), tuple(greens))


def test_settle_open_moves_loser_to_its_next_box(monkeypatch):
    out, prompts, (_, greens) = _clash_case(monkeypatch, [0.17, 0.46])
    assert out == {('thịt kho tàu', (1, 160, 282, 456)), ('rau luộc', greens)}
    assert prompts == [('boiled vegetables', 'braised pork belly with eggs')]  # một lượt, đủ tên hai bên


def test_settle_open_keeps_known_dish_despite_higher_open_score(monkeypatch):
    # Điểm riêng của món ngoài (0,62) cao hơn 0,47 nhưng thua khi chấm chung -> giữ món trong 54 lớp
    out, _, (pork, _) = _clash_case(monkeypatch, [0.57, 0.10])
    assert out == {('rau luộc', pork)}


def test_settle_open_without_overlap_does_not_run_detector(monkeypatch):
    monkeypatch.setattr(core, '_run', lambda *a, **kw: pytest.fail('không trùng hộp thì không cần chạy thêm'))
    a, b = {'name': 'phở', 'box': [0, 0, 50, 50], 'score': 0.9}, {'name': 'trứng hấp', 'box': [60, 60, 90, 90], 'score': 0.4, 'open': True}
    assert core.settle_open(_rgb(), _model('B3b-EN-lr'), [a], [b], [{'name_vi': 'trứng hấp', 'name_en': 'steamed egg'}]) == [a, b]


def _settle(monkeypatch, known, opens, joint):
    """joint: {tên: [(hộp, điểm)]} khi mọi tên nằm chung một prompt. -> {(tên, hộp)} sau khi phân xử."""
    names = list(dict.fromkeys([k['name'] for k in known] + [o['name'] for o in opens]))
    rows = [(b, s, names.index(n)) for n, v in joint.items() if n in names for b, s in v]
    monkeypatch.setattr(core, '_run', lambda *a, **kw: tuple(np.array(c) for c in zip(*rows)))
    extra = [{'name_vi': n, 'name_en': f'dish {n}'} for n in dict.fromkeys(o['name'] for o in opens)]
    return {(i['name'], tuple(i['box'])) for i in core.settle_open(_rgb(), _model('B3b-EN-lr'), known, opens, extra)}


def _it(name, box, score, **kw):
    return dict(name=name, box=box, score=score, **kw)


def test_settle_open_one_name_per_plate_with_several_open_dishes(monkeypatch):
    # Gemini tách nhiều thành phần của một đĩa: chỉ giữ món ngoài điểm chung cao nhất, không phụ thuộc điểm riêng
    p = [100, 100, 300, 230]
    joint = {'cơm tấm': [(p, 0.30)], 'sườn nướng': [(p, 0.35)], 'trứng ốp la': [(p, 0.05)]}
    for a, b in ((0.68, 0.60), (0.60, 0.68)):
        opens = [_it('sườn nướng', p, a, open=True), _it('trứng ốp la', p, b, open=True)]
        assert _settle(monkeypatch, [_it('cơm tấm', p, 0.49)], opens, joint) == {('sườn nướng', tuple(p))}


def test_settle_open_next_box_must_be_really_free(monkeypatch):
    a, b, c = [0, 0, 100, 100], [110, 0, 210, 100], [0, 120, 100, 220]
    pork = _it('thịt kho', a, 0.62, open=True)
    joint = {'rau luộc': [(a, 0.1), (b, 0.33)], 'thịt kho': [(a, 0.5)], 'trứng hấp': [(b, 0.30)]}
    greens = lambda *alt: [_it('rau luộc', a, 0.47, alt=[_it('rau luộc', x, 0.4) for x in alt])]
    # hộp kế tiếp đang có món ngoài khác -> bỏ qua, lấy hộp trống sau đó; món ngoài kia giữ nguyên
    egg = _it('trứng hấp', b, 0.55, open=True)
    assert _settle(monkeypatch, greens(b, c), [pork, egg], joint) == {('thịt kho', tuple(a)), ('trứng hấp', tuple(b)), ('rau luộc', tuple(c))}
    # hộp nằm lọt trong đĩa vừa thua, hoặc bao cả mâm: không phải hộp trống
    assert _settle(monkeypatch, greens([10, 10, 70, 70], [0, 0, 320, 240]), [pork], joint) == {('thịt kho', tuple(a))}


def test_open_dish_falls_back_to_free_plate(monkeypatch):
    """Số đo thật (cơm tấm Sài Gòn, 25/12): 'thịt kho tàu' 0,68 trên đĩa cơm tấm, 0,44 trên đĩa gà, 0,296 trên đúng đĩa thịt kho."""
    rice, chicken, pork = [57, 440, 653, 917], [366, 16, 750, 408], [0, 185, 270, 402]
    whole, low = [0, 0, 750, 967], [300, 100, 360, 170]
    known = [_it('cơm tấm', rice, 0.49), _it('gà quay', chicken, 0.40)]
    extra = [{'name_vi': 'thịt kho tàu', 'name_en': 'braised pork belly and eggs'}]

    def _run(m, im, text, tokens_positive=None):
        if len(text) == 1:
            rows = [(rice, 0.68, 0), (chicken, 0.44, 0), (whole, 0.298, 0), (pork, 0.296, 0), (low, 0.12, 0)]
        else:
            rows = [(rice, 0.57, 0), (chicken, 0.37, 1), (rice, 0.10, 2), (chicken, 0.18, 2)]
        return tuple(np.array(c) for c in zip(*rows))

    monkeypatch.setattr(core, '_run', _run)
    got = {(i['name'], tuple(i['box'])) for i in app._add_open(_rgb(), known, {'other_open': extra}, 0.3, _model('B3b-EN-lr'))}
    assert got == {('cơm tấm', tuple(rice)), ('gà quay', tuple(chicken)), ('thịt kho tàu', tuple(pork))}
    # ngưỡng cao hơn thì mức nới cũng cao theo; món đã có hộp đủ ngưỡng thì không nhận thêm hộp yếu
    assert len(app._add_open(_rgb(), known, {'other_open': extra}, 0.5, _model('B3b-EN-lr'))) == 2
    only = app._add_open(_rgb(), [], {'other_open': extra}, 0.6, _model('B3b-EN-lr'))
    assert [tuple(i['box']) for i in only] == [tuple(rice)]


def test_missing_portions_are_filled_up_to_gemini_count(monkeypatch):
    """Ảnh mẫu bánh xèo thật: Gemini đếm hai chiếc, chiếc bên trái chỉ được 0,29 nên trước đây bị bỏ."""
    right, left, tray, extra = [600, 400, 900, 800], [0, 200, 200, 500], [0, 0, 900, 900], [300, 0, 450, 150]

    def _run(m, im, text, tokens_positive=None):
        rows = [(right, 0.56, 0), (tray, 0.295, 0), (left, 0.29, 0), (extra, 0.22, 0), (left, 0.05, 0)]
        return tuple(np.array(c) for c in zip(*rows))

    monkeypatch.setattr(core, 'is_loaded', lambda name: True)
    monkeypatch.setattr(core, '_run', _run)
    vlm = _vlm(dishes=[{'name': 'bánh xèo', 'count': 2, 'position': '', 'raw': 'bánh xèo'}], other_open=[],
               caption='Hai chiếc bánh xèo nằm ở bên trái và bên phải.', caption_en='Two sizzling crepes are on the left and on the right.')
    boxes = lambda s: {tuple(i['box']) for i in s['items']}
    for model in ('B3b-EN-lr', 'B1-EN-lr'):
        st = app.locate(_rgb(1000, 1000), vlm, 0.3, _model(model))
        assert boxes(st) == {tuple(right), tuple(left)}  # hộp bao cả mâm và phần thứ ba không được nhận
        same, _ = app.run_recaption(app.shown_caption(st, 'en'), 'en', 0.3, _model(model), st, '')
        assert boxes(same) == boxes(st)  # khoanh lại không sửa câu: giữ nguyên
    one = app.locate(_rgb(1000, 1000), dict(vlm, dishes=[dict(vlm['dishes'][0], count=1)], caption='Một chiếc bánh xèo ở bên phải.',
                                            caption_en='A sizzling crepe is on the right.'), 0.3, _model('B3b-EN-lr'))
    assert boxes(one) == {tuple(right)}
    # người dùng gõ thêm món mà Gemini không thấy: vẫn phải đủ ngưỡng
    assert core.fill_free([], [_it('phở', left, 0.25)], {'bánh xèo': 2}) == []


def test_locate_does_not_label_pork_as_greens(monkeypatch):
    """Đi qua locate(): caption cho 'rau luộc' 0,47 trên đĩa thịt kho và 0,40 trên đĩa rau thật; Gemini gọi thêm thịt kho tàu."""
    pork, greens = [0, 160, 285, 460], [109, 0, 410, 119]

    def _run(m, im, text, tokens_positive=None):
        if tokens_positive is not None:
            rows = [(pork, 0.47, 0), (greens, 0.40, 0)]
        elif len(text) == 1:
            rows = [(pork, 0.62, 0)]
        else:
            rows = [(pork, 0.17, text.index('boiled vegetables')), (pork, 0.46, text.index('braised pork belly'))]
        return tuple(np.array(c) for c in zip(*rows))

    monkeypatch.setattr(core, 'is_loaded', lambda name: True)
    monkeypatch.setattr(core, '_run', _run)
    vlm = _vlm(dishes=[{'name': 'rau luộc', 'count': 1, 'position': 'phía trên', 'raw': 'rau luộc'}],
               other_open=[{'name_vi': 'thịt kho tàu', 'name_en': 'braised pork belly'}],
               caption='Một đĩa rau luộc nằm ở phía trên.', caption_en='A plate of boiled vegetables is at the top.')
    st = app.locate(_rgb(554, 554), vlm, 0.3, _model('B3b-EN-lr'))
    assert {(i['name'], tuple(i['box'])) for i in st['items']} == {('thịt kho tàu', tuple(pork)), ('rau luộc', tuple(greens))}


def test_input_validation_and_prep_image():
    with pytest.raises(gr.Error):
        app._need_image(None)
    assert app._clamp_thr('bad') == 0.3
    assert app._clamp_thr(9.5) == 0.95
    assert app._clamp_thr(-1.0) == 0.05
    assert len(app._clean_text('  ' + 'a' * 3000 + '  ')) == app.MAX_TEXT_LEN

    rgba_big = np.full((1200, 2400, 4), 200, dtype=np.uint8)
    out = app._prep_image(rgba_big, max_side=1600)
    assert out.shape == (800, 1600, 3) and out.dtype == np.uint8

    gray = np.full((40, 50), 128, dtype=np.uint8)
    assert app._prep_image(gray).shape == (40, 50, 3)


def test_ground_caption_fixes_and_od_routing(monkeypatch):
    seen = []

    def fake_ground(img, model_name, sentence, thr=0.3, top1_thr=0.1):
        seen.append((model_name, sentence, thr, top1_thr))
        return [{'name': 'bánh xèo', 'surface': 'sizzling crepe', 'span': [0, 14]}], [
            {'name': 'bánh xèo', 'surface': 'sizzling crepe', 'entity': 0, 'box': [10, 10, 100, 100], 'score': 0.88}
        ]

    monkeypatch.setattr(core, 'ground', fake_ground)
    img = _rgb()
    dishes = [{'name': 'bánh xèo', 'count': 1, 'position': 'chính giữa'}]
    m_b3b = _model('B3b-EN-lr')
    m_b1ft = _model('B1ft-EN-lr')

    # Caption EN thiếu đúng từ khóa EN nhưng vẫn phải ở nhánh EN, không ghép câu tiếng Việt
    cap, _, items, use_en = app._ground_caption(
        img, 'On the table is a golden crispy pancake.', dishes, 0.35, m_b3b, only_listed=True, top1_thr=0.35
    )
    assert use_en is True
    assert 'Có 1 phần' not in cap
    assert 'sizzling crepe' in cap
    assert seen[-1][3] == 0.35 and len(items) == 1

    # Mô hình chỉ học OD (B1ft-EN-lr) phải rút về prompt tên món chuẩn
    od_prompt, od_warns, _, _ = app._ground_caption(
        img, 'A long morphology description...', dishes, 0.3, m_b1ft, only_listed=True, top1_thr=0.3
    )
    assert od_prompt == 'sizzling crepe.'
    assert any('chỉ học OD' in w for w in od_warns)


XSS = '<script>alert(1)</script>'


def _mock_core(monkeypatch):
    monkeypatch.setattr(core, 'is_loaded', lambda name: True)
    monkeypatch.setattr(core, 'is_siglip_loaded', lambda: True)
    monkeypatch.setattr(core, 'detect', lambda im, m, thr=0.3: [{'name': 'phở', 'box': [10, 10, 150, 140], 'score': 0.82}])
    monkeypatch.setattr(core, 'detect_open', lambda *a, **kw: [])
    monkeypatch.setattr(
        core, 'ground',
        lambda im, m, s, thr=0.3, top1_thr=0.1: (
            [{'name': 'phở', 'surface': 'phở' if not core.is_english_text(s) else 'pho noodle soup', 'entity': 0, 'span': [0, 3]}],
            [{'name': 'phở', 'surface': 'phở', 'entity': 0, 'box': [10, 10, 150, 140], 'score': 0.85}],
        ),
    )


def _vlm(**kw):
    return dict({
        'dishes': [{'name': 'phở', 'count': 1, 'position': 'chính giữa', 'raw': 'phở'}],
        'other': [XSS], 'other_open': [{'name_vi': XSS, 'name_en': 'bad'}],
        'caption': f'Có một tô phở {XSS}.', 'caption_en': f'A bowl of pho noodle soup is in the center {XSS}.',
        'description': XSS, 'model': 'gemini-mock', 'ms': 12.0, 'cached': False, 'error': None,
    }, **kw)


def test_detect_flow(monkeypatch):
    img, m_b3b, m_b1 = _rgb(), _model('B3b-EN-lr'), _model('B1-EN-lr')
    _mock_core(monkeypatch)
    monkeypatch.setattr(vlm_mod, 'prepare_caption_en', lambda c, d=(): (c, []))

    # Tắt Gemini: không được gọi describe
    monkeypatch.setattr(vlm_mod, 'describe', lambda im, m=None: pytest.fail('đã tắt Gemini mà vẫn gọi'))
    st = app.run_detect(img, 0.3, m_b3b, '')
    assert [i['name'] for i in st['items']] == ['phở'] and st['caption'] == '' and 'không dùng Gemini' in st['meta']

    # Có Gemini; tên món mới và caption chứa <script> phải được thoát
    monkeypatch.setattr(vlm_mod, 'describe', lambda im, m=None: _vlm())
    monkeypatch.setattr(core, 'detect_open', lambda *a, **kw: [{'name': XSS, 'box': [160, 10, 300, 200], 'score': 0.6, 'open': True}])
    st = app.run_detect(img, 0.3, m_b3b)
    page = app.result_view(st)
    assert '<script>' not in page and '&lt;script&gt;' in page
    assert len(st['items']) == 2 and page.count("class='bx'") == 2 and page.count("class='row'") == 2
    kcal = app.NUTRITION.summarize([app.NUTRITION.portion('phở', [10, 10, 150, 140], img.shape)])['kcal']
    assert f"<span class='hi n'>{app.fmt_int(kcal)}</span>" in page  # món ngoài 54 lớp không cộng vào tổng
    assert app.LIMITS_TEXT in page and 'chỉ để tham khảo' in page  # góp ý GVHD: luôn nêu giới hạn
    monkeypatch.setattr(core, 'detect_open', lambda *a, **kw: [])

    # Mô hình chỉ học OD: caption rút về prompt tên món
    assert app.run_detect(img, 0.3, m_b1)['caption'] == 'pho noodle soup.'

    # Gemini lỗi: dùng prompt đủ 54 tên, vẫn có kết quả
    monkeypatch.setattr(vlm_mod, 'describe', lambda im, m=None: _vlm(error=f'429 {XSS}'))
    st = app.run_detect(img, 0.3, m_b3b)
    assert [i['name'] for i in st['items']] == ['phở'] and '<script>' not in app.result_view(st)

    # Khoanh lại theo câu sửa: không gửi lại ảnh, Gemini chỉ dịch sang ô còn lại
    monkeypatch.setattr(vlm_mod, 'describe', lambda im, m=None: pytest.fail('khoanh lại không được gửi lại ảnh'))
    monkeypatch.setattr(vlm_mod, 'translate', lambda t, to, known=(): dict(text='Có một tô phở.', other_open=[], error=None))
    st2, err = app.run_recaption('A bowl of pho noodle soup is here.', 'en', 0.3, m_b3b, st)
    assert st2['caption'] == 'A bowl of pho noodle soup is here.' and len(st2['items']) == 1
    assert st2['caption_vi'] == 'Có một tô phở.' and err is None
    page = app.result_view(st2)
    assert "data-l='vi'" in page and "data-l='en'" in page and page.index('Có một tô phở.') < page.index('A bowl of pho')
    with pytest.raises(gr.Error):
        app.run_recaption('   ', 'vi', 0.3, m_b3b, st)

    # Không có món nào
    assert 'Không thấy món' in app.result_view(dict(st, items=[]))


def test_open_dish_from_edited_caption():
    known = [{'name_vi': 'trứng cút kho', 'name_en': 'braised quail eggs'}]
    egg = 'A small bowl of braised quail eggs is in the bottom right corner, small brown quail eggs.'
    new = 'A small bowl of pickled eggplants (cà pháo) is in the bottom right corner, small round eggplants.'
    base = 'A plate of boiled vegetables is on the left.'
    ca = {'name_vi': 'cà pháo', 'name_en': 'pickled eggplants'}
    clean, opens = app._open_from_caption(f'{base} {egg} {new}', known)
    assert opens == [ca] + known and '(' not in clean and core.is_english(clean)
    assert app._open_from_caption(f'{base} {new}', known)[1] == [ca]  # xóa câu trứng cút thì không tìm trứng cút nữa
    assert app._open_from_caption(clean, known + [ca])[1] == known + [ca]  # sửa lần sau vẫn giữ nhãn tiếng Việt
    assert app._open_from_caption(base, [])[1] == []


def test_pair_captions(monkeypatch):
    egg = {'name_vi': 'trứng cút kho', 'name_en': 'braised quail eggs'}
    ca = {'name_vi': 'cà pháo', 'name_en': 'pickled eggplants'}
    st = dict(vlm={'other_open': [egg, ca]}, caption='A bowl of pho noodle soup is here.', caption_vi='Có một tô phở.', opens=[egg])
    sent = []

    def _tr(text, to, known=()):
        sent.append((text, to))
        return dict(text='A small bowl of pickled eggplants is here.' if to == 'en' else 'Có một chén cà pháo.', other_open=[ca], error=None)
    monkeypatch.setattr(vlm_mod, 'translate', _tr)
    # Không sửa gì: không gọi Gemini, không tìm lại món đã bị xóa khỏi câu
    assert app.shown_caption(st, 'vi') == 'Có một tô phở. Ngoài ra có trứng cút kho.'  # món câu bỏ sót vẫn hiện ra
    assert app.pair_captions(app.shown_caption(st, 'vi'), 'vi', st, 'x') == (st['caption_vi'], st['caption'], [egg], None) and not sent
    # Sửa ô nào thì dịch sang ô kia
    assert app.pair_captions('Một chén cà pháo.', 'vi', st, 'x') == ('Một chén cà pháo.', 'A small bowl of pickled eggplants is here.', [ca], None)
    assert app.pair_captions('A bowl of pickled eggplants is here.', 'en', st, 'x')[0] == 'Có một chén cà pháo.'
    assert [to for _, to in sent] == ['en', 'vi']
    # Tắt Gemini hoặc Gemini lỗi: vẫn khoanh được các món đã biết tên
    names = ('Tô phở và chén cà pháo.', 'pho noodle soup.', [ca])
    assert app.pair_captions(names[0], 'vi', st, '') == (*names, None) and len(sent) == 2
    monkeypatch.setattr(vlm_mod, 'translate', lambda *a: dict(text='', other_open=[], error='503'))
    assert app.pair_captions(names[0], 'vi', st, 'x') == (*names, '503')


PORK = {'name_vi': 'thịt kho tàu', 'name_en': 'braised pork belly with eggs'}
RICE = {'name_vi': 'cơm trắng', 'name_en': 'steamed white rice'}


def _meal():
    """Ảnh mâm cơm thật: Gemini liệt kê thịt kho tàu và cơm trắng nhưng câu mô tả chỉ nhắc canh và rau luộc."""
    return dict(vlm={'other_open': [PORK, RICE]}, opens=[PORK, RICE],
                caption='A bowl of clear vegetable soup is on the right, green leaves. A plate of boiled vegetables is at the top.',
                caption_vi='Một bát canh nằm ở bên phải, lá xanh. Một đĩa rau luộc nằm ở phía trên.')


@pytest.mark.parametrize('gemini', ['', 'x'])
def test_editing_a_word_keeps_unmentioned_open_dishes(monkeypatch, gemini):
    st, sent = _meal(), []

    def _tr(text, to, known=()):
        sent.append(text)
        return dict(text='A bowl of clear vegetable soup.' if to == 'en' else 'Một bát canh.', other_open=[], error=None)
    monkeypatch.setattr(vlm_mod, 'translate', _tr)
    en, vi = app.shown_caption(st, 'en'), app.shown_caption(st, 'vi')
    assert en.endswith('at the top. Also on the table: braised pork belly with eggs, steamed white rice.')
    assert vi.endswith('phía trên. Ngoài ra có thịt kho tàu, cơm trắng.')
    r_en = app.pair_captions(en.replace('green', 'dark green'), 'en', st, gemini)
    r_vi = app.pair_captions(vi.replace('lá xanh', 'lá xanh đậm'), 'vi', st, gemini)
    assert r_en[2] == [PORK, RICE] and r_vi[2] == [PORK, RICE]
    assert r_en[1] == st['caption'].replace('green', 'dark green')  # câu thêm không lọt vào câu đưa cho detector
    assert not any('Also on' in s or 'Ngoài ra' in s for s in sent) and len(sent) == (2 if gemini else 0)


def test_also_part_is_editable(monkeypatch):
    st = _meal()
    monkeypatch.setattr(vlm_mod, 'translate', lambda *a, **k: pytest.fail('chỉ xóa tên ở câu thêm thì không cần dịch'))
    for lang, name in (('vi', 'thịt kho tàu, '), ('en', 'braised pork belly with eggs, ')):
        assert app.pair_captions(app.shown_caption(st, lang).replace(name, ''), lang, st, 'x') == (st['caption_vi'], st['caption'], [RICE], None)
        assert app.pair_captions(st['caption_vi' if lang == 'vi' else 'caption'], lang, st, 'x')[2] == []  # xóa cả câu thêm
    # Viết lại cả câu: chỉ tìm những gì còn trong câu
    assert app.pair_captions('A bowl of clear vegetable soup is here.', 'en', st, '')[2] == []
    assert app.pair_captions('Chỉ còn một bát canh.', 'vi', st, '')[2] == []
    assert app.pair_captions('Ngoài ra có cơm trắng.', 'vi', st, '')[1:3] == ('', [RICE])
    # Gõ thêm tên lạ và tên trong 54 lớp vào câu thêm (ô Anh)
    _, en, opens, _ = app.pair_captions(app.shown_caption(st, 'en')[:-1] + ', pickled eggplants and pho noodle soup.', 'en', st, '')
    assert {'name_vi': 'pickled eggplants', 'name_en': 'pickled eggplants'} in opens and PORK in opens and RICE in opens
    assert 'pho noodle soup' in en and 'Also on' not in en


def _open(vi, en):
    return {'name_vi': vi, 'name_en': en}


def _names(r):
    return [o['name_vi'] for o in r[2]]


def test_also_part_rename_add_and_empty(monkeypatch):
    sent = []

    def _tr(text, to, known=()):
        sent.append(text)
        return dict(text='A bowl of clear vegetable soup. A plate of braised pork belly.', other_open=[_open('thịt kho tàu', 'braised pork belly')], error=None)
    monkeypatch.setattr(vlm_mod, 'translate', _tr)
    pork = _open('thịt kho', 'braised pork')
    st = dict(_meal(), vlm={'other_open': [pork, RICE]}, opens=[pork, RICE])
    # sửa tên trong câu thêm: tìm tên mới, bỏ tên cũ; món còn lại giữ nguyên
    r = app.pair_captions(app.shown_caption(st, 'vi').replace('thịt kho,', 'thịt kho tàu,'), 'vi', st, 'x')
    assert _names(r) == ['cơm trắng', 'thịt kho tàu'] and sent == [st['caption_vi'] + ' Có thêm thịt kho tàu.']
    # thêm món vào câu thêm ở ô Anh: tên lớp có 'and' không bị cắt, lượng từ không dính vào tên
    r = app.pair_captions(app.shown_caption(st, 'en')[:-1] + ', fresh herbs and greens, a bowl of pickled eggplants.', 'en', st, '')
    assert 'A serving of fresh herbs and greens is on the table. A bowl of pickled eggplants is on the table.' in r[1]
    assert set(_names(r)) == {'thịt kho', 'cơm trắng', 'pickled eggplants'}
    # xóa hết tên nhưng để lại cụm mở đầu: không lọt vào detector, không đổi câu mô tả
    for lang, lead in app._ALSO.items():
        for tail in ('', '.', ' .'):
            assert app.pair_captions(f"{st['caption_vi' if lang == 'vi' else 'caption']} {lead}{tail}", lang, st, '') == (st['caption_vi'], st['caption'], [], None)


def test_ingredient_listed_by_translation_is_not_a_dish(monkeypatch):
    # Gemini 3.5 Flash-Lite thật (25/12): dịch câu tả đĩa rau luộc rồi kê thêm 'đậu cô ve' thành món riêng, chiếm hộp rau luộc
    beans, ca = _open('đậu cô ve', 'green beans'), _open('cà pháo', 'pickled eggplants')
    en = 'A plate of boiled vegetables is at the top, neatly arranged green beans.'
    vi = 'Một đĩa rau luộc nằm ở phía trên, đậu cô ve xếp gọn.'
    st = dict(vlm={'other_open': [PORK]}, opens=[PORK], caption=en, caption_vi=vi)
    monkeypatch.setattr(vlm_mod, 'translate', lambda t, to, known=(): dict(
        text=t.replace(vi, en) if to == 'en' else vi, other_open=[beans, ca], error=None))
    assert _names(app.pair_captions(app.shown_caption(st, 'en').replace('at the top', 'on the left'), 'en', st, 'x')) == ['thịt kho tàu', 'cà pháo']
    assert _names(app.pair_captions(app.shown_caption(st, 'vi').replace('phía trên', 'bên trái'), 'vi', st, 'x')) == ['thịt kho tàu', 'cà pháo']
    # món riêng thật: có lượng từ, hoặc có câu riêng
    for text in ('Ở giữa có tô phở và một chén cà pháo.', 'Ở giữa có tô phở. Bên phải là cà pháo.'):
        assert app._own_dish(ca, ((text, 'vi'),), [PORK])
    assert not app._own_dish(_open('trứng', 'eggs'), (('Một đĩa thịt kho tàu ở giữa, trứng và nước màu nâu.', 'vi'),), [PORK])


def test_name_containing_class_name_is_not_repeated():
    bun_cha = _open('bún chả', 'grilled pork with rice noodles')
    st = dict(vlm={'other_open': [bun_cha]}, opens=[bun_cha], caption_vi='Một đĩa bún chả nằm ở chính giữa. Một chén đồ chấm nằm ở bên phải.',
              caption='A plate of grilled pork with rice noodles is in the center. A small bowl of dipping sauce is on the right.')
    for lang in ('vi', 'en'):
        text = app.shown_caption(st, lang)
        assert text == st['caption_vi' if lang == 'vi' else 'caption']
        assert app.pair_captions(text.replace('chính giữa', 'giữa').replace('center', 'middle'), lang, st, '')[2] == [bun_cha]


def test_caption_with_its_own_also_sentence_is_untouched(monkeypatch):
    monkeypatch.setattr(vlm_mod, 'translate', lambda t, to, known=(): dict(text='A bowl of pho noodle soup.', other_open=[], error=None, sent=sent.append(t)))
    sent, own = [], 'Một tô phở nằm ở bên trái. Ngoài ra có một bát cơm trắng đặt cạnh đĩa rau luộc.'
    st = dict(vlm={'other_open': [RICE, PORK]}, opens=[RICE, PORK], caption_vi=own, caption='A bowl of pho noodle soup is on the left.')
    text = app.shown_caption(st, 'vi')
    assert text == own + ' Ngoài ra có thịt kho tàu.'
    r = app.pair_captions(text.replace('Một tô', 'Có một tô'), 'vi', st, 'x')
    assert sent == [own.replace('Một tô', 'Có một tô')] and set(_names(r)) == {'cơm trắng', 'thịt kho tàu'}


def test_dish_deleted_in_one_box_leaves_the_other(monkeypatch):
    # Mô hình chỉ học OD: ô Anh là prompt tên món, nên thịt kho nằm ở câu thêm bên Anh nhưng nằm trong câu mô tả bên Việt
    st = dict(vlm={'other_open': [PORK]}, opens=[PORK], caption='boiled vegetables.',
              caption_vi='Một đĩa thịt kho tàu nằm ở bên trái. Một đĩa rau luộc nằm ở phía trên.')
    r = app.pair_captions('boiled vegetables.', 'en', st, '')
    assert r == ('Một đĩa rau luộc nằm ở phía trên.', 'boiled vegetables.', [], None)


def test_open_dish_gets_vietnamese_name_when_gemini_is_back(monkeypatch):
    ca_en, ca = _open('pickled eggplants', 'pickled eggplants'), _open('cà pháo', 'pickled eggplants')
    monkeypatch.setattr(core, 'is_loaded', lambda name: True)
    monkeypatch.setattr(core, 'ground', lambda *a, **kw: ([], []))
    monkeypatch.setattr(core, 'detect_open', lambda *a, **kw: [])
    monkeypatch.setattr(vlm_mod, 'translate', lambda *a, **kw: dict(text='Một chén cà pháo nhỏ.', other_open=[ca], error=None))
    st = dict(vlm=_vlm(other_open=[ca_en]), opens=[ca_en], caption='A small bowl of pickled eggplants is at the top.', caption_vi='',
              image=_rgb(), meta=['a', 'b', 'c'])
    new, _ = app.run_recaption(st['caption'].replace('small', 'tiny'), 'en', 0.3, _model('B3b-EN-lr'), st, 'x')
    assert new['opens'] == [ca] and new['vlm']['other_open'] == [ca] and app.shown_caption(new, 'vi') == 'Một chén cà pháo nhỏ.'


def test_long_caption_is_not_cut_when_unchanged(monkeypatch):
    monkeypatch.setattr(core, 'is_loaded', lambda name: True)
    monkeypatch.setattr(core, 'ground', lambda *a, **kw: ([], []))
    monkeypatch.setattr(core, 'detect_open', lambda *a, **kw: [])
    st = dict(_meal(), image=_rgb(), meta=['a', 'b', 'c'])
    st.update(vlm=_vlm(other_open=[PORK, RICE]), caption_vi='Một bát canh. ' + 'x' * (app.MAX_TEXT_LEN - 20))
    assert app.run_recaption(app.shown_caption(st, 'vi'), 'vi', 0.3, _model('B3b-EN-lr'), st, '')[0]['opens'] == [PORK, RICE]


def test_mentions_ignores_lookalikes():
    rice, com = {'name_vi': 'cơm trắng', 'name_en': 'white rice'}, {'name_vi': 'cơm', 'name_en': 'rice'}
    assert not app._mentions('A bowl of pho noodle soup, clear broth, white rice noodles.', rice, 'en')
    assert app._mentions('A small bowl of white rice is at the bottom.', rice, 'en')
    assert not app._mentions('Một đĩa cơm tấm ở giữa.', com, 'vi') and app._mentions('Một bát cơm ở giữa.', com, 'vi')
    assert not app._mentions('A bowl is in the top left corner.', {'name_vi': 'ngô', 'name_en': 'corn'}, 'en')


def test_recaption_never_sends_also_part_to_detector(monkeypatch):
    seen = []
    monkeypatch.setattr(core, 'is_loaded', lambda name: True)
    monkeypatch.setattr(core, 'ground', lambda im, m, s, thr=0.3, top1_thr=0.1: (seen.append(s) or [], []))
    monkeypatch.setattr(core, 'detect_open', lambda im, m, extra, *a, **kw: [
        _it(o['name_vi'], [10 + 90 * i, 10, 80 + 90 * i, 90], 0.6, open=True) for i, o in enumerate(extra)])
    st = dict(_meal(), image=_rgb(), meta=['a', 'b', 'c'])
    st['vlm'] = _vlm(other_open=[PORK, RICE])
    for text in (app.shown_caption(st, 'en'), app.shown_caption(st, 'en').replace('green', 'dark green')):
        new, err = app.run_recaption(text, 'en', 0.3, _model('B3b-EN-lr'), st, '')
        assert err is None and {i['name'] for i in new['items']} == {'thịt kho tàu', 'cơm trắng'}
        assert 'Also on' not in seen[-1] and 'Also on the table: braised pork' in app.result_view(new)


def test_translate_checks_language_and_filters_classes(monkeypatch):
    vlm_mod.clear_cache()
    rows = [{'name_vi': 'cà pháo', 'name_en': 'pickled eggplants'}, {'name_vi': 'phở', 'name_en': 'pho noodle soup'}, 'món lạ']
    monkeypatch.setattr(vlm_mod, '_ask', lambda c, chain: ({'text': 'A bowl of pho noodle soup.', 'other': rows}, chain[0], None))
    r = vlm_mod.translate('Một tô phở.', 'en')
    assert r['error'] is None and r['other_open'] == rows[:1]
    monkeypatch.setattr(vlm_mod, '_ask', lambda c, chain: ({'text': 'A small bowl.', 'other': []}, chain[0], None))
    assert vlm_mod.translate('A bowl.', 'vi')['error']  # đòi tiếng Việt mà nhận tiếng Anh
    # Gemini thật có lúc để sót tên Anh trong bản tiếng Việt
    prompts = []
    monkeypatch.setattr(vlm_mod, '_ask', lambda c, chain: (prompts.append(c[0]) or {
        'text': 'Bên phải có một tô clear vegetable soup. Boiled vegetables ở phía trên, cạnh steamed white rice.', 'other': []}, chain[0], None))
    r = vlm_mod.translate('A bowl of clear vegetable soup.', 'vi', [{'name_vi': 'cơm trắng', 'name_en': 'steamed white rice'}])
    assert r['text'] == 'Bên phải có một tô canh. Rau luộc ở phía trên, cạnh cơm trắng.' and 'ĐÚNG tên tiếng Việt' in prompts[0]
    assert '- dipping sauce = đồ chấm\n' in prompts[0] and '- đồ chấm (' in vlm_mod._translate_prompt('x', 'en', [])
    vlm_mod.clear_cache()


def test_translated_caption_always_has_a_measure_word():
    m = vlm_mod._add_measure
    assert m('On the right is a clear vegetable soup with green broth.') == 'On the right is a bowl of clear vegetable soup with green broth.'
    assert m('Boiled vegetables are at the top. The dipping sauce is on the left.') == \
        'A serving of boiled vegetables are at the top. A small bowl of dipping sauce is on the left.'
    assert m('Two pho noodle soups are in the center.') == 'Two bowls of pho noodle soups are in the center.'
    for ok in ('A bowl of clear vegetable soup is on the right.', 'Two plates of boiled vegetables are at the top.',
               'A small plate of fresh herbs and greens is here, next to grilled fish.', 'A bowl of braised pork is here.', ''):
        assert m(ok) == ok


def test_detect_events(monkeypatch):
    _mock_core(monkeypatch)
    monkeypatch.setattr(vlm_mod, 'prepare_caption_en', lambda c, d=(): (c, []))
    monkeypatch.setattr(vlm_mod, 'describe', lambda im, m=None: _vlm(other=[], other_open=[]))
    steps = list(app.on_detect(_rgb(), 0.3, _model('B3b-EN-lr'), 'gemini-helium'))
    assert "class='scan'" in steps[0][0] and steps[1][1] == 'Khoanh món' and "class='ds'" in steps[-1][0]
    assert all(s[3] is None or s[3] == gr.skip() for s in steps)  # ô ảnh được xóa để nhận ảnh kế tiếp

    # Lỗi giữa chừng: quay về màn bắt đầu rồi mới báo lỗi, không lộ chi tiết
    monkeypatch.setattr(core, 'ground', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('CUDA bí mật')))
    gen, last = app.on_detect(_rgb(), 0.3, _model('B3b-EN-lr'), 'gemini-helium'), None
    with pytest.raises(gr.Error) as e:
        for last in gen:
            pass
    assert 'Mâm này' in last[0] and 'CUDA' not in str(e.value)


def test_ground_and_ov(monkeypatch):
    img, m_b3b = _rgb(), _model('B3b-EN-lr')
    _mock_core(monkeypatch)
    q, page = app.on_find(f'Ở giữa có tô phở {XSS}.', 0.35, m_b3b, img)
    assert '<script>' not in q + page and '&lt;script&gt;' in q and '<mark' in q and page.count("class='bx'") == 1

    # Món có trong câu nhưng không khoanh được thì gạch
    monkeypatch.setattr(core, 'ground', lambda im, m, s, thr=0.3, top1_thr=0.1: (
        [{'name': 'phở', 'surface': 'phở', 'span': [0, 3]}], []))
    assert "class='miss'" in app.on_find('Phở', 0.35, m_b3b, img)[0]
    monkeypatch.setattr(core, 'ground', lambda im, m, s, thr=0.3, top1_thr=0.1: ([], []))
    with pytest.raises(gr.Error):
        app.on_find('Pizza phô mai', 0.35, m_b3b, img)
    with pytest.raises(gr.Error):
        app.on_find('Tô phở', 0.35, m_b3b, None)

    det = [{'name': 'mì Quảng', 'box': [1, 1, 90, 90], 'score': 0.5}]
    sig = [{'name': 'cao lầu', 'box': [1, 1, 90, 90], 'score': 0.4}]
    monkeypatch.setattr(core, 'OV_MODELS', {'OV-test: x': {}})
    monkeypatch.setattr(core, 'detect_ov', lambda im, m, thr=0.3: (det, sig))
    page, _ = app.on_ov(img, 0.3, 'OV-test: x')
    assert 'mì Quảng<b>' in page and 'cao lầu<b>' in page and '0,608' in page
    with pytest.raises(gr.Error):
        app.on_ov(img, 0.3, 'không có')


def test_dictionary_and_assets():
    assert len(app.DISHES) == 54 and sum(d['new'] for d in app.DISHES) == 8
    page = app.dish_view(app.DISHES)
    assert page.count("data-act='dish'") == 54
    with open(os.path.join(app.UI, 'dish_photos.json'), encoding='utf-8') as f:
        assert set(json.load(f)) == set(core.CLASS_NAMES)
    assert 'https://fonts' not in app.HEAD and app.HEAD.count('font/woff2') == 8  # chạy được khi không có internet
    boxes = [{'name': 'phở', 'box': [i, i, i + 40, i + 40], 'score': 0.5} for i in range(5)]
    assert app.photo(_rgb(), boxes).count("class='tg off'") == 4  # nhiều hộp cùng món: chỉ một nhãn


def test_locate_uses_caption_en_without_forcing_unmentioned_dishes(monkeypatch):
    seen_caps = []
    _mock_core(monkeypatch)

    def fake_ground(im, m, s, thr=0.3, top1_thr=0.1):
        seen_caps.append(s)
        return [{'name': 'cơm tấm', 'surface': 'broken rice', 'entity': 0, 'span': [0, 11]}], [
            {'name': 'cơm tấm', 'surface': 'broken rice', 'entity': 0, 'box': [10, 10, 150, 140], 'score': 0.85},
            {'name': 'món ăn khác', 'surface': 'other dish', 'entity': 1, 'box': [160, 10, 260, 120], 'score': 0.5},
        ]

    monkeypatch.setattr(core, 'ground', fake_ground)
    m_b3b = _model('B3b-EN-lr')
    img = _rgb()

    # caption_en đã nhắc cơm tấm & gà quay -> KHÔNG tự chèn câu cho thịt bò / heo quay / cua có dư trong dishes
    vlm = _vlm(
        dishes=[
            {'name': 'cơm tấm', 'count': 1, 'position': 'chính giữa', 'raw': 'cơm tấm'},
            {'name': 'gà quay', 'count': 1, 'position': 'phía trên', 'raw': 'gà quay'},
            {'name': 'thịt bò', 'count': 2, 'position': 'bên trái', 'raw': 'thịt bò'},
            {'name': 'heo quay', 'count': 2, 'position': 'phía trên', 'raw': 'sườn nướng'},
            {'name': 'cua', 'count': 1, 'position': 'chính giữa', 'raw': 'cua'},
            {'name': 'món ăn khác', 'count': 1, 'position': 'bên trái', 'raw': 'món ăn khác'},
        ],
        other=['thịt kho tàu'],
        other_open=[{'name_vi': 'thịt kho tàu', 'name_en': ''}],  # thiếu name_en -> không dùng được cho model EN
        caption='Một đĩa cơm tấm và thịt gà quay.',
        caption_en='A plate of broken rice is in the center with brown roasted chicken and a grilled pork rib.',
    )
    st = app.locate(img, vlm, 0.3, m_b3b)
    assert 'sliced beef' not in seen_caps[-1] and 'roast pork' not in seen_caps[-1] and 'whole crab' not in seen_caps[-1]
    assert 'broken rice' in seen_caps[-1] and 'roasted chicken' in seen_caps[-1]
    assert st['caption'] == seen_caps[-1]
    # other_open thiếu name_en trên model EN -> không loại nhầm box catch_all
    assert any(i['name'] == 'món ăn khác' for i in st['items'])

    # caption_en không nhắc tên lớp chuẩn nào (và không có other_open dùng được) -> vẫn fallback bổ sung từ dishes
    vlm_empty = _vlm(
        dishes=[{'name': 'bánh xèo', 'count': 1, 'position': 'chính giữa', 'raw': 'bánh xèo'}],
        other=[], other_open=[],
        caption='Một chiếc bánh vàng giòn.',
        caption_en='A golden crispy pancake is in the center.',
    )
    st_fb = app.locate(img, vlm_empty, 0.3, m_b3b)
    assert 'sizzling crepe' in seen_caps[-1] and 'sizzling crepe' in st_fb['caption']
