#!/usr/bin/env python3
"""Kiểm thử tự động cho ViFood-54 demo (core, VLM cache/lint, xử lý và HTML của 4 trang)."""
import json
import os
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

    # Mặc định là Helium ở mức suy luận LOW; đổi model thì hỏi lại, không lấy kết quả của model khác
    assert asked == [('gemini-helium', {'thinking_level': 'LOW'})] and r1['model'] == 'gemini-helium'
    r3 = vlm_mod.describe(img, 'gemini-3.5-flash-lite')
    assert calls['n'] == 2 and r3['cached'] is False and asked[-1] == ('gemini-3.5-flash-lite', None)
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
    assert app.pair_captions(st['caption_vi'], 'vi', st, 'x') == (st['caption_vi'], st['caption'], [egg], None) and not sent
    # Sửa ô nào thì dịch sang ô kia
    assert app.pair_captions('Một chén cà pháo.', 'vi', st, 'x') == ('Một chén cà pháo.', 'A small bowl of pickled eggplants is here.', [ca], None)
    assert app.pair_captions('A bowl of pickled eggplants is here.', 'en', st, 'x')[0] == 'Có một chén cà pháo.'
    assert [to for _, to in sent] == ['en', 'vi']
    # Tắt Gemini hoặc Gemini lỗi: vẫn khoanh được các món đã biết tên
    names = ('Tô phở và chén cà pháo.', 'pho noodle soup.', [ca])
    assert app.pair_captions(names[0], 'vi', st, '') == (*names, None) and len(sent) == 2
    monkeypatch.setattr(vlm_mod, 'translate', lambda *a: dict(text='', other_open=[], error='503'))
    assert app.pair_captions(names[0], 'vi', st, 'x') == (*names, '503')


def test_translate_checks_language_and_filters_classes(monkeypatch):
    vlm_mod.clear_cache()
    rows = [{'name_vi': 'cà pháo', 'name_en': 'pickled eggplants'}, {'name_vi': 'phở', 'name_en': 'pho noodle soup'}, 'món lạ']
    monkeypatch.setattr(vlm_mod, '_ask', lambda c, chain: ({'text': 'A bowl of pho noodle soup.', 'other': rows}, chain[0], None))
    r = vlm_mod.translate('Một tô phở.', 'en')
    assert r['error'] is None and r['other_open'] == rows[:1]
    assert vlm_mod.translate('A bowl.', 'vi')['error']  # đòi tiếng Việt mà nhận tiếng Anh
    vlm_mod.clear_cache()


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
