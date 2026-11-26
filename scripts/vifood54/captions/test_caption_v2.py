#!/usr/bin/env python3
"""Test phần CPU của caption_v2.py (không cần GPU / VLM):  python scripts/vifood54/captions/test_caption_v2.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import caption_v2 as C  # noqa: E402  (đặt VIFOOD_LANG=en)

CLASSES = C.load_taxonomy()
ID = {c['name']: c['id'] for c in CLASSES}
FILT = C.CaptionFilter(CLASSES)


def make_row():
    pho, herbs, sauce = ID['pho noodle soup'], ID['fresh herbs and greens'], ID['dipping sauce']
    inst = [{'bbox': [100, 150, 500, 550], 'label': pho}, {'bbox': [600, 100, 900, 350], 'label': herbs},
            {'bbox': [650, 500, 750, 590], 'label': sauce}, {'bbox': [800, 500, 900, 590], 'label': sauce}]
    row = {'filename': 'x.jpg', 'width': 1000, 'height': 600, 'detection': {'instances': inst}}
    desc = {'filename': 'x.jpg', 'model': 'A', 'dishes': {
        str(pho): {'container': 'bowl', 'colors': ['light brown broth', 'white flat noodles', 'broth'],
                   'components': ['chopped green onions', 'thin beef slices', 'purple unicorn horn'],
                   'arrangement': 'topped with herbs', 'box': inst[0]['bbox']},
        str(herbs): {'container': 'basket', 'colors': ['dark green leaves'], 'components': ['white bean sprouts'],
                     'arrangement': '', 'box': inst[1]['bbox']},
        str(sauce): {'error': 'json'}},
        'scene': {'surface': 'dark wooden table', 'utensils': ['wooden chopsticks'], 'other_objects': ['glass of water'],
                  'background': ''}}
    ver = {'filename': 'x.jpg', 'model': 'B', 'dishes': {
        str(pho): {'light brown broth': True, 'white flat noodles': 0.9, 'broth': True, 'chopped green onions': 0.31,
                   'thin beef slices': True, 'purple unicorn horn': 0.29, 'topped with herbs': True},
        str(herbs): {'dark green leaves': True, 'white bean sprouts': False}},
        'scene': {'dark wooden table': True, 'wooden chopsticks': True, 'glass of water': False}}
    return row, desc, ver


def test_rules():
    assert not C.rule_keep('arrangement', 'cut into thick slices')  # chép ví dụ prompt món
    assert not C.rule_keep('colors', 'green') and not C.rule_keep('colors', 'blue and white')
    assert C.rule_keep('colors', 'white with blue floral pattern') and C.rule_keep('colors', 'red broth')
    assert not C.rule_keep('components', 'brown') and C.rule_keep('components', 'bean sprouts')
    assert C.rule_keep('other_objects', 'glass of water')  # ví dụ prompt cảnh: giữ, để kiểm chứng/audit quyết
    assert not C.rule_keep('components', 'white bowl') and C.rule_keep('components', 'banana leaf')  # đồ đựng
    assert not C.rule_keep('arrangement', 'mound') and not C.rule_keep('arrangement', 'arranged')
    assert not C.rule_keep('arrangement', 'mixed in') and C.rule_keep('arrangement', 'wrapped')
    assert C.rule_keep('arrangement', 'topped with herbs')
    assert not C.rule_keep('appearance', 'fresh and vibrant') and not C.rule_keep('components', 'red tablecloth')
    assert not C.rule_keep('arrangement', 'mixed and layered') and not C.rule_keep('arrangement', 'randomly placed in pot')
    assert C.rule_keep('arrangement', 'stacked in a circular pattern')
    assert not C.rule_keep('components', 'blue rim') and not C.rule_keep('components', 'green food')
    assert not C.rule_keep('other_objects', 'bowl with soup') and C.rule_keep('other_objects', 'glass of water')
    assert C.ruled(['brown liquid', 'brown liquid'], 'colors') == ['brown liquid']
    assert C.plural_name('cao lau noodles') and not C.plural_name('pho noodle soup') and not C.plural_name('grass')
    assert not C.rule_keep('colors', 'reddish-brown') and not C.rule_keep('colors', 'green, brown')
    assert not C.rule_keep('colors', 'silver') and not C.rule_keep('appearance', 'grilled')
    assert C.rule_keep('appearance', 'charred grill marks') and not C.rule_keep('toppings', 'grated parmesan cheese')


def test_compose():
    row, desc, ver = make_row()
    r = C.compose_row(row, desc, ver, CLASSES, FILT, 140)
    cap = r['caption']
    assert 'unicorn' not in cap and 'bean sprouts' not in cap and 'glass of water' not in cap, cap  # bị kiểm chứng loại
    assert 'a large bowl of pho noodle soup' in cap and 'two small bowls of dipping sauce' in cap, cap
    assert 'The pho noodle soup is to the left of the fresh herbs and greens.' in cap, cap
    assert set(r['gt']) == FILT.dishes_in(cap)
    assert 'broth and' not in cap and ', broth' not in cap, cap
    assert r['n_claim'] == 12 and r['n_kept'] == 9, (r['n_claim'], r['n_kept'])
    assert any('lỗi JSON' in i for i in r['issues']) and r['status'] == 'flagged'
    assert all(s.endswith('.') for s in r['sentences']) and ' '.join(r['sentences']) == cap
    return r


def test_new_fields():
    row, desc, ver = make_row()
    pho = str(ID['pho noodle soup'])
    desc['dishes'][pho].update(appearance=['glossy fat on broth', 'boiled'], toppings=['fried shallots', 'thin beef slices'])
    ver['dishes'][pho].update({'glossy fat on broth': 0.8, 'fried shallots': 0.6})
    ver['scene']['dark wooden table'] = 0.4  # dưới ngưỡng cảnh 0.5
    cap = C.compose_row(row, desc, ver, CLASSES, FILT, 170)['caption']
    assert 'Visible on it: glossy fat on broth.' in cap and 'boiled' not in cap, cap
    assert 'It is topped with fried shallots.' in cap and 'table' not in cap, cap  # topping trùng chi tiết bị bỏ
    short = C.compose_row(row, desc, ver, CLASSES, FILT, 30)  # cắt ngắn: vẫn đủ câu giới thiệu cả 3 món
    assert set(short['gt']) == FILT.dishes_in(short['caption']), short['caption']


def test_rewrite_check():
    src = test_compose()['caption']
    gt = {'pho noodle soup', 'fresh herbs and greens', 'dipping sauce'}
    assert C.stem('sliced') == C.stem('slices') == C.stem('slicing') and C.stem('topped') == C.stem('top')
    good = src.replace('There is', 'Sitting there is').replace('It shows', 'Inside, it shows')
    assert C.check_rewrite(src, good, gt, FILT) is None, C.check_rewrite(src, good, gt, FILT)
    assert C.check_rewrite(src, good + ' A lime wedge sits nearby.', gt, FILT).startswith('thêm từ mới')
    assert C.check_rewrite(src, good.replace('pho noodle soup', 'beef noodles'), gt, FILT) == 'tên món khác nhãn'
    assert C.check_rewrite(src, good + ' It looks delicious.', gt, FILT).startswith('từ suy đoán')
    dup = good + ' ' + ' '.join(good.split()[:8])
    assert C.check_rewrite(src, dup, gt, FILT) == 'lặp câu', C.check_rewrite(src, dup, gt, FILT)
    half = ' '.join(src.split()[:len(src.split()) // 2]) + ' pho noodle soup fresh herbs and greens dipping sauce.'
    assert C.check_rewrite(src, half, gt, FILT).startswith('rơi chi tiết')


def test_cleaner():
    cl = C.PhraseCleaner(CLASSES)
    assert cl.clean(' Sliced Green Onions. ') == 'sliced green onions'
    assert cl.clean('delicious golden crust') is None            # hương vị
    assert cl.clean('probably fish sauce') is None                # suy đoán
    assert cl.clean('side of dipping sauce') is None              # tên món
    assert cl.clean('a b c d e f g h i') is None and cl.clean(None) is None and cl.clean('none') is None
    assert cl.clean_list(['red chili', 'red chili', 5, 'lime wedge'], 5) == ['red chili', 'lime wedge']
    assert cl.clean_list(['noodles, red sauce', 'tied with strings; wrapped in leaves'], 5) == [
        'noodles', 'red sauce', 'tied with strings', 'wrapped in leaves']
    assert cl.clean('red sauce in a small bowl') == 'red sauce' and cl.clean('nothing visible') is None


def test_translate_protect():
    r = test_compose()
    name_vi = {c['name']: c['name_vi'] for c in CLASSES}
    masked, table = C.protect(r['sentences'], name_vi, FILT)
    assert 'pho noodle soup' not in ' '.join(masked) and '[[0]]' in masked[0], masked
    assert 'phở' in table and 'rau sống' in table and 'đồ chấm' in table
    assert C.restore(['Ở giữa có một tô [[0]].'], table) == [f'Ở giữa có một tô {table[0]}.']
    assert C.restore(['[[9]]'], table) is None

    class Fake:  # model giả: trả đúng số câu, giữ placeholder
        def ask(self, images, text, max_new_tokens=0):
            lines = [l.split('. ', 1)[1] for l in text.splitlines() if l[:1].isdigit()]
            return json.dumps(['VI: ' + l for l in lines], ensure_ascii=False)

    vi = C.translate_row(Fake(), r['sentences'], name_vi, FILT)
    assert vi and len(vi) == len(r['sentences']) and 'phở' in vi[0], vi

    class Bad(Fake):  # làm mất placeholder -> phải bị từ chối
        def ask(self, images, text, max_new_tokens=0):
            return json.dumps(['x'] * len([l for l in text.splitlines() if l[:1].isdigit()]))

    assert C.translate_row(Bad(), r['sentences'], name_vi, FILT) is None


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
    print(test_compose()['caption'])
