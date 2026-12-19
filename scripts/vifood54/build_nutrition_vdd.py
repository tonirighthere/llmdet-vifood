"""Dựng nutrition_vifood54.json mới đối chiếu với CSDL Bảng thành phần thực phẩm Việt Nam (Viện Dinh dưỡng).

Đầu vào: nin_foods.json (API công khai của cổng tra cứu VDD, 853 thực phẩm, giá trị / 100 g phần ăn được),
         nutrition_old.json (file đang dùng). Đầu ra: nutrition_vifood54_new.json, DOI_CHIEU_DINH_DUONG.md.
Giá trị 1 khẩu phần = giá trị / 100 g × khối lượng khẩu phần (g) / 100. Khối lượng khẩu phần là giả định của nhóm.
"""
import json
import sys

NIN_URL = 'https://viendinhduong.vn/vi/cong-cu-va-tien-ich/gia-tri-dinh-duong-thuc-pham'
ACCESS = '19/12/2026'
SOURCE = ('Viện Dinh dưỡng Quốc gia – Bộ Y tế, CSDL tra cứu Bảng thành phần thực phẩm Việt Nam '
          f'({NIN_URL}, truy cập {ACCESS})')

# lớp -> (mức khớp, mã VDD, khối lượng khẩu phần g, mô tả khẩu phần, ghi chú đối chiếu)
# mức: 'mon' = trùng món, 'thucpham' = lớp là thực phẩm có trong bảng, 'gan' = món gần nhất (khác công thức),
#      'khong' = không có trong bảng -> giữ giá trị cũ, estimated
MAP = {
    'bánh bèo':        ('mon', '15002', 200, '1 đĩa (5–6 chén nhỏ) ≈ 200 g', ''),
    'bánh bột lọc':    ('mon', '15003', 200, '1 đĩa (8–10 cái) ≈ 200 g', ''),
    'bánh chưng':      ('mon', '15006', 150, '1/8 cái vừa ≈ 150 g', ''),
    'bánh cuốn':       ('mon', '15010', 300, '1 đĩa ≈ 300 g', 'VDD: Bánh cuốn nóng nhân thịt'),
    'bánh đúc':        ('mon', '15014', 300, '1 bát ≈ 300 g', 'VDD: Bánh đúc nóng'),
    'bánh giò':        ('mon', '15017', 150, '1 cái ≈ 150 g', ''),
    'bánh mì':         ('mon', '15024', 180, '1 ổ ≈ 180 g', 'VDD: Bánh mỳ patê'),
    'bún đậu mắm tôm': ('mon', '15036', 400, '1 mẹt vừa ≈ 400 g', 'VDD: Bún đậu (chưa tính mắm tôm chấm)'),
    'cháo lòng':       ('mon', '15042', 500, '1 tô ≈ 500 g', ''),
    'cơm chiên':       ('mon', '15056', 300, '1 đĩa ≈ 300 g', 'VDD: Cơm rang'),
    'nem rán':         ('mon', '15063', 120, '1 đĩa 4 cuốn ≈ 120 g', ''),
    'phở':             ('mon', '15065', 500, '1 tô ≈ 500 g', 'VDD: Phở bò chín'),
    'xôi':             ('mon', '15073', 200, '1 gói ≈ 200 g', 'VDD: Xôi xéo'),
    'bún tươi':        ('thucpham', '1020', 150, '1 đĩa ≈ 150 g', ''),
    'chả giò':         ('thucpham', '7069', 100, '100 g thái lát', 'lớp chả giò của ViFood-54 là giò lụa; VDD: Giò lụa, chín'),
    'nem chua':        ('thucpham', '7073', 100, '4–5 chiếc nhỏ ≈ 100 g', ''),
    'quẩy':            ('thucpham', '1014', 60, '2 thanh ≈ 60 g', 'VDD: Bánh quẩy'),
    'tôm':             ('thucpham', '8051002', 120, '1 đĩa ≈ 120 g bóc vỏ', 'VDD: Tôm biển, luộc'),
    'cua':             ('thucpham', '8033', 250, '1 con vừa ≈ 250 g phần ăn được', 'VDD: Cua bể, tươi'),
    'mực':             ('thucpham', '8040003', 150, '1 đĩa ≈ 150 g', 'VDD: Mực tươi, hấp'),
    'ốc':              ('thucpham', '8041', 100, '1 đĩa ≈ 100 g thịt ốc', 'VDD: Ốc bươu, tươi'),
    'ngao sò':         ('thucpham', '8066', 120, '1 tô ≈ 120 g thịt', 'VDD: Ngao biển trắng'),
    'gà luộc':         ('thucpham', '7106002', 150, '1 đĩa ≈ 150 g', 'VDD: Thịt gà ta, lườn, đùi, luộc'),
    'thịt bò':         ('thucpham', '7094003', 120, '1 đĩa ≈ 120 g', 'VDD: Thịt bò, bắp, hấp'),
    'rau luộc':        ('thucpham', '4083002', 150, '1 đĩa ≈ 150 g', 'VDD: Rau muống, luộc (đại diện)'),
    'rau sống':        ('gan', '4069', 100, '1 rổ ≈ 100 g', 'VDD: Rau diếp (xà lách), tươi – đại diện cho rổ rau sống nhiều loại'),
    'bún riêu':        ('gan', '15035', 550, '1 tô ≈ 550 g', 'món gần: VDD "Bún cua" (bún riêu cua kiểu Bắc)'),
    'bún thịt nướng':  ('gan', '15034', 400, '1 tô ≈ 400 g', 'món gần: VDD "Bún chả" (bún + thịt lợn nướng)'),
    'bánh tét':        ('gan', '15006', 150, '2 khoanh ≈ 150 g', 'món gần: VDD "Bánh chưng" (cùng nếp, đỗ xanh, thịt mỡ)'),
    'heo quay':        ('gan', '7086', 150, '1 đĩa ≈ 150 g', 'món gần: VDD "Thịt lợn nửa nạc nửa mỡ, nướng" (chưa tính bì giòn)'),
    'cá chiên':        ('gan', '8024008', 150, '1 khúc ≈ 150 g', 'món gần: VDD "Cá rô phi, chiên giòn" (loài cá thực tế khác nhau)'),
}
KHONG = ['bánh canh', 'bánh căn', 'bánh khọt', 'bánh pía', 'bánh tráng', 'bánh xèo', 'bún bò Huế', 'bún mắm', 'canh',
         'cao lầu', 'cơm tấm', 'gỏi', 'gỏi cuốn', 'hàu', 'hủ tiếu', 'lẩu', 'mì Quảng', 'súp cua', 'rau xào', 'đồ chấm',
         'gà quay', 'món tráng miệng', 'món ăn khác']
LEVEL_VI = {'mon': 'trùng món', 'thucpham': 'thực phẩm', 'gan': 'món gần', 'khong': 'không có trong bảng'}


def main(nin_path, old_path, out_json, out_md):
    nin = {f['code']: f for f in json.load(open(nin_path, encoding='utf-8'))['data']}
    old = json.load(open(old_path, encoding='utf-8'))
    dishes = old['dishes']
    assert set(MAP) | set(KHONG) == set(dishes) and not set(MAP) & set(KHONG), \
        sorted(set(dishes) ^ (set(MAP) | set(KHONG)))
    rows = []
    for name, e in dishes.items():
        e = dict(e)
        before = (e['calories_kcal'], e['protein_g'], e['carbs_g'], e['fat_g'])
        if name in MAP:
            lvl, code, grams, serving, note = MAP[name]
            f = nin[code]
            nu = {x['key']: x['value'] for x in f['nutrition']}
            per = {'kcal': f['energy'], 'protein_g': nu.get('protein') or 0.0,
                   'fat_g': nu.get('total-lipid-fat') or 0.0, 'carbs_g': nu.get('carbohydrate-by-difference') or 0.0}
            k = grams / 100
            e.update(serving=serving, calories_kcal=round(per['kcal'] * k), protein_g=round(per['protein_g'] * k, 1),
                     carbs_g=round(per['carbs_g'] * k, 1), fat_g=round(per['fat_g'] * k, 1),
                     estimated=(lvl == 'gan'),
                     source={'match': LEVEL_VI[lvl], 'nin_code': code, 'nin_name': f['name_vi'], 'per_100g': per,
                             'serving_g': grams, 'note': note, 'ref': SOURCE})
        else:
            lvl = 'khong'
            e.update(estimated=True, source={'match': LEVEL_VI[lvl], 'note': 'không có trong Bảng thành phần thực phẩm '
                     'Việt Nam', 'ref': None})
        dishes[name] = e
        after = (e['calories_kcal'], e['protein_g'], e['carbs_g'], e['fat_g'])
        rows.append((name, lvl, e['source'], before, after))
    old['_notes'] = [
        'Khóa = tên lớp ViFood-54 (taxonomy.json). Giá trị cho 1 khẩu phần `serving`.',
        f'Nguồn: {SOURCE}. Giá trị gốc tính trên 100 g phần ăn được (source.per_100g, mã số source.nin_code).',
        'Giá trị 1 khẩu phần = giá trị/100 g × source.serving_g/100; khối lượng khẩu phần (serving_g) là ước lượng của nhóm.',
        'source.match: "trùng món" | "thực phẩm" = lấy trực tiếp; "món gần" = món tương đương gần nhất trong bảng '
        '(estimated=true); "không có trong bảng" (estimated=true).',
        'allergens: BẢN NHÁP suy từ thành phần điển hình, chưa đối chiếu nguồn và chưa có người duyệt; danh sách rỗng '
        '= chưa xác định được, KHÔNG có nghĩa là không có chất gây dị ứng.',
    ]
    json.dump(old, open(out_json, 'w', encoding='utf-8', newline='\n'), ensure_ascii=False, indent=2)

    order = {'mon': 0, 'thucpham': 1, 'gan': 2, 'khong': 3}
    L = ['# Đối chiếu bảng dinh dưỡng ViFood-54 với Bảng thành phần thực phẩm Việt Nam', '',
         f'Nguồn: {SOURCE}. Giá trị gốc tính trên 100 g phần ăn được; giá trị 1 khẩu phần = giá trị/100 g × khối lượng '
         'khẩu phần / 100. **Khối lượng khẩu phần là ước lượng của nhóm**, không lấy từ bảng.', '',
         '| Mức khớp | Số lớp |', '|---|---|']
    for lv in order:
        L.append(f'| {LEVEL_VI[lv]} | {sum(1 for r in rows if r[1] == lv)} |')
    L += ['', '| Lớp | Mức khớp | Mã VDD – tên trong bảng | kcal/100 g | Khẩu phần (g) | kcal cũ → mới | Đạm g cũ → mới | Ghi chú |',
          '|---|---|---|---:|---:|---:|---:|---|']
    for name, lvl, src, b, a in sorted(rows, key=lambda r: (order[r[1]], r[0])):
        if lvl == 'khong':
            L.append(f'| {name} | {LEVEL_VI[lvl]} | — | — | — | {b[0]} (giữ) | {b[1]} (giữ) | chưa có nguồn |')
        else:
            L.append(f"| {name} | {LEVEL_VI[lvl]} | {src['nin_code']} – {src['nin_name']} | {src['per_100g']['kcal']} | "
                     f"{src['serving_g']} | {b[0]} → {a[0]} | {b[1]} → {a[1]} | {src['note']} |")
    open(out_md, 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
    for name, lvl, src, b, a in rows:
        if lvl != 'khong' and b[0] and abs(a[0] - b[0]) / b[0] > 0.3:
            print(f'lệch >30%: {name}: {b[0]} -> {a[0]} kcal')


if __name__ == '__main__':
    main(*sys.argv[1:5])
