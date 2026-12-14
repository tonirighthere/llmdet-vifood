"""G4.1 bán tự động — mô tả 8 món novel bằng CHỮ: từ khóa tìm ảnh nguồn mở và định nghĩa hình ảnh cho VLM sàng lọc.

Giao thức OV: chỉ dùng kiến thức chung viết thành chữ. KHÔNG dùng ảnh novel của ViFood-54, KHÔNG dùng mô hình đã học
nhãn novel (vd. SigLIP v3 fine-tune trên ViFood) để chọn ảnh D2 — nếu dùng sẽ lộ nhãn novel vào dữ liệu train OV.
Tên khóa = thư mục ASCII trong clean_crawl.NOVEL.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Dish:
    name: str                                   # tên hiển thị cho VLM (EN, kèm tên Việt không dấu)
    look: str                                   # đặc điểm NHÌN THẤY được
    queries: tuple[str, ...]                    # từ khóa tìm ở nguồn mở (Việt có dấu, không dấu, Anh)
    confusables: tuple[tuple[str, str], ...]    # (tên, đặc điểm phân biệt) món dễ nhầm


DISHES: dict[str, Dish] = {
    'banh_gio': Dish(
        'banh gio (Vietnamese pyramid rice dumpling)',
        'pyramid-shaped dumpling wrapped in banana leaves; opened, it shows soft white translucent rice-flour dough '
        'with a filling of minced pork and wood ear mushroom, sometimes a quail egg',
        ('bánh giò', 'banh gio', 'banh gio Vietnam', 'Vietnamese pyramid rice dumpling', 'bánh giò lá chuối'),
        (('banh te', 'long thin cylinder of rice dough wrapped in dark green leaves'),
         ('zongzi / banh chung', 'glutinous rice grains clearly visible, square or tied bundle'),
         ('banh bot loc', 'small chewy clear tapioca dumplings, shrimp visible through the dough'))),
    'banh_pia': Dish(
        'banh pia (Vietnamese flaky pia pastry)',
        'round, flat, palm-sized pastry with many thin paper-like flaky layers; pale golden top, often a red stamp; '
        'cut open it shows mung bean paste, durian paste and/or a salted egg yolk',
        ('bánh pía', 'banh pia', 'banh pia Soc Trang', 'pia cake Vietnam', 'bánh pía sầu riêng'),
        (('mooncake', 'thick molded cake with a deep decorative pattern on a glossy brown top'),
         ('banh bao', 'soft white steamed bun, smooth surface, no flaky layers'),
         ('croissant or puff pastry', 'crescent or rectangular shape, Western bakery style'))),
    'cao_lau': Dish(
        'cao lau (Hoi An noodles)',
        'bowl of thick, chewy, slightly square noodles with a yellow-brown tint, topped with slices of char siu or '
        'roast pork, fresh greens and herbs, bean sprouts and square crispy fried crackers; very little broth',
        ('cao lầu', 'cao lau', 'cao lau Hoi An', 'cao lầu Hội An', 'Hoi An noodles pork'),
        (('mi Quang', 'flat wide yellow rice noodles in a shallow pool of broth, peanuts, shrimp, quail egg, '
                      'a large sesame rice cracker sheet'),
         ('pho or bun', 'thin white rice noodles in a lot of clear broth'),
         ('stir-fried egg noodles', 'thin wavy wheat noodles fried with vegetables'))),
    'com_tam': Dish(
        'com tam (Vietnamese broken rice plate)',
        'plate of broken rice (short fractured grains) usually with a caramelized grilled pork chop, shredded pork '
        'skin, a slice of steamed egg-pork meatloaf with a yellow top, sometimes a fried egg, scallion oil, '
        'pickled carrot/daikon, cucumber, and a small bowl of fish sauce',
        ('cơm tấm', 'com tam', 'com tam suon', 'cơm tấm sườn bì chả', 'Vietnamese broken rice pork chop'),
        (('plain rice plate', 'normal long whole rice grains with meat on the side'),
         ('fried rice', 'rice stir-fried and mixed with ingredients, golden or brown grains'),
         ('xoi (sticky rice)', 'glossy sticky glutinous rice in a mound or leaf'))),
    'nem_chua': Dish(
        'nem chua (Vietnamese fermented pork)',
        'small pink or pinkish-red blocks or cylinders of fermented raw pork, with visible bits of pork skin, garlic '
        'and chili slices; often wrapped in banana or guava leaves or in plastic, sometimes unwrapped on a plate',
        ('nem chua', 'nem chua Thanh Hoa', 'Vietnamese fermented pork', 'nem chua lá ổi', 'fermented pork roll Vietnam'),
        (('nem nuong', 'brown grilled pork sausage on skewers or patties'),
         ('cha lua', 'smooth pale pork roll cut into round slices with a banana-leaf rim'),
         ('lap xuong', 'dark red Chinese sausage with white fat dots'))),
    'sup_cua': Dish(
        'sup cua (Vietnamese crab soup)',
        'thick, glossy, starch-thickened soup in a small bowl, with shredded crab meat, ribbons of egg, sometimes '
        'quail egg, mushroom, corn or orange crab roe; topped with cilantro, scallion and black pepper',
        ('súp cua', 'sup cua', 'súp cua Sài Gòn', 'Vietnamese crab soup', 'sup cua trung cut'),
        (('rice porridge (chao)', 'rice grains clearly visible in the soup'),
         ('creamy corn soup', 'opaque smooth yellow soup, Western style'),
         ('hot and sour soup', 'dark brown broth with tofu strips'))),
    'oc': Dish(
        'oc (Vietnamese sea snail dish)',
        'cooked snails in spiral or conical shells (sea snails, apple snails, periwinkles), boiled, stir-fried with '
        'tamarind, garlic, butter or coconut, or grilled with scallion oil; usually piled on a plate with dipping '
        'sauce, herbs and toothpicks',
        ('ốc luộc', 'ốc xào', 'ốc hương', 'oc Saigon snails', 'Vietnamese snail dish', 'ốc len xào dừa'),
        (('clams or cockles', 'two-part hinged shells (bivalves)'),
         ('mussels', 'black oblong hinged shells'),
         ('live snails, not food', 'snail in nature or garden, not cooked'))),
    'quay': Dish(
        'quay (fried dough sticks, youtiao)',
        'two parallel strips of fried dough joined lengthwise, golden-brown, long, airy and crispy; whole or cut into '
        'pieces, often served with pho, porridge or soy milk',
        ('quẩy', 'dầu cháo quẩy', 'giò cháo quẩy', 'youtiao', 'Vietnamese fried dough sticks'),
        (('banh tieu', 'round flat hollow fried bread with sesame seeds'),
         ('churros', 'ridged star-shaped sticks coated with sugar'),
         ('banh ran / sesame balls', 'round fried balls covered with sesame'))),
}
