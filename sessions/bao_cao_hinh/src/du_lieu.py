"""Hình 3.1 (ảnh mẫu có hộp bao) và Hình 3.2 (cặp món dễ nhầm) từ nhãn train của ViFood-54."""
import json, os, random, sys
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = "/mnt/atin_t2/tuan/SoPSoP"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FONT = "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"
PALETTE = ["#D62728", "#1F77B4", "#2CA02C", "#FF7F0E", "#9467BD", "#17BECF", "#E377C2", "#8C564B"]


def load(split="train"):
    rows = [json.loads(l) for l in open(f"{ROOT}/grounding_data/vifood54/annotations/{split}_od.jsonl", encoding="utf8")]
    return rows


def draw_boxes(row, size=640, min_font=24, insts=None, colors=None):
    im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, row["filename"]))).convert("RGB")
    s = size / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, max(min_font, size // 30))
    insts = insts if insts is not None else row["detection"]["instances"]
    cats = sorted({i["category"] for i in insts})
    col = colors or {c: PALETTE[k % len(PALETTE)] for k, c in enumerate(cats)}
    for i in sorted(insts, key=lambda i: -(i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1])):
        x1, y1, x2, y2 = [v * s for v in i["bbox"]]
        c = col[i["category"]]
        d.rectangle([x1, y1, x2, y2], outline=c, width=max(3, size // 200))
        t = i.get("text", i["category"])
        l, tp, r, b = d.textbbox((0, 0), t, font=font)
        tw, th = r - l + 8, b - tp + 8
        ty = y1 - th if y1 - th >= 0 else y1
        tx = min(max(0, x1), im.width - tw)
        d.rectangle([tx, ty, tx + tw, ty + th], fill=c)
        d.text((tx + 4, ty + 4 - tp), t, fill="white", font=font)
    return im


def pad_square(im, size):
    bg = Image.new("RGB", (size, size), "white")
    bg.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return bg


def grid(tiles, ncol, gap=12):
    w, h = tiles[0].size
    nrow = (len(tiles) + ncol - 1) // ncol
    sheet = Image.new("RGB", (ncol * w + (ncol - 1) * gap, nrow * h + (nrow - 1) * gap), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % ncol) * (w + gap), (k // ncol) * (h + gap)))
    return sheet


def hinh_3_1(names=None, seed=7):
    rows = load("train")
    by = {os.path.basename(r["filename"]): r for r in rows}
    if names is None:
        rnd = random.Random(seed)
        multi = [r for r in rows if 4 <= len(r["detection"]["instances"]) <= 8
                 and len({i["category"] for i in r["detection"]["instances"]}) >= 3]
        close = [r for r in rows if 1 <= len(r["detection"]["instances"]) <= 2]
        pick = rnd.sample(multi, 8) + rnd.sample(close, 4)
    else:
        pick = [by[n] for n in names]
    for r in pick:
        print(os.path.basename(r["filename"]), [i["category"] for i in r["detection"]["instances"]])
    tiles = [pad_square(draw_boxes(r, 640), 640) for r in pick]
    return grid(tiles, 3 if names else 4)


def crop_of(row, inst, size=360):
    im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, row["filename"]))).convert("RGB")
    x1, y1, x2, y2 = inst["bbox"]
    return ImageOps.fit(im.crop((x1, y1, x2, y2)), (size, size), Image.LANCZOS)


def crops_for(cls, n, seed, rows, skip=()):
    rnd = random.Random(seed)
    c = []
    for r in rows:
        for k, i in enumerate(r["detection"]["instances"]):
            x1, y1, x2, y2 = i["bbox"]
            w, h = x2 - x1, y2 - y1
            if i["category"] == cls and min(w, h) >= 180 and 0.6 <= w / h <= 1.7:
                c.append((r, i, f"{os.path.basename(r['filename'])}#{k}"))
    c.sort(key=lambda t: t[2])
    rnd.shuffle(c)
    c = [t for t in c if t[2] not in skip]
    return c[:n]


def hinh_3_3(pairs, seed=3, n=2, chosen=None, size=360):
    rows = load("train")
    font = ImageFont.truetype(FONT, 30)
    strips = []
    for a, b in pairs:
        tiles = []
        for cls in (a, b):
            if chosen and cls in chosen:
                all_c = {t[2]: t for t in crops_for(cls, 10**6, seed, rows)}
                cs = [all_c[k] for k in chosen[cls]]
            else:
                cs = crops_for(cls, n, seed, rows)
            print(cls, [t[2] for t in cs])
            for r, i, _ in cs:
                t = crop_of(r, i, size)
                d = ImageDraw.Draw(t)
                l, tp, rr, bb = d.textbbox((0, 0), cls, font=font)
                d.rectangle([0, 0, rr - l + 16, bb - tp + 14], fill="#222222")
                d.text((8, 7 - tp), cls, fill="white", font=font)
                tiles.append(t)
        strips.append(grid(tiles, len(tiles), gap=8))
    W = max(s.width for s in strips)
    sheet = Image.new("RGB", (W, sum(s.height for s in strips) + 14 * (len(strips) - 1)), "white")
    y = 0
    for s in strips:
        sheet.paste(s, (0, y)); y += s.height + 14
    return sheet


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "explore31":
        hinh_3_1(seed=int(sys.argv[2])).save("/tmp/bc_n3/explore31.jpg", quality=80)
    elif mode == "explore33":
        hinh_3_3([("bánh chưng", "bánh tét"), ("mì Quảng", "cao lầu"), ("bánh căn", "bánh khọt")],
                 seed=int(sys.argv[2]), n=4, size=240).save("/tmp/bc_n3/explore33.jpg", quality=80)
    elif mode == "final":
        im = hinh_3_1(names=[
            "bun_au_mam_tom_multi_dish_00020.jpg",
            "srcB_87_jpg.rf.079d7f22fb75eab53e5da6cdcf179650.jpg",
            "srcB_19_jpg.rf.ad363335f86b9152c36572879ad959df.jpg",
            "srcB_418_jpg.rf.a65b003927a51699d8e6b0bda821f8a6.jpg",
            "srcB_565_jpg.rf.b663942f2d7e588ef24f559f1aa8a9bf.jpg",
            "srcB_203_jpg.rf.e8a8a3ff627c673effe6d41620930ccb.jpg"])
        im.save(os.path.join(OUT, "hinh_3_1_anh_mau_hop_bao.jpg"), quality=92)
        chosen = {
            "bánh chưng": ["srcB_394_jpg.rf.4aa180ba380ae48196c7e1b470f779ff.jpg#3", "srcB_412_jpg.rf.e54c199165e404491a85d2d7edcad176.jpg#0"],
            "bánh tét": ["srcB_589_jpg.rf.1661ef6738c255744c5b6051269eedb7.jpg#0", "srcB_270_jpg.rf.9c5b61fb08558d1458d45c89e44267d4.jpg#1"],
            "mì Quảng": ["mi_quang_multi_dish_00019.jpg#0", "srcB_186_jpg.rf.6874406615b6d432937c5a78487f46b3.jpg#3"],
            "cao lầu": ["cao_lau_detail_00088.jpg#1", "cao_lau_multi_dish_00015.jpg#0"],
            "bánh căn": ["srcB_51_jpg.rf.9742b86106656d03d90f5a0243e82762.jpg#0", "srcB_462_jpg.rf.32a50df444f2a1ba28a8fbb155829a9d.jpg#5"],
            "bánh khọt": ["banh_khot_detail_00070.jpg#1", "banh_khot_detail_00002.jpg#1"],
        }
        im = hinh_3_3([("bánh chưng", "bánh tét"), ("mì Quảng", "cao lầu"), ("bánh căn", "bánh khọt")], chosen=chosen)
        im.save(os.path.join(OUT, "hinh_3_2_cap_mon_de_nham.jpg"), quality=92)
