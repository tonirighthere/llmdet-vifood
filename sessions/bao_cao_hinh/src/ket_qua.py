"""Hình 5.5 (kết quả định tính của B1-EN-lr trên tập test) và Hình 5.3 (ví dụ pseudo-box)."""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont, ImageOps
from du_lieu import ROOT, OUT, FONT, PALETTE, grid, pad_square

D = f"{ROOT}/grounding_data/vifood54"
THR = 0.3


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def vi_names():
    lm = json.load(open(f"{D}/annotations/label_map.json", encoding="utf8"))
    return {int(k): v for k, v in lm.items()}


def load_test():
    coco = json.load(open(f"{D}/annotations_en/instances_test.json"))
    gts = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gts.setdefault(a["image_id"], []).append((a["category_id"], [x, y, x + w, y + h]))
    imgs = {i["id"]: i for i in coco["images"]}
    return imgs, gts


def analyse(preds, gts):
    """Mỗi ảnh: số GT đúng lớp, GT bị gọi sai lớp, GT bị sót, dự đoán thừa (score >= THR)."""
    res = {}
    for p in preds:
        g = gts.get(p["img_id"], [])
        det = [(l, b, s) for l, b, s in zip(p["labels"], p["boxes"], p["scores"]) if s >= THR]
        used, ok, wrong, miss = set(), 0, [], []
        for c, gb in g:
            best, bi = 0, -1
            for k, (l, b, s) in enumerate(det):
                v = iou(gb, b)
                if v > best:
                    best, bi = v, k
            if best >= 0.5:
                used.add(bi)
                if det[bi][0] == c:
                    ok += 1
                else:
                    wrong.append((c, det[bi][0], gb))
            else:
                miss.append((c, gb))
        res[p["img_id"]] = dict(n=len(g), ncls=len({c for c, _ in g}), ok=ok, wrong=wrong, miss=miss,
                                extra=len(det) - len(used), det=det, file=p["file"])
    return res


def label(d, x, y, t, fill, font, W, fg="white"):
    l, tp, r, b = d.textbbox((0, 0), t, font=font)
    tw, th = r - l + 8, b - tp + 8
    ty = y - th if y - th >= 0 else y
    tx = min(max(0, x), W - tw)
    d.rectangle([tx, ty, tx + tw, ty + th], fill=fill)
    d.text((tx + 4, ty + 4 - tp), t, fill=fg, font=font)


def dashed_rect(d, box, color, width=4, dash=14):
    x1, y1, x2, y2 = box
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        n = max(1, int(((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5 // dash))
        for k in range(0, n, 2):
            d.line([ax + (bx - ax) * k / n, ay + (by - ay) * k / n,
                    ax + (bx - ax) * min(k + 1, n) / n, ay + (by - ay) * min(k + 1, n) / n], fill=color, width=width)


def tile(info, a, names, size=640, show_gt_err=True):
    im = ImageOps.exif_transpose(Image.open(f"{D}/images/vifood/{a['file']}")).convert("RGB")
    s = size / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 24)
    cats = sorted({l for l, _, _ in a["det"]})
    col = {c: PALETTE[k % len(PALETTE)] for k, c in enumerate(cats)}
    for l, b, sc in sorted(a["det"], key=lambda t: -(t[1][2] - t[1][0]) * (t[1][3] - t[1][1])):
        bb = [v * s for v in b]
        d.rectangle(bb, outline=col[l], width=4)
        label(d, bb[0], bb[1], f"{names[l]} {sc:.2f}".replace(".", ","), col[l], font, im.width)
    if show_gt_err:
        for c, pl, gb in a["wrong"]:
            bb = [v * s for v in gb]
            dashed_rect(d, bb, "#FFE600")
            label(d, bb[0], min(bb[3], im.height), f"nhãn đúng: {names[c]}", "#FFE600", font, im.width, fg="black")
        for c, gb in a["miss"]:
            bb = [v * s for v in gb]
            dashed_rect(d, bb, "#FFE600")
            label(d, bb[0], min(bb[3], im.height), f"bỏ sót: {names[c]}", "#FFE600", font, im.width, fg="black")
    return pad_square(im, size)


def explore(kind, start=0, n=12):
    names = vi_names()
    imgs, gts = load_test()
    res = analyse(json.load(open("/tmp/bc_n3/preds_b1lr.json")), gts)
    sq = lambda i: abs(imgs[i]["width"] - imgs[i]["height"]) < 0.1 * imgs[i]["width"]
    if kind == "good":
        ids = [i for i, a in res.items() if a["n"] >= 3 and a["ncls"] >= 2 and a["ok"] == a["n"] and a["extra"] == 0 and sq(i)]
    else:
        ids = [i for i, a in res.items() if a["n"] >= 2 and (a["wrong"] or a["miss"]) and a["extra"] <= 1 and sq(i)
               and len(a["wrong"]) + len(a["miss"]) <= 2]
    ids = sorted(ids)[start:start + n]
    print(kind, ids)
    grid([tile(imgs[i], res[i], names, 480) for i in ids], 4).save(f"/tmp/bc_n3/explore_{kind}.jpg", quality=80)


def final54(good, bad):
    names = vi_names()
    imgs, gts = load_test()
    res = analyse(json.load(open("/tmp/bc_n3/preds_b1lr.json")), gts)
    grid([tile(imgs[i], res[i], names) for i in good + bad], 3).save(os.path.join(OUT, "hinh_5_5_ket_qua_dinh_tinh.jpg"), quality=92)


def pseudo_rows():
    novel = set(json.load(open(f"{D}/annotations_ov_en/ov_classes.json"))["novel"])
    true = {}
    for l in open(f"{D}/annotations_en/train_od.jsonl", encoding="utf8"):
        r = json.loads(l)
        true[r["filename"]] = [i for i in r["detection"]["instances"] if i["category"] in novel]
    rows, seen = [], set()
    for l in open(f"{D}/annotations_ov_en/train_od_pseudo.jsonl", encoding="utf8"):
        r = json.loads(l)
        ps = [i for i in r["detection"]["instances"] if i["category"] in novel]
        if not ps or r["filename"] in seen:
            continue
        seen.add(r["filename"])
        t = true.get(r["filename"], [])
        best = [max([iou(p["bbox"], g["bbox"]) for g in t if g["category"] == p["category"]] or [0]) for p in ps]
        rows.append(dict(row=r, pseudo=ps, true=t, best=best))
    return rows


def pseudo_tile(x, names, size=640):
    r = x["row"]
    im = ImageOps.exif_transpose(Image.open(os.path.join(ROOT, r["filename"]))).convert("RGB")
    s = size / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 24)
    for g in x["true"]:
        dashed_rect(d, [v * s for v in g["bbox"]], "#FFE600")
    for p, b in zip(x["pseudo"], x["best"]):
        bb = [v * s for v in p["bbox"]]
        d.rectangle(bb, outline="#D62728", width=4)
        label(d, bb[0], bb[1], f"{names[p['label']]} (IoU {b:.2f})".replace(".", ","), "#D62728", font, im.width)
    return pad_square(im, size)


def explore_pseudo(kind):
    names = vi_names()
    rows = [x for x in pseudo_rows() if abs(x["row"]["width"] - x["row"]["height"]) < 0.1 * x["row"]["width"]]
    if kind == "good":
        sel = [x for x in rows if min(x["best"]) >= 0.8 and len(x["true"]) == len(x["pseudo"])]
    else:
        sel = [x for x in rows if min(x["best"]) < 0.4 or len(x["true"]) >= len(x["pseudo"]) + 3]
    sel = sorted(sel, key=lambda x: x["row"]["filename"])[::max(1, len(sel) // 8)][:8]
    for x in sel:
        print(os.path.basename(x["row"]["filename"]), [p["category"] for p in x["pseudo"]], [round(b, 2) for b in x["best"]], len(x["true"]))
    grid([pseudo_tile(x, names, 480) for x in sel], 4).save(f"/tmp/bc_n3/explore_pseudo_{kind}.jpg", quality=80)


def final55(files):
    names = vi_names()
    by = {os.path.basename(x["row"]["filename"]): x for x in pseudo_rows()}
    grid([pseudo_tile(by[f], names) for f in files], 4).save(os.path.join(OUT, "hinh_5_3_vi_du_pseudo_box.jpg"), quality=92)


if __name__ == "__main__":
    if sys.argv[1] == "pseudo":
        explore_pseudo(sys.argv[2]); sys.exit()
    if sys.argv[1] == "final55":
        final55(sys.argv[2].split(",")); sys.exit()
    if sys.argv[1] == "explore":
        explore(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif sys.argv[1] == "final":
        final54([int(x) for x in sys.argv[2].split(",")], [int(x) for x in sys.argv[3].split(",")])
