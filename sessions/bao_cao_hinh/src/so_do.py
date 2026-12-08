"""Bốn sơ đồ: Grounding DINO, LLMDet, pipeline caption, quy trình pseudo-box."""
from common import *


def hinh_2_1():
    fig, ax = canvas(130, 80)
    # đầu vào
    box(ax, 0, 71, 20, 8, "Ảnh đầu vào", C_OUT)
    box(ax, 0, 0, 20, 11, "", C_OUT)
    ax.text(10, 8, "Prompt văn bản", ha="center", va="center", fontsize=8)
    ax.text(10, 3.6, "«pho noodle soup .\ndipping sauce .»", ha="center", va="center", fontsize=6.6,
            fontstyle="italic", linespacing=1.05)
    box(ax, 0, 50, 20, 14, "Backbone ảnh\nSwin-T", C_IMG, bold=True)
    box(ax, 0, 16, 20, 14, "Backbone chữ\nBERT-base", C_TXT, bold=True)
    arrow(ax, (10, 71), (10, 64))
    arrow(ax, (10, 11), (10, 16))
    # feature enhancer
    box(ax, 25, 8, 26, 64, "Feature Enhancer\n(× 6 lớp)", C_FUS, bold=True, va="top")
    box(ax, 27, 51, 22, 12, "Self-attention\nbiến dạng (ảnh)", C_IMG)
    box(ax, 27, 33, 22, 12, "Cross-attention\nảnh ↔ chữ", C_WHITE)
    box(ax, 27, 15, 22, 12, "Self-attention\n(chữ)", C_TXT)
    arrow(ax, (38, 51), (38, 45), style="<|-|>")
    arrow(ax, (38, 33), (38, 27), style="<|-|>")
    arrow(ax, (20, 57), (27, 57))
    arrow(ax, (20, 21), (27, 21))
    # chọn query
    box(ax, 56, 50, 20, 16, "Chọn query\ntheo ngôn ngữ\n(900 query)", C_FUS, bold=True)
    arrow(ax, (51, 58), (56, 58))
    # decoder
    box(ax, 83, 8, 24, 64, "Cross-Modality\nDecoder (× 6 lớp)", C_FUS, bold=True, va="top")
    ys = [52, 40, 28, 16]
    names = ["Self-attention (query)", "Cross-attention ảnh", "Cross-attention chữ", "FFN"]
    cols = [C_WHITE, C_IMG, C_TXT, C_WHITE]
    for y, n, c in zip(ys, names, cols):
        box(ax, 85, y, 20, 8, n, c, fs=7.4)
    for y in ys[:-1]:
        arrow(ax, (95, y), (95, y - 4))
    arrow(ax, (76, 56), (85, 56))
    ax.text(79.5, 57.2, "query", ha="center", va="bottom", fontsize=7, color=INK)
    # đặc trưng ảnh / chữ sang decoder
    poly(ax, [(51, 44), (79, 44), (85, 44)], color=C_IMG[1])
    ax.text(65, 45, "đặc trưng ảnh", ha="center", va="bottom", fontsize=7, color=C_IMG[1])
    poly(ax, [(51, 21), (79, 21), (79, 32), (85, 32)], color=C_TXT[1])
    ax.text(65, 22, "đặc trưng chữ", ha="center", va="bottom", fontsize=7, color=C_TXT[1])
    # đầu ra
    box(ax, 112, 46, 18, 12, "Hộp bao\n(x, y, w, h)", C_OUT, bold=True)
    box(ax, 112, 26, 18, 12, "Điểm so khớp\nquery – token", C_OUT, bold=True)
    arrow(ax, (107, 52), (112, 52))
    arrow(ax, (107, 32), (112, 32))
    box(ax, 112, 4, 18, 15, "Khi huấn luyện:\nfocal (align)\n+ L1 + GIoU,\nghép Hungarian", C_WHITE, fs=7, ls=(0, (3, 2)))
    arrow(ax, (121, 26), (121, 19), ls=(0, (3, 2)))
    save(fig, "hinh_2_1_grounding_dino.png")


def hinh_2_2():
    fig, ax = canvas(130, 70)
    A = ("#FFF2CC", "#B8860B")   # học ở bước 1 và 2
    B = C_FUS                    # chỉ học ở bước 2
    box(ax, 0, 34, 15, 14, "Ảnh +\nvăn bản\ngrounding", C_OUT)
    # detector
    box(ax, 19, 14, 30, 54, "Detector Grounding DINO", C_WHITE, bold=True, va="top")
    box(ax, 21, 50, 26, 10, "Backbone Swin-T", C_FRZ)
    box(ax, 21, 34, 26, 10, "Feature enhancer, BERT", B)
    box(ax, 21, 18, 26, 10, "Decoder + đầu dự đoán", B)
    arrow(ax, (34, 50), (34, 44))
    arrow(ax, (34, 34), (34, 28))
    arrow(ax, (15, 41), (19, 41))
    box(ax, 19, 1, 30, 8, r"Loss grounding: $L_{align} + L_{box}$", C_OUT)
    arrow(ax, (34, 14), (34, 9))
    # vùng chỉ dùng khi huấn luyện
    box(ax, 62, 12, 68, 56, "", C_LLM, fill=False, ls=(0, (4, 2)), lw=1.0, r=2, zorder=1)
    ax.text(96, 65, "Chỉ dùng khi huấn luyện, bỏ khi suy luận", ha="center", va="center",
            fontsize=7.6, fontstyle="italic", color=C_LLM[1])
    box(ax, 66, 44, 18, 14, "Projector\ncấp ảnh\n(MLP)", A)
    box(ax, 66, 18, 18, 14, "Projector\ncấp vùng +\ncross-attention", B)
    poly(ax, [(47, 39), (55.5, 39), (55.5, 51), (66, 51)])
    ax.text(55.5, 52.6, "P4, P5", ha="center", va="bottom", fontsize=7)
    poly(ax, [(47, 23), (66, 23)])
    ax.text(55.5, 21.4, "≤ 16 query\nkhớp GT", ha="center", va="top", fontsize=6.8, linespacing=1.0)
    box(ax, 89, 18, 16, 40, "", C_LLM)
    ax.text(97, 47, "LLM\nQwen2-0.5B\n(đóng băng)", ha="center", va="center", fontsize=8,
            fontweight="bold", linespacing=1.15)
    box(ax, 91.5, 22, 11, 8, "LoRA", B, zorder=3)
    arrow(ax, (84, 51), (89, 51))
    arrow(ax, (84, 25), (89, 25))
    box(ax, 110, 43, 18, 16, "Sinh caption\ncấp ảnh\n" + r"loss $L_{img}$", C_OUT)
    box(ax, 110, 17, 18, 16, "Sinh caption\ncấp vùng\n" + r"loss $L_{region}$", C_OUT)
    arrow(ax, (105, 51), (110, 51))
    arrow(ax, (105, 25), (110, 25))
    # chú giải
    for x, c, t in [(62, C_FRZ, "đóng băng"), (79, A, "học ở bước 1 và bước 2"), (108, B, "chỉ học ở bước 2")]:
        box(ax, x, 3, 4, 4, "", c, r=0.6)
        ax.text(x + 5.2, 5, t, ha="left", va="center", fontsize=7.4)
    save(fig, "hinh_2_2_llmdet.png")


def hinh_3_4():
    fig, ax = canvas(130, 56)
    y, h, w = 24, 24, 22
    xs = [0, 27, 54, 81, 108]
    items = [
        ("Ảnh train\n+ hộp bao GT\n+ tên lớp", "", C_OUT),
        ("1. Describe", "Qwen3-VL-32B\nmô tả từng món\n(theo crop) và\nbối cảnh → JSON", C_IMG),
        ("2. Verify", "Gemma-4-12B\nhỏi có / không\ntừng chi tiết\n(giữ 90%)", C_TXT),
        ("3. Compose", "ghép câu tiếng Anh;\ntên món, vị trí,\nsố lượng lấy\ntừ nhãn GT", C_FUS),
        ("4. Translate", "dịch sang\ntiếng Việt để\nngười duyệt\nđánh dấu câu sai", C_LLM),
    ]
    for x, (t, d, c) in zip(xs, items):
        if d:
            box(ax, x, y, w, h, "", c)
            ax.text(x + w / 2, y + h - 3.2, t, ha="center", va="center", fontsize=8.4, fontweight="bold")
            ax.text(x + w / 2, y + (h - 6) / 2, d, ha="center", va="center", fontsize=7.4, linespacing=1.15)
        else:
            box(ax, x, y, w, h, t, c, bold=True)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    # nhãn GT đi thẳng tới Compose
    poly(ax, [(11, y + h), (11, y + h + 3.5), (92, y + h + 3.5), (92, y + h)], ls=(0, (3, 2)))
    ax.text(51.5, y + h + 4.2, "tên món, vị trí, số lượng (không lấy từ VLM)", ha="center", va="bottom",
            fontsize=7.2, fontstyle="italic")
    # đầu ra
    box(ax, 70, 2, 44, 13, "Caption VLM tiếng Anh, trung bình 92 từ / ảnh\n(3.138 ảnh train) → đích của loss LLM", C_OUT, fs=7.6)
    arrow(ax, (92, y), (92, 15))
    save(fig, "hinh_3_4_pipeline_caption.png")


def hinh_4_2():
    fig, ax = canvas(130, 63)
    w, h, gap = 28, 22, 6
    xs = [0, 34, 68, 102]
    y1, y2 = 40, 4
    r1 = [
        ("588 ảnh train\ncó món novel", "nhãn mức ảnh (tên món)\n+ hộp base người vẽ", C_OUT, "-"),
        ("OV-S1-EN dự đoán", "prompt đủ 54 tên;\nchỉ dùng hộp và điểm,\nkhông tin nhãn", C_IMG, "-"),
        ("Gom cụm đề xuất", "bỏ điểm < 0,05;\ngộp hộp trùng\n(IoU ≥ 0,5)", C_IMG, "-"),
        ("Loại cụm trùng\nhộp base", "IoU ≥ 0,5 với hộp base:\nmón đã biết, không\nphải món novel", C_IMG, "-"),
    ]
    r2 = [
        ("Chọn pseudo-box", "cụm điểm cao nhất;\nthêm cụm có điểm\n≥ max(0,25; 0,6·max),\ntối đa 8 hộp", C_FUS, "-"),
        ("Lọc SigLIP C1–C3\n(tùy chọn)", "nhãn ảnh phải nằm\ntrong top-3 của SigLIP", C_WHITE, (0, (3, 2))),
        ("Gộp vào dữ liệu train", "hộp base + pseudo-box\nnovel; tính lại RFS,\nclass dropout", C_TXT, "-"),
        ("Huấn luyện\nOV-S1P-EN", "công thức như\nOV-S1-EN, 16.000 vòng", C_LLM, "-"),
    ]
    for y, row in ((y1, r1), (y2, r2)):
        for x, (t, d, c, ls) in zip(xs, row):
            box(ax, x, y, w, h, "", c, ls=ls)
            nt = t.count("\n") + 1
            ax.text(x + w / 2, y + h - 1.8, t, ha="center", va="top", fontsize=8.2, fontweight="bold", linespacing=1.1)
            ax.text(x + w / 2, y + (h - 2.6 * nt - 1.5) / 2, d, ha="center", va="center", fontsize=7.2, linespacing=1.15)
        for a, b in zip(xs[:-1], xs[1:]):
            arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    # nối hai hàng
    poly(ax, [(116, y1), (116, 33), (14, 33), (14, y2 + h)])
    save(fig, "hinh_4_2_pseudo_box.png")


if __name__ == "__main__":
    hinh_2_1(); hinh_2_2(); hinh_3_4(); hinh_4_2()
