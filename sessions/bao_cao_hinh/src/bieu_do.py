"""Biểu đồ Chương 5. Số liệu chép từ các bảng trong báo cáo (Bảng 5.2, 5.5, 5.14, 5.19, 5.21 và mục 5.2)."""
from common import *
import numpy as np

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # bảng màu đã qua kiểm tra mù màu
GRAY, MUTED, GRID = "#9a9993", "#52514e", "#e4e3df"


def vn(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def style(ax, grid_axis="x"):
    for s in ("top", "right", "left" if grid_axis == "x" else "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    if grid_axis == "y":
        ax.spines["left"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)


def hbar(ax, labels, vals, colors, xmax, xlabel):
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, height=0.62, color=colors)
    for yi, v in zip(y, vals):
        ax.text(v + xmax * 0.012, yi, vn(v), va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(y, labels, fontsize=8.5, color=INK)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel, fontsize=8.5, color=MUTED)
    ax.xaxis.set_major_formatter(lambda v, _: vn(v, 1))
    style(ax, "x")


def hinh_5_1():
    labels = ["B0 – zero-shot, tên tiếng Việt", "B0 – zero-shot, tên tiếng Anh", "B1-v2 – thêm nhãn âm (tiếng Việt)",
              "B1-EN – tên lớp tiếng Anh", "B3b-EN – thêm caption hình thái", "B1-EN-lr – B1-EN với learning rate đúng"]
    vals = [0.015, 0.084, 0.315, 0.384, 0.387, 0.520]
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    hbar(ax, labels, vals, [BLUE] * 6, 0.6, "mAP trên tập test (414 ảnh, prompt đủ 54 tên)")
    fig.tight_layout()
    save(fig, "hinh_5_1_mAP_cac_mo_hinh.png")


def hinh_5_2():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
    a, b = axes
    x1 = [2, 4, 6, 8, 10]
    a.plot(x1, [0.197, 0.289, 0.343, 0.366, 0.389], color=BLUE, lw=1.6, marker="o", ms=4, label="learning rate cũ")
    a.plot(x1, [0.380, 0.458, 0.488, 0.515, 0.545], color=ORANGE, lw=1.6, marker="s", ms=4, label="learning rate đúng")
    a.text(10.25, 0.389, "B1-EN", va="center", fontsize=8, color=INK)
    a.text(10.25, 0.545, "B1-EN-lr", va="center", fontsize=8, color=INK)
    a.set_xlim(1.5, 13.2); a.set_xticks(x1)
    a.set_title("(a) Giai đoạn B1 (khởi tạo từ B0)", fontsize=8.5, color=INK, loc="left")
    a.set_ylabel("mAP trên tập val", fontsize=8.5, color=MUTED)
    x2 = list(range(1, 9))
    b.plot(x2, [0.398, 0.400, 0.398, 0.401, 0.404, 0.410, 0.411, 0.411], color=BLUE, lw=1.6, marker="o", ms=4,
           label="learning rate cũ")
    b.plot(x2, [0.400, 0.419, 0.427, 0.437, 0.454, 0.456, 0.460, 0.463], color=ORANGE, lw=1.6, marker="s", ms=4,
           label="learning rate đúng")
    b.plot(x2, [0.398, 0.418, 0.430, 0.435, 0.457, 0.460, 0.462, 0.462], color=AQUA, lw=1.6, marker="^", ms=4,
           ls=(0, (4, 2)), label="learning rate đúng, có LLM")
    b.text(8.2, 0.411, "B3b-EN", va="center", fontsize=8, color=INK)
    b.text(8.2, 0.480, "B3b-EN-lr", va="center", fontsize=8, color=INK)
    b.text(8.2, 0.447, "B5b-fl-lr", va="center", fontsize=8, color=INK)
    b.set_xlim(0.6, 10.6); b.set_xticks(x2)
    b.set_title("(b) Giai đoạn B3b (khởi tạo từ B1-EN)", fontsize=8.5, color=INK, loc="left")
    for ax in axes:
        ax.set_ylim(0.15, 0.58)
        ax.set_xlabel("Vòng huấn luyện (nghìn)", fontsize=8.5, color=MUTED)
        ax.yaxis.set_major_formatter(lambda v, _: vn(v, 2))
        style(ax, "y")
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "hinh_5_2_duong_val_learning_rate.png")


def hinh_5_3():
    rows = [
        ("OV-S1-EN (mốc, 46 lớp base)", 0.090, BLUE),
        ("OV-W-EN (+ caption qua LLM)", 0.089, BLUE),
        ("OV-S1P-EN (+ pseudo-box)", 0.377, BLUE),
        ("OV-S1-EN + SigLIP", 0.414, BLUE),
        ("OV-S1P-EN + SigLIP", 0.564, BLUE),
        ("B3b-EN* (trần: có hộp novel thật)", 0.475, GRAY),
        None,
        ("OV-S1-EN-lr (mốc)", 0.071, ORANGE),
        ("OV-S1P-EN-lr (+ pseudo-box)", 0.556, ORANGE),
        ("B1-EN-lr* (trần: có hộp novel thật)", 0.593, GRAY),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    n = len(rows)
    ys, labs = [], []
    for k, r in enumerate(rows):
        y = n - 1 - k
        if r is None:
            continue
        ax.barh(y, r[1], height=0.64, color=r[2])
        ax.text(r[1] + 0.008, y, vn(r[1]), va="center", ha="left", fontsize=8, color=INK)
        ys.append(y); labs.append(r[0])
    ax.set_yticks(ys, labs, fontsize=8.5, color=INK)
    ax.set_xlim(0, 0.68)
    ax.set_xlabel("AP trên 8 lớp novel (tập test, prompt đủ 54 tên)", fontsize=8.5, color=MUTED)
    ax.xaxis.set_major_formatter(lambda v, _: vn(v, 1))
    style(ax, "x")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="learning rate cũ"), Patch(color=ORANGE, label="learning rate đúng"),
                       Patch(color=GRAY, label="trần (không phải từ vựng mở)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "hinh_5_4_AP_novel.png")


if __name__ == "__main__":
    hinh_5_1(); hinh_5_2(); hinh_5_3()
