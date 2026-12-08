"""Tiện ích chung cho các hình của báo cáo: font Times New Roman, hộp, mũi tên."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FONT_DIR = "/usr/share/fonts/truetype/msttcorefonts"
for f in os.listdir(FONT_DIR):
    if f.lower().startswith("times"):
        font_manager.fontManager.addfont(os.path.join(FONT_DIR, f))
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
})

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK = "#222222"
# (nền, viền)
C_IMG = ("#DDEBF7", "#2E6DA4")
C_TXT = ("#E2EFDA", "#4C8A3A")
C_FUS = ("#FBE5CF", "#C0741A")
C_LLM = ("#E8DFF3", "#6A4C9C")
C_OUT = ("#F2F2F2", "#555555")
C_FRZ = ("#E3E3E3", "#777777")
C_WHITE = ("#FFFFFF", "#555555")


def canvas(w_units, h_units, scale=0.05):
    """1 đơn vị = 0,05 inch; 130 đơn vị = 6,5 inch (vừa bề ngang trang A4)."""
    m = 1.0  # lề để viền hộp không bị cắt
    fig = plt.figure(figsize=((w_units + 2 * m) * scale, (h_units + 2 * m) * scale))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-m, w_units + m)
    ax.set_ylim(-m, h_units + m)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", color=C_WHITE, fs=8, bold=False, ls="-", lw=0.9,
        va="center", italic=False, fill=True, r=1.2, zorder=2, pad_top=1.6):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=color[0] if fill else "none", ec=color[1], lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(p)
    if text:
        ty = y + h / 2 if va == "center" else y + h - pad_top
        ax.text(x + w / 2, ty, text, ha="center", va="center" if va == "center" else "top",
                fontsize=fs, color=INK, fontweight="bold" if bold else "normal",
                fontstyle="italic" if italic else "normal", zorder=zorder + 1, linespacing=1.15)
    return p


def arrow(ax, p1, p2, color=INK, lw=0.9, style="-|>", ls="-", zorder=4):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=7, lw=lw, color=color,
                        ls=ls, shrinkA=0, shrinkB=0, zorder=zorder)
    ax.add_patch(a)


def poly(ax, pts, color=INK, lw=0.9, ls="-", head=True, zorder=4):
    """Đường gấp khúc; đoạn cuối có đầu mũi tên."""
    xs, ys = zip(*pts[:-1]) if head else zip(*pts)
    if head:
        ax.plot(list(xs), list(ys), color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)
        arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder)
    else:
        ax.plot(list(xs), list(ys), color=color, lw=lw, ls=ls, zorder=zorder)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print("saved", os.path.normpath(path))
