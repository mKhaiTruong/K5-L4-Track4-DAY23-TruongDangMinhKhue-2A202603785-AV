"""Style sakura dùng chung cho các script learn/vis_cp*.py (màu, card bo tròn, bông anh đào)."""
import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch

# ẩn log "Ignoring fixed limits..." khi panel dùng aspect equal (vô hại)
logging.getLogger("matplotlib.axes._base").setLevel(logging.ERROR)

BG, SURFACE = "#FCF1F4", "#FFFFFF"
PINK, DEEP, SOFT = "#C25E7A", "#9A4159", "#F9DDE5"
WOOD, TEXT, MUTED, BORDER = "#8B6F5C", "#3D2F33", "#7D6A6F", "#F0E1E3"
GOLD = "#D9A94E"    # vàng = cảnh báo
GREEN = "#6FA382"   # xanh lá non = ok
RED = "#B5533C"     # đỏ gạch = lỗi / bị loại

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9.5,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": BORDER, "axes.linewidth": 1.6, "axes.facecolor": "none",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": DEEP, "axes.titlepad": 10,
    "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": BORDER,
    "legend.fancybox": True, "legend.fontsize": 8, "legend.borderpad": 0.6,
    "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
})
NOTE = dict(boxstyle="round,pad=0.6,rounding_size=0.8", fc=SOFT, ec=PINK, lw=1.2)


def new_figure(title, subtitle, figsize=(10, 7)):
    """Tạo hình 2x2 nền hồng phấn, có tiêu đề và dòng phụ đề.

    Returns:
        ``(fig, axs)`` như ``plt.subplots(2, 2)``.
    """
    fig, axs = plt.subplots(2, 2, figsize=figsize)
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(left=0.08, right=0.965, top=0.845, bottom=0.08, hspace=0.48, wspace=0.30)
    fig.text(0.5, 0.955, title, ha="center", fontsize=15, weight="bold", color=DEEP)
    fig.text(0.5, 0.915, subtitle, ha="center", fontsize=9.5, color=MUTED)
    return fig, axs


def ellipse(ax, mean, cov, fc, ec, alpha, n_sigma=2.0, lw=0.8, ls="-", zorder=1):
    """Vẽ ellipse ``n_sigma`` của ma trận hiệp phương sai 2x2."""
    vals, vecs = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * n_sigma * np.sqrt(vals[::-1])
    ax.add_patch(Ellipse(mean, w, h, angle=ang, fc=fc, ec=ec, alpha=alpha, lw=lw, ls=ls, zorder=zorder))


def cards(fig, axs):
    """Đặt card trắng bo tròn sau mỗi panel; card cùng hàng / cùng cột thẳng hàng nhau."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bbs = [[a.get_tightbbox(r).transformed(fig.transFigure.inverted()) for a in row] for row in axs]
    pad = 0.014
    for row in bbs:
        for j, _ in enumerate(row):
            x0 = min(bbs[k][j].x0 for k in range(len(bbs))) - pad
            x1 = max(bbs[k][j].x1 for k in range(len(bbs))) + pad
            y0 = min(b.y0 for b in row) - pad
            y1 = max(b.y1 for b in row) + pad
            fig.patches.append(FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.025",
                transform=fig.transFigure, fc=SURFACE, ec=BORDER, lw=1.5, zorder=-10))


def sakura(fig, x, y, size=0.18, rot=0.0):
    """Vẽ một bông anh đào 5 cánh nhỏ (đơn vị inch, nên không méo theo tỉ lệ hình)."""
    tr = fig.dpi_scale_trans
    for i in range(5):
        a = np.radians(rot + 72 * i)
        cx, cy = x + 0.55 * size * np.cos(a), y + 0.55 * size * np.sin(a)
        fig.patches.append(Ellipse((cx, cy), 1.15 * size, 0.8 * size, angle=np.degrees(a),
                                   fc=SOFT, ec=PINK, lw=0.9, transform=tr, zorder=5))
    fig.patches.append(Ellipse((x, y), 0.32 * size, 0.32 * size, fc=PINK, ec="none", transform=tr, zorder=6))


def finish(fig, axs):
    """Thêm card và vài bông anh đào ở góc, rồi mở cửa sổ hình."""
    cards(fig, axs)
    sakura(fig, 0.42, 6.62, 0.16, 15)
    sakura(fig, 0.72, 6.42, 0.10, 50)
    sakura(fig, 9.55, 6.6, 0.13, 35)
    plt.show()
