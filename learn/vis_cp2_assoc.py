"""CP2 · Trực quan hoá cost Mahalanobis + gate (TODO 3) và gán cặp Hungarian / greedy (TODO 4).

Chạy từ gốc repo:  .venv/Scripts/python.exe learn/vis_cp2_assoc.py
Thử đổi các hằng số ở khối "THỬ ĐỔI" rồi chạy lại để thấy hình thay đổi.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

REPO = Path(__file__).resolve().parents[1]   # gốc repo
sys.path.insert(0, str(REPO / "src" / "av"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "learn"))
from av_lab.solution import INF_COST, associate, mahalanobis_cost  # noqa: E402
from day23_common.assign import linear_sum_assignment  # noqa: E402
from sakura_style import (DEEP, GOLD, GREEN, MUTED, NOTE, PINK, RED, SOFT, SURFACE, TEXT, WOOD,  # noqa: E402
                          ellipse, finish, new_figure)

# ---- THỬ ĐỔI ---------------------------------------------------------------------------
GATE = 9.21          # ngưỡng χ² 99 % (2 bậc tự do). Thử 5.99 (95 %): vòng gate co lại
LOOSE_SCALE = 9.0    # track "bất định" có P = LOOSE_SCALE · I. Thử 3.0: lợi thế bất định giảm
DIST = 3.0           # khoảng cách (m) từ track tới detection ở panel ①. Thử 4.5
COST_GH = [[1.0, 2.0], [2.0, 100.0]]          # panel ③. Thử [[1, 2], [2, 3]]: greedy = Hungarian
COST_GATE = [[0.49, 0.51], [0.0, 0.49]]       # panel ④
MAX_COST = 0.5                                 # panel ④: cặp có cost > MAX_COST bị loại
# ----------------------------------------------------------------------------------------

R = np.eye(2)


def track_state(px, py, pos_var):
    """Tạo (x, P) cho một track đứng yên ở (px, py) với phương sai vị trí ``pos_var``."""
    P = np.eye(4)
    P[:2, :2] = pos_var
    return np.array([px, py, 0.0, 0.0]), P


def d2_raw(x, P, z, Rj):
    """Mahalanobis bình phương không gate, để in số kể cả khi bị loại."""
    return float(mahalanobis_cost(x[None], P[None], z[None], Rj[None], gate=1e12)[0, 0])


def verdict(c):
    return ("bị gate loại", RED) if c >= INF_COST else ("qua gate", GREEN)


fig, axs = new_figure("CP2 · Cost, gate và ghép cặp",
                      "Mahalanobis (TODO 3) đo khoảng cách theo độ bất định · Hungarian / greedy (TODO 4) ghép cặp")

# --- ① cùng khoảng cách, track bất định hơn thì cost nhỏ hơn ----------------------------
ax = axs[0, 0]
k_gate = np.sqrt(GATE)
for cx, var, name in ((0.0, np.eye(2), "track chắc"), (20.0, np.eye(2) * LOOSE_SCALE, "track bất định")):
    x, P = track_state(cx, 0.0, var)
    S = P[:2, :2] + R
    ellipse(ax, (cx, 0), S, SOFT, PINK, .55, n_sigma=k_gate, lw=1.4, zorder=1)
    ellipse(ax, (cx, 0), P[:2, :2], "none", DEEP, 1, n_sigma=1, lw=1, ls=(0, (2, 2)), zorder=2)
    z = np.array([cx + DIST, 0.0])
    c = mahalanobis_cost(x[None], P[None], z[None], R[None], gate=GATE)[0, 0]
    txt, col = verdict(c)
    ax.plot([cx, z[0]], [0, 0], color=MUTED, lw=1.2, ls=(0, (3, 2)), zorder=3)
    ax.scatter(cx, 0, s=70, color=DEEP, zorder=4)
    ax.scatter(*z, s=60, marker="D", color=WOOD, zorder=4)
    ax.text(cx + DIST / 2, -11.5, f"{name}\nd² = {d2_raw(x, P, z, R):.2f} · {txt}", ha="center", va="top",
            fontsize=8.5, color=col if col == RED else TEXT, bbox=NOTE)
ax.scatter([], [], s=60, color=DEEP, label="track (dự đoán)")
ax.scatter([], [], s=50, marker="D", color=WOOD, label=f"detection cách {DIST:g} m")
ax.scatter([], [], s=90, fc=SOFT, ec=PINK, label=f"vùng gate  d² ≤ {GATE:g}")
ax.set_aspect("equal", adjustable="datalim")
ax.set_xlim(-7, 33)
ax.set_title("① Cùng khoảng cách, track bất định hơn → cost nhỏ hơn")
ax.legend(loc="upper center", ncol=3, fontsize=7.5, handletextpad=0.3, columnspacing=0.8)
ax.axis("off")

# --- ② ellipse xoay: dọc trục dài "gần" hơn cắt ngang ------------------------------------
ax = axs[0, 1]
th = 0.6
Rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
Pxy = Rot @ np.diag([4.0, 0.25]) @ Rot.T
x, P = track_state(0.0, 0.0, Pxy)
Rj = np.eye(2) * 0.1
S = Pxy + Rj
ellipse(ax, (0, 0), S, SOFT, PINK, .55, n_sigma=k_gate, lw=1.4)
eu = 2.0
ax.add_patch(Circle((0, 0), eu, fc="none", ec=MUTED, lw=1.3, ls=(0, (4, 3))))
ax.scatter(0, 0, s=70, color=DEEP, zorder=4)
for z, name, dy in ((np.array([1.5, 1.0]), "dọc ellipse", 0.55), (np.array([1.5, -1.0]), "cắt ngang", -0.55)):
    c = mahalanobis_cost(x[None], P[None], z[None], Rj[None], gate=GATE)[0, 0]
    txt, col = verdict(c)
    ax.plot([0, z[0]], [0, z[1]], color=MUTED, lw=1.2, ls=(0, (3, 2)))
    ax.scatter(*z, s=60, marker="D", color=WOOD, zorder=4)
    ax.annotate(f"{name}: Euclid {np.hypot(*z):.2f} m\nd² = {d2_raw(x, P, z, Rj):.1f} · {txt}",
                z, (z[0] + 0.45, z[1] + dy), fontsize=8.5, va="center",
                color=col if col == RED else TEXT, bbox=NOTE)
ax.plot([], [], color=MUTED, lw=1.3, ls=(0, (4, 3)), label="gate Euclid 2 m (tròn)")
ax.scatter([], [], s=90, fc=SOFT, ec=PINK, label="gate Mahalanobis (theo P)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_xlim(-5.5, 7)
ax.set_title("② Cùng khoảng cách Euclid, Mahalanobis vẫn phân biệt")
ax.legend(loc="upper left", fontsize=7.5)
ax.axis("off")


# --- helper vẽ đồ thị hai phía track ↔ detection -----------------------------------------
def bipartite(ax, C, x0, matches, color, title, dropped=()):
    """Vẽ 2 track (trái) và 2 detection (phải); tô cạnh được ghép, gạch cạnh bị bỏ."""
    C = np.asarray(C)
    ys = [1.0, 0.0]
    xl, xr = x0, x0 + 1.6
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            chosen = (i, j) in matches
            drop = (i, j) in dropped
            col = color if chosen else (RED if drop else "#E6D7DA")
            lw = 3.2 if chosen or drop else 1.2
            ls = (0, (3, 2)) if drop else "-"
            ax.plot([xl, xr], [ys[i], ys[j]], color=col, lw=lw, ls=ls, zorder=1)
            t = 0.27
            ax.text(xl + t * (xr - xl), ys[i] + t * (ys[j] - ys[i]), f"{C[i, j]:g}", ha="center",
                    va="center", fontsize=8, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.5", fc=SURFACE,
                              ec=col if chosen else "#E6D7DA", lw=1))
    for i, y in enumerate(ys):
        ax.scatter(xl, y, s=380, color=DEEP, zorder=3)
        ax.text(xl, y, f"T{i}", color="white", ha="center", va="center", fontsize=8.5, weight="bold", zorder=4)
        ax.scatter(xr, y, s=380, marker="D", color=WOOD, zorder=3)
        ax.text(xr, y, f"D{i}", color="white", ha="center", va="center", fontsize=8.5, weight="bold", zorder=4)
    ax.text((xl + xr) / 2, 1.42, title, ha="center", fontsize=9, weight="bold", color=TEXT)


def summary(C, matches):
    return f"{len(matches)} cặp · tổng {sum(C[i][j] for i, j in matches):g}"


# --- ③ greedy và Hungarian ---------------------------------------------------------------
ax = axs[1, 0]
C = np.asarray(COST_GH, float)
mg = associate(C, "greedy")[0]
mh = associate(C, "hungarian")[0]
bipartite(ax, C, 0.0, mg, GOLD, "greedy")
bipartite(ax, C, 2.6, mh, DEEP, "Hungarian")
ax.text(0.8, -0.55, summary(C, mg), ha="center", fontsize=8.5, bbox=NOTE)
ax.text(3.4, -0.55, summary(C, mh), ha="center", fontsize=8.5, bbox=NOTE)
ax.set_xlim(-0.5, 4.7)
ax.set_ylim(-0.9, 1.65)
ax.axis("off")
ax.set_title("③ Greedy chọn rẻ nhất trước, bị kẹt cặp đắt")

# --- ④ gate trước hay lọc sau khi giải ----------------------------------------------------
ax = axs[1, 1]
C = np.asarray(COST_GATE, float)
r, c = linear_sum_assignment(C)                                   # giải trên cost gốc rồi mới lọc
naive_all = [(int(i), int(j)) for i, j in zip(r, c)]
naive_keep = [m for m in naive_all if C[m] <= MAX_COST]
naive_drop = [m for m in naive_all if C[m] > MAX_COST]
mg2 = associate(C, "hungarian", max_cost=MAX_COST)[0]           # cách của TODO 4
bipartite(ax, C, 0.0, naive_keep, GOLD, "lọc SAU khi giải", dropped=naive_drop)
bipartite(ax, C, 2.6, mg2, DEEP, "gate TRƯỚC khi giải")
ax.text(0.8, -0.55, summary(C, naive_keep), ha="center", fontsize=8.5, bbox=NOTE)
ax.text(3.4, -0.55, summary(C, mg2), ha="center", fontsize=8.5, bbox=NOTE)
ax.set_xlim(-0.5, 4.7)
ax.set_ylim(-0.9, 1.65)
ax.axis("off")
ax.set_title(f"④ max_cost = {MAX_COST:g}: gate trước giữ được nhiều cặp hơn")

finish(fig, axs)
