"""CP5 · Trực quan hoá kết quả thí nghiệm A-D và diagnose (đọc src/av/results/*.csv).

Chạy từ gốc repo:  .venv/Scripts/python.exe learn/vis_cp5_experiments.py
Thử đổi các hằng số ở khối "THỬ ĐỔI" rồi chạy lại để thấy hình thay đổi.
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]   # gốc repo
sys.path.insert(0, str(REPO / "learn"))
from sakura_style import DEEP, GOLD, GREEN, MUTED, NOTE, PINK, RED, SOFT, SURFACE, WOOD, finish, new_figure  # noqa: E402

# ---- THỬ ĐỔI ---------------------------------------------------------------------------
SPLIT = "tuning"     # "tuning" hoặc "eval": xem bảng trên tập nào
METRIC = "HOTA"      # thử "IDF1", "MOTA", "AssA"
# ----------------------------------------------------------------------------------------

RES = REPO / "src" / "av" / "results"


def load(name, split=SPLIT, density=None):
    """Đọc ``results/<name>.csv``, lọc split / density, trả ``{config: {cột: trung bình qua seed}}``."""
    rows = [r for r in csv.DictReader(open(RES / f"{name}.csv", encoding="utf-8"))
            if r["split"] == split and (density is None or r["density"] == density)]
    out = {}
    for r in rows:
        out.setdefault(r["config"], []).append(r)
    num = lambda v: float(v) if v not in ("", "nan") else np.nan  # noqa: E731
    return {c: {k: np.nanmean([num(r[k]) for r in rs]) for k in rs[0]
                if k not in ("config", "split", "density", "NIS_verdict", "seed")}
            for c, rs in out.items()}


def heat(ax, M, rows, cols, fmt_sub, sub, best_note):
    """Vẽ heatmap ``M`` (màu = METRIC), mỗi ô ghi giá trị + một dòng phụ; viền ô tốt nhất."""
    ax.imshow(M, cmap="PuRd", aspect="auto", alpha=0.85)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i - 0.12, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8.5, weight="bold",
                    color="white" if M[i, j] > np.nanmean(M) else DEEP)
            ax.text(j, i + 0.22, fmt_sub(sub[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > np.nanmean(M) else MUTED)
    bi, bj = np.unravel_index(np.nanargmax(M), M.shape)
    ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
        (bj - 0.48, bi - 0.48), 0.96, 0.96, fill=False, ec=GREEN, lw=2.5))
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.5, -0.2, best_note, transform=ax.transAxes, ha="center", fontsize=8, color=MUTED)


fig, axs = new_figure(f"CP5 · Thí nghiệm A–D ({SPLIT}, trung bình seed)",
                      "A chỉnh nhiễu Q × R · B thêm từng mảnh ghép cặp · C vòng đời · diagnose xem ID còn đổi vì đâu")

# --- ① A: lưới σa × σR -------------------------------------------------------------------
A = load("A")
sa = sorted({float(re.search(r"σa ([\d.]+)", c)[1]) for c in A})
sr = sorted({float(re.search(r"σR×([\d.]+)", c)[1]) for c in A})
M = np.full((len(sr), len(sa)), np.nan)
NIS = np.full_like(M, np.nan)
for c, v in A.items():
    i = sr.index(float(re.search(r"σR×([\d.]+)", c)[1]))
    j = sa.index(float(re.search(r"σa ([\d.]+)", c)[1]))
    M[i, j], NIS[i, j] = v[METRIC], v["NIS_mean"]
heat(axs[0, 0], M, [f"σR×{x:g}" for x in sr], [f"σa {x:g}" for x in sa],
     lambda n: f"NIS {n:.2f}", NIS, "viền xanh = METRIC cao nhất · dòng nhỏ = NIS trung bình")
axs[0, 0].set_title(f"① A: {METRIC} theo nhiễu Q (σa) × R (σR)")

# --- ② B: bậc thang ghép cặp ---------------------------------------------------------------
ax = axs[0, 1]
Bn, Bd = load("B", density="normal"), load("B", density="dense")
steps = list(Bn)
y = np.arange(len(steps))
vn = [Bn[s][METRIC] for s in steps]
vd = [Bd.get(f"{s} (dense)", {}).get(METRIC, np.nan) for s in steps]
ax.barh(y - 0.2, vn, 0.38, color=PINK, label="normal")
ax.barh(y + 0.2, vd, 0.38, color=WOOD, label="dense")
for yy, a, b in zip(y, vn, vd):
    ax.text(a + 0.005, yy - 0.2, f"{a:.3f}", va="center", fontsize=7.5)
    ax.text(b + 0.005, yy + 0.2, f"{b:.3f}", va="center", fontsize=7.5, color=MUTED)
ax.set_yticks(y, [s.replace(" · ", "\n", 1) for s in steps], fontsize=7.5)
ax.invert_yaxis()
lo = np.nanmin(vn + vd)
ax.set_xlim(max(0, lo - 0.08), np.nanmax(vn + vd) + 0.06)
ax.set_xlabel(METRIC)
ax.legend(loc="lower right")
ax.set_title("② B: thêm từng mảnh ghép cặp")

# --- ③ C: lưới n_init × max_age -------------------------------------------------------------
C = load("C")
ni = sorted({int(re.search(r"n_init (\d+)", c)[1]) for c in C})
ma = sorted({int(re.search(r"max_age (\d+)", c)[1]) for c in C})
M = np.full((len(ni), len(ma)), np.nan)
IDSW = np.full_like(M, np.nan)
for c, v in C.items():
    i = ni.index(int(re.search(r"n_init (\d+)", c)[1]))
    j = ma.index(int(re.search(r"max_age (\d+)", c)[1]))
    M[i, j], IDSW[i, j] = v[METRIC], v["IDSW"]
heat(axs[1, 0], M, [f"n_init {x}" for x in ni], [f"max_age {x}" for x in ma],
     lambda n: f"IDSW {n:.1f}", IDSW, "dòng nhỏ = số lần đổi ID trung bình")
axs[1, 0].set_title(f"③ C: {METRIC} theo vòng đời")

# --- ④ diagnose + D -----------------------------------------------------------------------
ax = axs[1, 1]
dg = list(csv.DictReader(open(RES / "diagnose_tuning.csv", encoding="utf-8")))
kinds = (("swap_0gap", "hoán đổi tức thì (gap 0)", RED), ("gap_2_10", "mất dấu 2–10 bước", GOLD),
         ("gap_11plus", "mất dấu ≥ 11 bước", GREEN))
x = np.arange(len(dg))
bottom = np.zeros(len(dg))
for k, lab, col in kinds:
    v = np.array([float(r[k]) for r in dg])
    ax.bar(x, v, 0.6, bottom=bottom, color=col, alpha=0.85, label=lab, ec=SURFACE, lw=1)
    bottom += v
ax.set_xticks(x, [f"seed\n{r['seed']}" for r in dg], fontsize=7.5)
ax.set_ylabel("số lần đổi ID")
ax.legend(loc="upper left", fontsize=7.5)
D = {d: (load("D", "eval", d), load("D_tuning", "tuning", d)) for d in ("normal", "dense")}
lines = [f"D: oru − C-chosen ({METRIC})"]
for d, (ev, tu) in D.items():
    lines.append(f"  {d}: tuning {tu['oru'][METRIC] - tu['C-chosen'][METRIC]:+.4f}"
                 f" · eval {ev['oru'][METRIC] - ev['C-chosen'][METRIC]:+.4f}")
ax.text(0.97, 0.97, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=7.5, bbox=NOTE)
ax.set_ylim(0, bottom.max() * 1.6)
ax.set_title("④ Diagnose: ID còn đổi vì đâu · D: ORU")

_ = SOFT  # giữ import màu cho đồng bộ style
finish(fig, axs)
