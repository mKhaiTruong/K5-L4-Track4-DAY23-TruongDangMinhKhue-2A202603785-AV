"""CP3 · Trực quan hoá vòng đời track (TODO 5) và ghép hai tầng ByteTrack (TODO 6).

Chạy từ gốc repo:  .venv/Scripts/python.exe learn/vis_cp3_lifecycle.py
Thử đổi các hằng số ở khối "THỬ ĐỔI" rồi chạy lại để thấy hình thay đổi.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch

REPO = Path(__file__).resolve().parents[1]   # gốc repo
sys.path.insert(0, str(REPO / "src" / "av"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "learn"))
from av_lab.solution import associate, lifecycle_step, mahalanobis_cost, two_stage_associate  # noqa: E402
from sakura_style import (DEEP, GOLD, GREEN, MUTED, NOTE, PINK, RED, SOFT, SURFACE, TEXT, WOOD,  # noqa: E402
                          ellipse, finish, new_figure)

# ---- THỬ ĐỔI ---------------------------------------------------------------------------
N_INIT = 3           # số lần ghép để tentative → confirmed. Thử 1: bóng ma ở ① thành confirmed
MAX_AGE = 5          # số khung confirmed được "coast" không phép đo. Thử 2 hoặc 10
PATTERNS = {         # 1 = được ghép, 0 = không; ký tự đầu = khung sinh track (luôn 1)
    "xe thật": "111101111001111",
    "bóng ma (FP)": "110000000000000",
    "xe bị che sớm": "101111111111111",
}
HIGH, LOW = 0.5, 0.1     # ngưỡng điểm ByteTrack. Thử HIGH = 0.25: det của T2 ở ③ lên tầng 1
GATE_1, GATE_2 = 9.21, 5.99
N_FRAMES = 40            # panel ④
GHOST_P = 0.9            # ④: xác suất "bóng phản xạ" cố định hiện ra mỗi khung (điểm thấp)
CLUTTER = 2              # ④: số det nhiễu điểm thấp rải ngẫu nhiên mỗi khung
SEED = 7
# ----------------------------------------------------------------------------------------

STATE_COL = {"tentative": GOLD, "confirmed": GREEN, "deleted": RED}


def new_track(z, pos_var=0.5):
    """Tạo track mới giống ``tracker.py``: tentative, ``hits = 1``."""
    P = np.eye(4)
    P[:2, :2] *= pos_var
    return {"x": np.r_[z, 0.0, 0.0], "P": P, "state": "tentative" if N_INIT > 1 else "confirmed",
            "hits": 1, "time_since_update": 0}


def run_pattern(pattern):
    """Chạy ``lifecycle_step`` theo chuỗi 0/1, trả list ``(matched, state, time_since_update)`` mỗi khung."""
    tr = new_track(np.zeros(2))
    out = [(True, tr["state"], 0)]
    for ch in pattern[1:]:
        lifecycle_step(tr, ch == "1", n_init=N_INIT, max_age=MAX_AGE)
        out.append((ch == "1", tr["state"], tr["time_since_update"]))
        if tr["state"] == "deleted":
            break
    return out


fig, axs = new_figure("CP3 · Vòng đời track và ByteTrack",
                      "lifecycle_step (TODO 5) quyết định track sống / chết · "
                      "two_stage_associate (TODO 6) cứu track bằng detection điểm thấp")

# --- ① timeline vòng đời ----------------------------------------------------------------
ax = axs[0, 0]
names = list(PATTERNS)
n_f = max(len(p) for p in PATTERNS.values())
for row, name in enumerate(names):
    y = len(names) - 1 - row
    for f, (m, st, _) in enumerate(run_pattern(PATTERNS[name])):
        ax.add_patch(FancyBboxPatch((f - 0.42, y - 0.34), 0.84, 0.68,
                                    boxstyle="round,pad=0,rounding_size=0.18",
                                    fc=STATE_COL[st], ec="white", lw=1.2, alpha=0.9))
        ax.text(f, y, "✓" if m else "✗", ha="center", va="center", color="white", fontsize=9, weight="bold")
    ax.text(-0.75, y, name, ha="right", va="center", fontsize=8.5, color=TEXT)
ax.set_xlim(-4.6, n_f - 0.3)
ax.set_ylim(-0.7, len(names) - 0.3)
ax.set_xticks(range(0, n_f, 2))
ax.set_yticks([])
ax.set_xlabel("khung")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[Patch(fc=c, label=s) for s, c in STATE_COL.items()], loc="upper center",
          bbox_to_anchor=(0.5, -0.2), ncol=3)
ax.set_title(f"① n_init = {N_INIT}: tentative trượt 1 lần là bị xoá")

# --- ② track confirmed coast tới max_age --------------------------------------------------
ax = axs[0, 1]
pat = "1111" + "0" * max(1, MAX_AGE - 1) + "1" + "0" * (MAX_AGE + 3)
hist = run_pattern(pat)
fr = np.arange(len(hist))
tsu = [h[2] for h in hist]
for f, (_, st, _) in enumerate(hist):
    ax.axvspan(f - 0.5, f + 0.5, color=STATE_COL[st], alpha=0.16, lw=0)
ax.step(fr, tsu, where="mid", color=DEEP, lw=2)
ax.scatter(fr, tsu, s=36, zorder=3, color=[GREEN if h[0] else SURFACE for h in hist],
           edgecolors=[GREEN if h[0] else DEEP for h in hist], lw=1.3)
ax.axhline(MAX_AGE, color=RED, ls=(0, (4, 3)), lw=1.3)
ax.text(0, MAX_AGE + 0.3, f"max_age = {MAX_AGE}", color=RED, fontsize=8.5)
ax.annotate("ghép lại → reset 0", (pat.index("1", 4), 0), (pat.index("1", 4) - 2.5, MAX_AGE * 0.55),
            fontsize=8.5, arrowprops=dict(arrowstyle="->", color=MUTED), bbox=NOTE)
ax.annotate("vượt max_age → xoá", (fr[-1], tsu[-1]), (fr[-1] - 6.5, tsu[-1] + 0.6), fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color=RED), bbox=NOTE)
ax.set_ylim(-0.5, MAX_AGE + 2.2)
ax.set_xlabel("khung")
ax.set_ylabel("time_since_update")
ax.set_title("② Track confirmed được coast, quá max_age mới chết")

# --- ③ cảnh ByteTrack hai tầng ------------------------------------------------------------
ax = axs[1, 0]
R3 = np.eye(2) * 0.3
trk = np.array([[2.0, 6.0], [8.0, 6.0], [5.0, 2.0]])
det = np.array([[2.9, 6.6], [7.0, 5.3], [6.2, 2.9], [10.5, 3.6], [11.0, 7.5]])
score = np.array([0.9, 0.85, 0.3, 0.2, 0.8])
note = ["", "", "bị che, điểm thấp", "nhiễu", "vật mới"]
tracks3 = [new_track(p, 0.6) for p in trk]


def cost3(tids, dids):
    xs = np.array([tracks3[i]["x"] for i in tids])
    Ps = np.array([tracks3[i]["P"] for i in tids])
    return mahalanobis_cost(xs, Ps, det[dids], np.repeat(R3[None], len(dids), 0), gate=1e12)


m3, _, free3 = two_stage_associate(cost3, [0, 1, 2], score, HIGH, LOW, gate_1=GATE_1, gate_2=GATE_2)
for i, p in enumerate(trk):
    S = tracks3[i]["P"][:2, :2] + R3
    ellipse(ax, p, S, SOFT, PINK, .5, n_sigma=np.sqrt(GATE_1), lw=1)
    ax.scatter(*p, s=300, color=DEEP, zorder=3)
    ax.text(*p, f"T{i}", color="white", ha="center", va="center", fontsize=8, weight="bold", zorder=4)
for ti, dj in m3:
    hi = score[dj] >= HIGH
    ax.plot(*zip(trk[ti], det[dj]), color=DEEP if hi else GOLD, lw=2.2, ls="-" if hi else (0, (3, 2)), zorder=2)
matched_d = {dj for _, dj in m3}
for j, (p, s) in enumerate(zip(det, score)):
    hi = s >= HIGH
    ax.scatter(*p, s=110, marker="D", zorder=3, color=WOOD if hi else SURFACE, edgecolors=WOOD, lw=1.6)
    lab = f"{s:.2f}" + (f"\n{note[j]}" if note[j] else "")
    if j not in matched_d:
        lab += "\n→ mở track mới" if j in free3 else ("\n→ bỏ" if s >= LOW else "\n→ dưới low, bỏ")
    col = GREEN if j in free3 else (RED if j not in matched_d else TEXT)
    ax.text(p[0] + 0.35, p[1] - 0.15, lab, fontsize=7.5, color=col, va="top")
ax.plot([], [], color=DEEP, lw=2.2, label=f"tầng 1 (score ≥ {HIGH:g})")
ax.plot([], [], color=GOLD, lw=2.2, ls=(0, (3, 2)), label=f"tầng 2 ({LOW:g} ≤ score < {HIGH:g})")
ax.legend(loc="lower right")
ax.set_xlim(0, 14)
ax.set_ylim(-0.8, 8.8)
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("③ Tầng 2 cứu T2 bằng det điểm thấp")


# --- ④ cho det điểm thấp mở track mới thì sao? -------------------------------------------
def frame_dets(rng, f):
    """Một khung: 1 xe thật (điểm cao) + bóng phản xạ cố định + nhiễu ngẫu nhiên (điểm thấp)."""
    zs = [[2.0 + 0.35 * f, 3.0]]
    sc = [0.85]
    if rng.random() < GHOST_P:
        zs.append([10.0 + rng.normal(0, 0.2), 8.0 + rng.normal(0, 0.2)])
        sc.append(rng.uniform(LOW, HIGH))
    for _ in range(CLUTTER):
        zs.append([rng.uniform(0, 20), rng.uniform(0, 10)])
        sc.append(rng.uniform(LOW, HIGH))
    return np.array(zs), np.array(sc)


def simulate(spawn_low):
    """Mini tracker giống ``tracker.py``; ``spawn_low=True`` coi mọi det là điểm cao (được mở track)."""
    rng = np.random.default_rng(SEED)
    tracks, n_conf, spawned = [], [], 0
    R4 = np.eye(2) * 0.2
    for f in range(N_FRAMES):
        zs, sc = frame_dets(rng, f)
        tracks = [t for t in tracks if t["state"] != "deleted"]

        def cost_fn(tids, dids):
            if not tids or not dids:
                return np.zeros((len(tids), len(dids)))
            xs = np.array([tracks[i]["x"] for i in tids])
            Ps = np.array([tracks[i]["P"] for i in tids])
            return mahalanobis_cost(xs, Ps, zs[dids], np.repeat(R4[None], len(dids), 0), gate=1e12)

        active = [i for i, t in enumerate(tracks) if t["state"] == "confirmed"]
        tent = [i for i, t in enumerate(tracks) if t["state"] == "tentative"]
        matches, _, free = two_stage_associate(cost_fn, active, sc, LOW if spawn_low else HIGH, LOW,
                                               gate_1=GATE_1, gate_2=GATE_2)
        if tent and free:
            mt, _, uf = associate(cost_fn(tent, free), max_cost=GATE_1)
            matches += [(tent[i], free[j]) for i, j in mt]
            free = [free[j] for j in uf]
        hit = {}
        for ti, dj in matches:
            tracks[ti]["x"][:2] = zs[dj]
            hit[ti] = True
        for i, t in enumerate(tracks):
            lifecycle_step(t, hit.get(i, False), n_init=N_INIT, max_age=MAX_AGE)
        for dj in free:
            tracks.append(new_track(zs[dj]))
            spawned += 1
        n_conf.append(sum(t["state"] == "confirmed" for t in tracks))
    return np.array(n_conf), spawned


ax = axs[1, 1]
conf_a, sp_a = simulate(True)
conf_b, sp_b = simulate(False)
fr = np.arange(N_FRAMES)
ax.step(fr, conf_a, where="mid", color=RED, lw=2, label="det thấp cũng mở track")
ax.step(fr, conf_b, where="mid", color=GREEN, lw=2, label="ByteTrack (chỉ det cao mở)")
ax.axhline(1, color=MUTED, ls=(0, (2, 2)), lw=1, label="đáp án đúng: 1 xe")
ax.text(N_FRAMES * 0.97, max(conf_a.max(), 2) * 0.55,
        f"track sinh ra:\n  mở cả det thấp: {sp_a}\n  ByteTrack: {sp_b}",
        ha="right", fontsize=8.5, bbox=NOTE)
ax.set_ylim(0, max(conf_a.max(), 2) + 1)
ax.set_xlabel("khung")
ax.set_ylabel("số track confirmed")
ax.legend(loc="upper left")
ax.set_title("④ Det điểm thấp mở track → bóng ma thành FP")

finish(fig, axs)
