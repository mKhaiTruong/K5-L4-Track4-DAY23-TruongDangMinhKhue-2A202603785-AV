"""CP1 · Trực quan hoá Kalman predict/update (TODO 1-2) bằng chính hàm trong solution.py.

Chạy từ gốc repo:  .venv/Scripts/python.exe learn/vis_cp1_kalman.py
Thử đổi các hằng số ở khối "THỬ ĐỔI" rồi chạy lại để thấy hình thay đổi.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]   # gốc repo
sys.path.insert(0, str(REPO / "src" / "av"))
sys.path.insert(0, str(REPO / "learn"))
from av_lab.solution import kf_predict, kf_update  # noqa: E402
from sakura_style import DEEP, GOLD, MUTED, NOTE, PINK, SOFT, WOOD, ellipse, finish, new_figure  # noqa: E402

# ---- THỬ ĐỔI ---------------------------------------------------------------------------
SIGMA_A = 2.0           # process noise (m/s²). Thử 4.0: vx bám cú rẽ nhanh hơn ở panel ④
MEAS_STD = 0.3          # độ lệch chuẩn phép đo LiDAR (m). Thử 1.0: K nhỏ đi, ước lượng mượt nhưng trễ
TUNNEL = range(20, 35)  # các bước mất phép đo. Thử range(20, 50): hầm dài hơn, ellipse phình to hơn
# ----------------------------------------------------------------------------------------


def gauss(x, mu, var):
    return np.exp(-0.5 * (x - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)


fig, axs = new_figure("CP1 · Kalman filter", "predict (TODO 1) đoán trước · update (TODO 2) sửa bằng phép đo")

# --- ① ví dụ 1-D trên lớp ---------------------------------------------------------------
ax = axs[0, 0]
x1, P1, nis = kf_update(np.array([10.0, 0.0]), np.diag([4.0, 1.0]), np.array([12.0]),
                        np.array([[1.0]]), np.array([[1.0, 0.0]]))
xs = np.linspace(4, 17, 400)
ax.fill_between(xs, gauss(xs, 10, 4), color=GOLD, alpha=.30, lw=0, label="dự đoán  10 · var 4")
ax.fill_between(xs, gauss(xs, 12, 1), color=WOOD, alpha=.25, lw=0, label="phép đo  12 · var 1")
ax.plot(xs, gauss(xs, x1[0], P1[0, 0]), color=DEEP, lw=2.6,
        label=f"sau update  {x1[0]:.1f} · var {P1[0, 0]:.1f}")
ax.axvline(x1[0], color=DEEP, ls=(0, (2, 3)), lw=1.2)
ax.set_title("① Ví dụ 1-D: kết quả nghiêng về phép đo")
ax.text(0.03, 0.95, "K = 4/(4+1) = 0.8\nx' = 10 + 0.8·2 = 11.6\nP' = 0.2·4 = 0.8",
        transform=ax.transAxes, va="top", fontsize=8.5, bbox=NOTE)
ax.legend(loc="upper right")
ax.set_xlabel("vị trí (m)")
ax.set_ylim(0, 0.78)

# --- mô phỏng 2-D: xe chạy thẳng rồi rẽ, có "hầm" không phép đo -----------------------
rng = np.random.default_rng(3)
dt, n = 0.1, 60
tunnel = TUNNEL
truth, p, v = [], np.array([0.0, 0.0]), np.array([8.0, 0.0])
for k in range(n):
    if k >= 25:
        v = v + np.array([-0.4, 0.9]) * dt * 4          # rẽ trái
    p = p + v * dt
    truth.append(p.copy())
truth = np.array(truth)
R = np.eye(2) * MEAS_STD ** 2
x, P = np.zeros(4), np.diag([1.0, 1.0, 25.0, 25.0])   # chưa biết vận tốc
est, Ptrace, vx, phase, meas = [], [], [], [], []
for k in range(n):
    x, P = kf_predict(x, P, dt, SIGMA_A)
    Ptrace.append(("predict", k * dt, P[0, 0]))
    if k in tunnel:
        phase.append("predict")
    else:
        z = truth[k] + rng.normal(0, MEAS_STD, 2)
        meas.append(z)
        x, P, _ = kf_update(x, P, z, R)
        phase.append("update")
        Ptrace.append(("update", k * dt + 0.05, P[0, 0]))
    est.append((x.copy(), P.copy()))
    vx.append(x[2])
meas = np.array(meas)
t0, t1 = tunnel[0] * dt, tunnel[-1] * dt + dt

# --- ② quỹ đạo + ellipse 2σ -------------------------------------------------------------
ax = axs[0, 1]
for k, (xe, Pe) in enumerate(est):
    if phase[k] == "predict":
        ellipse(ax, xe[:2], Pe[:2, :2], GOLD, GOLD, .22)
    elif k % 3 == 0:
        ellipse(ax, xe[:2], Pe[:2, :2], SOFT, PINK, .9)
ax.plot(truth[:, 0], truth[:, 1], color=MUTED, lw=1.4, ls=(0, (4, 3)), label="đường thật")
ax.scatter(meas[:, 0], meas[:, 1], s=11, color=WOOD, alpha=.75, lw=0, label="phép đo LiDAR")
estp = np.array([e[0][:2] for e in est])
ax.plot(estp[:, 0], estp[:, 1], color=DEEP, lw=2.2, label="ước lượng")
ax.scatter([], [], s=70, color=GOLD, alpha=.5, label="2σ trong hầm")
ax.scatter([], [], s=70, fc=SOFT, ec=PINK, label="2σ sau update")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title("② Trong hầm ellipse phình, có đo lại thì co")
ax.legend(loc="upper left", ncol=1)
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")

# --- ③ răng cưa của P -------------------------------------------------------------------
ax = axs[1, 0]
ax.axvspan(t0, t1, color=GOLD, alpha=.16, lw=0, label="hầm: chỉ predict")
ax.plot([t for _, t, _ in Ptrace], [v for *_, v in Ptrace], color=DEEP, lw=1.3)
for ph, col, lab in (("predict", GOLD, "sau predict (+Q)"), ("update", PINK, "sau update")):
    pts = [(t, v) for p_, t, v in Ptrace if p_ == ph]
    ax.scatter(*zip(*pts), s=13, color=col, ec="white", lw=0.5, zorder=3, label=lab)
ax.set_yscale("log")
ax.set_title("③ P[0,0]: predict tăng, update giảm")
ax.set_xlabel("thời gian (s)")
ax.set_ylabel("P[0,0] (m², log)")
ax.legend(loc="upper right")

# --- ④ vận tốc học được dù không đo -----------------------------------------------------
ax = axs[1, 1]
tv = np.arange(n) * dt
ax.axvspan(t0, t1, color=GOLD, alpha=.16, lw=0, label="hầm")
ax.plot(tv, np.gradient(truth[:, 0], dt), color=MUTED, lw=1.4, ls=(0, (4, 3)), label="vx thật")
ax.plot(tv, vx, color=DEEP, lw=2.2, label="vx ước lượng (bắt đầu từ 0)")
ax.set_title("④ Không đo vận tốc, vx vẫn hội tụ")
ax.set_xlabel("thời gian (s)")
ax.set_ylabel("vx (m/s)")
ax.set_ylim(0, 10)
ax.legend(loc="lower left")

finish(fig, axs)
