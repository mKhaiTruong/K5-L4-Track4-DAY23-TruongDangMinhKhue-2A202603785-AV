"""CP4 · Trực quan hoá kiểm NIS (TODO 7) và ORU sau quãng bị che (bonus).

Chạy từ gốc repo:  .venv/Scripts/python.exe learn/vis_cp4_nis_oru.py
Thử đổi các hằng số ở khối "THỬ ĐỔI" rồi chạy lại để thấy hình thay đổi.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]   # gốc repo
sys.path.insert(0, str(REPO / "src" / "av"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "learn"))
from av_lab.solution import CHI2_95, kf_predict, kf_update, nis_check, oru_reupdate  # noqa: E402
from sakura_style import (DEEP, GOLD, GREEN, MUTED, NOTE, PINK, RED, SOFT, SURFACE, WOOD,  # noqa: E402
                          finish, new_figure)

# ---- THỬ ĐỔI ---------------------------------------------------------------------------
DT = 0.1
TRUE_SIGMA_A, TRUE_R_STD = 1.0, 0.3   # nhiễu THẬT của mô phỏng ①②
R_SCALES = (0.25, 1.0, 4.0)           # ①: R bộ lọc giả định = scale · R thật
N_SIM = 800
REPORT_NIS = {"mặc định lab (A)": 2.62, "cấu hình chọn (A)": 0.511}   # số trong report, chỉ để so
SPEED = 8.0          # ③④: xe chạy 8 m/s
OCCLUDED = 20        # ③: số khung bị che. Thử 5: ORU và không ORU gần như trùng
TURN_DEG = 60        # ③④: xe đổi hướng ngay khi bị che. Thử 0: hai đường ở ④ trùng nhau
SIGMA_A_ORU = 2.0
LAB_MAX_AGE = 10     # ④: max_age của cấu hình chốt ở C (report)
GAPS = (1, 2, 3, 5, 8, 10, 15, 20, 30, 40)   # ④: các độ dài quãng che đem quét
N_TRIALS = 30        # ④: số lần lặp mỗi điểm (lấy trung bình)
SEED = 3
# ----------------------------------------------------------------------------------------

DOF = 2
rng = np.random.default_rng(SEED)


def simulate_nis(r_scale, q_scale=1.0, n=N_SIM, burn=30):
    """Chạy KF trên quỹ đạo có nhiễu thật đã biết, trả mảng NIS sau ``burn`` bước đầu."""
    R_true = np.eye(2) * TRUE_R_STD ** 2
    p, v = np.zeros(2), np.array([5.0, 0.0])
    x, P = np.r_[p, 0.0, 0.0], np.diag([1.0, 1.0, 100.0, 100.0])
    out = []
    for k in range(n):
        a = rng.normal(0, TRUE_SIGMA_A, 2)
        p = p + v * DT + 0.5 * a * DT ** 2
        v = v + a * DT
        z = p + rng.multivariate_normal(np.zeros(2), R_true)
        x, P = kf_predict(x, P, DT, TRUE_SIGMA_A * q_scale)
        x, P, nis = kf_update(x, P, z, R_true * r_scale)
        if k >= burn:
            out.append(nis)
    return np.array(out)


def verdict_col(v):
    return {"consistent": GREEN, "overconfident": RED, "underconfident": GOLD}.get(v, MUTED)


fig, axs = new_figure("CP4 · Kiểm NIS và ORU",
                      "nis_check (TODO 7) hỏi: bộ lọc có trung thực về độ bất định không? · "
                      "oru_reupdate (bonus) sửa vận tốc sau quãng bị che")

# --- ① phân phối NIS so với χ²(2) --------------------------------------------------------
ax = axs[0, 0]
lo, hi = CHI2_95[DOF]
ax.axvspan(lo, hi, color=SOFT, alpha=0.6, lw=0, label=f"khoảng 95 % χ²(2) [{lo:g}, {hi:g}]")
xs = np.linspace(0, 14, 300)
ax.plot(xs, 0.5 * np.exp(-xs / 2), color=DEEP, lw=2, label="χ²(2) lý thuyết")
bins = np.linspace(0, 14, 36)
for rs, ls in zip(R_SCALES, ("-", "-", "-")):
    nis = simulate_nis(rs)
    res = nis_check(nis, DOF)
    ax.hist(np.clip(nis, 0, 13.9), bins=bins, density=True, histtype="step", lw=1.8, ls=ls,
            color=verdict_col(res["verdict"]),
            label=f"R×{rs:g}: mean {res['mean']:.2f}, {res['frac_in_95']:.0%} trong 95 % → {res['verdict']}")
ax.set_xlim(0, 14)
ax.set_xlabel("NIS = yᵀ S⁻¹ y")
ax.set_ylabel("mật độ")
ax.legend(loc="upper right", fontsize=7)
ax.set_title("① R đúng thì NIS khớp χ²(2), sai thì lệch")

# --- ② quét Q, R: NIS trung bình ---------------------------------------------------------
ax = axs[0, 1]
scales = np.geomspace(0.1, 10, 13)
ax.axhspan(0.8 * DOF, 1.2 * DOF, color=GREEN, alpha=0.15, lw=0)
ax.text(10.5, 1.2 * DOF + 0.15, "overconfident ↑", color=RED, fontsize=8, ha="right")
ax.text(10.5, 0.8 * DOF - 0.45, "underconfident ↓", color=GOLD, fontsize=8, ha="right")
for kind, col in (("R", DEEP), ("σa", WOOD)):
    means = [simulate_nis(s, 1.0, n=400).mean() if kind == "R" else simulate_nis(1.0, s, n=400).mean()
             for s in scales]
    ax.plot(scales, means, "o-", color=col, lw=2, ms=4, mfc=SURFACE, label=f"đổi {kind} (cái kia đúng)")
for (name, val), ls in zip(REPORT_NIS.items(), ((0, (4, 3)), (0, (1, 2)))):
    ax.axhline(val, color=MUTED, lw=1.1, ls=ls)
    ax.text(0.105, val + 0.12, f"{name}: {val:g}", color=MUTED, fontsize=7.5)
ax.set_xscale("log")
ax.set_ylim(0, 8)
ax.set_xlabel("hệ số nhân của bộ lọc (so với nhiễu thật)")
ax.set_ylabel("NIS trung bình")
ax.legend(loc="upper right")
ax.set_title(f"② Dải xanh = consistent [{0.8 * DOF:g}, {1.2 * DOF:g}]")


# --- ③④ ORU: xe đổi hướng ngay lúc bị che ----------------------------------------------
R_ORU = np.eye(2) * 0.15 ** 2


def oru_scene(occ, turn_deg, rng, n_before=15):
    """Xe đi thẳng, đổi hướng ``turn_deg`` ngay khi bị che ``occ`` khung, rồi được bắt lại.

    Returns:
        dict: ``ps`` quỹ đạo thật, ``zs`` phép đo, ``coast`` vị trí lúc chỉ predict, ``virt`` phép đo ảo,
        ``x_plain`` / ``x_oru`` trạng thái ngay khi bắt lại, ``v_true`` vận tốc thật lúc đó.
    """
    p, ang, ps, vs = np.zeros(2), 0.0, [], []
    for k in range(n_before + occ + 1):
        if k == n_before:
            ang = np.radians(turn_deg)
        v = SPEED * np.array([np.cos(ang), np.sin(ang)])
        p = p + v * DT
        ps.append(p)
        vs.append(v)
    ps = np.array(ps)
    zs = ps + rng.normal(0, 0.15, ps.shape)
    x, P = np.r_[zs[0], 0, 0], np.diag([0.1, 0.1, 100.0, 100.0])
    for k in range(1, n_before):
        x, P = kf_predict(x, P, DT, SIGMA_A_ORU)
        x, P, _ = kf_update(x, P, zs[k], R_ORU)
    x_last, P_last, z_last, z_new = x.copy(), P.copy(), zs[n_before - 1], zs[-1]
    coast = [x[:2]]
    for _ in range(occ + 1):
        x, P = kf_predict(x, P, DT, SIGMA_A_ORU)
        coast.append(x[:2])
    x_plain = kf_update(x, P, z_new, R_ORU)[0]                                     # không ORU
    x_oru = oru_reupdate(x_last, P_last, z_last, z_new, occ + 1, DT, SIGMA_A_ORU, R_ORU)[0]
    virt = [z_last + (z_new - z_last) * i / (occ + 1) for i in range(1, occ + 2)]
    return dict(ps=ps, zs=zs, n_before=n_before, coast=np.array(coast), virt=np.array(virt),
                x_plain=x_plain, x_oru=x_oru, v_true=vs[-1])


ax = axs[1, 0]
sc = oru_scene(OCCLUDED, TURN_DEG, rng)
ax.plot(*sc["ps"].T, color=MUTED, lw=1, ls=(0, (2, 2)), label="quỹ đạo thật")
ax.scatter(*sc["zs"][:sc["n_before"]].T, s=12, color=WOOD, zorder=3, label="phép đo LiDAR")
ax.scatter(*sc["zs"][-1], s=40, color=WOOD, marker="D", zorder=5, label="z_new (bắt lại)")
ax.plot(*sc["coast"].T, color=GOLD, lw=2, ls=(0, (3, 2)), label="coast lúc bị che (chỉ predict)")
ax.scatter(*sc["virt"][:-1].T, s=26, facecolor=SURFACE, edgecolor=PINK, lw=1.3, zorder=4,
           label="phép đo ảo của ORU")
for key, col, name in (("v_true", MUTED, "thật"), ("x_plain", RED, "không ORU"), ("x_oru", GREEN, "có ORU")):
    v = sc[key] if key == "v_true" else sc[key][2:]
    tip = sc["zs"][-1] + v * 0.6
    ax.annotate("", xy=tip, xytext=sc["zs"][-1],
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, mutation_scale=14))
    ax.plot([], [], color=col, lw=2.2, label=f"vận tốc {name}")
    ax.update_datalim([tip + 1.0])            # annotate không tự nới trục: thêm đầu mũi tên vào
ax.autoscale_view()
ax.set_aspect("equal", adjustable="datalim")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.legend(loc="upper left", fontsize=7)
ax.set_title(f"③ Che {OCCLUDED} khung, xe đổi hướng {TURN_DEG}°")

ax = axs[1, 1]
err = np.array([[[np.linalg.norm(s["x_plain"][2:] - s["v_true"]), np.linalg.norm(s["x_oru"][2:] - s["v_true"])]
                 for s in (oru_scene(g, TURN_DEG, rng) for _ in range(N_TRIALS))] for g in GAPS]).mean(1)
ax.axvspan(LAB_MAX_AGE, max(GAPS) * 1.2, color=SOFT, alpha=0.7, lw=0)
ax.text(LAB_MAX_AGE * 1.08, err.max() * 0.93, f"gap > max_age = {LAB_MAX_AGE}:\ntrack đã bị xoá,\nORU không được gọi",
        fontsize=8, color=DEEP, va="top")
ax.plot(GAPS, err[:, 0], "o-", color=RED, lw=2, ms=4, mfc=SURFACE, label="không ORU")
ax.plot(GAPS, err[:, 1], "o-", color=GREEN, lw=2, ms=4, mfc=SURFACE, label="có ORU")
ax.set_xscale("log")
ax.set_xlim(min(GAPS) * 0.9, max(GAPS) * 1.2)
ax.set_xlabel("số khung bị che (log)")
ax.set_ylabel("|v ước lượng − v thật| (m/s)")
ax.legend(loc="lower left")
ax.set_title(f"④ ORU chỉ thắng rõ khi che lâu (TB {N_TRIALS} lần)")

finish(fig, axs)
