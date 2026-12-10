# -*- coding: utf-8 -*-
"""
T2 实验代码：从等高线到条件数 —— 梯度下降收敛速率的几何解释与定量预测

对应教材：第 4 章《线性回归》4.3（标准化）、4.5（梯度下降）、4.6（学习率）
运行：python t2_condition_number_gd.py
输出：t2_figures/*.png（4 张图）、t2_results.json（全部实测数值）

实验一：二维几何；实验二：5维条件数扫描；
实验三：California Housing标准化前后；实验四：学习率边界扫描。
"""
import json
import os
import platform
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "t2_figures")
os.makedirs(FIG_DIR, exist_ok=True)
SEED = 20261209
EPS = 1e-6
RESULTS = {}


def spectral(X):
    """计算H=X'X/N的特征值、条件数、最优步长、临界步长和压缩因子。"""
    H = X.T @ X / X.shape[0]
    lam = np.clip(np.linalg.eigvalsh(H), 1e-300, None)
    lmax, lmin = float(lam[-1]), float(lam[0])
    kappa = lmax / lmin
    return lam, kappa, 2.0 / (lmax + lmin), 2.0 / lmax, (kappa - 1.0) / (kappa + 1.0)


def gd_quadratic(X, y, eta, n_iter, theta_star=None, tol=None):
    """全批量梯度下降；相对误差以lstsq参照解计算。"""
    n, d = X.shape
    if theta_star is None:
        theta_star = np.linalg.lstsq(X, y, rcond=None)[0]
    w = np.zeros(d)
    e0 = np.linalg.norm(w - theta_star)
    rel, mse = [1.0], []
    for _ in range(n_iter):
        r = X @ w - y
        mse.append(float(r @ r) / n)
        w = w - eta * (X.T @ r) / n
        rel.append(float(np.linalg.norm(w - theta_star)) / e0)
        if tol is not None and rel[-1] <= tol:
            break
    r = X @ w - y
    mse.append(float(r @ r) / n)
    return np.asarray(rel), np.asarray(mse), w


def empirical_rate(rel, lo=1e-10, hi=1e-3):
    """在指定误差窗口拟合ln(error)，返回经验收敛因子。"""
    rel = np.clip(np.asarray(rel, float), 1e-300, None)
    idx = np.where((rel <= hi) & (rel >= lo))[0]
    if len(idx) < 5:
        idx = np.arange(max(len(rel) - 200, 1), len(rel))
    t = idx.astype(float)
    A = np.vstack([t, np.ones_like(t)]).T
    return float(np.exp(np.linalg.lstsq(A, np.log(rel[idx]), rcond=None)[0][0]))


def first_below(rel, eps=EPS):
    idx = np.where(np.asarray(rel) <= eps)[0]
    return int(idx[0]) if len(idx) else None


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer, int)):
        return int(o)
    return o


def exp1_geometry():
    rng = np.random.default_rng(SEED)
    n = 400
    cases = [("(a) $r=0$，已标准化", 0.0, 1.0),
             ("(b) $r=0.99$，已标准化", 0.99, 1.0),
             ("(c) $r=0.99$，第二特征 ×100", 0.99, 100.0)]
    out = []
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0))
    for ax, (title, r, s2) in zip(axes[:2], cases[:2]):
        z1, z2 = rng.normal(size=n), rng.normal(size=n)
        x1 = z1
        x2 = r * z1 + np.sqrt(1 - r ** 2) * z2
        X = np.column_stack([x1, s2 * x2])
        y = x1 - 1.5 * x2 + 0.3 * rng.normal(size=n)
        lam, kappa, eta_opt, eta_crit, rho = spectral(X)
        w_star = np.linalg.lstsq(X, y, rcond=None)[0]
        H = X.T @ X / n
        c1 = np.linspace(w_star[0] - 2.2, w_star[0] + 2.2, 240)
        c2 = np.linspace(w_star[1] - 2.2 / s2, w_star[1] + 2.2 / s2, 240)
        W1, W2 = np.meshgrid(c1, c2)
        D1, D2 = W1 - w_star[0], W2 - w_star[1]
        J = 0.5 * (H[0, 0] * D1 ** 2 + 2 * H[0, 1] * D1 * D2 + H[1, 1] * D2 ** 2)
        w = np.zeros(2)
        path = [w.copy()]
        for _ in range(60):
            w = w - eta_opt * (X.T @ (X @ w - y)) / n
            path.append(w.copy())
        path = np.array(path)
        rel60 = float(np.linalg.norm(path[-1] - w_star) / np.linalg.norm(w_star))
        ax.contour(W1, W2, J, levels=14, cmap="Blues", linewidths=0.8)
        ax.plot(path[:, 0], path[:, 1], "o-", color="crimson", ms=2.2, lw=1.0, label="梯度下降轨迹（60步）")
        ax.plot(*w_star, "k*", ms=13, label="最优解 $w^*$")
        ax.set_title(title, fontsize=8.2)
        ax.set_xlabel("$w_1$", fontsize=7.5)
        ax.set_ylabel("$w_2$", fontsize=7.5)
        ax.tick_params(labelsize=6.6)
        if r == 0.0:
            ax.legend(fontsize=6.0, loc="upper right", framealpha=0.92)
        ax.text(0.03, 0.05, f"$\\kappa$ = {kappa:.4g}\n$\\eta^*$ = {eta_opt:.3g}",
                transform=ax.transAxes, fontsize=7.0, va="bottom",
                bbox=dict(fc="white", ec="0.7", alpha=0.9))
        out.append(dict(case=title, r=r, scale2=s2, kappa=kappa, eta_opt=eta_opt, eta_crit=eta_crit, rel_err_60=rel60))
        print(f"[E1] {title}: kappa={kappa:.4g}, 60步相对误差={rel60:.3e}")
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    x1 = z1
    x2 = 0.99 * z1 + np.sqrt(1 - 0.99 ** 2) * z2
    Xc = np.column_stack([x1, 100.0 * x2])
    yc = x1 - 1.5 * x2 + 0.3 * rng.normal(size=n)
    lam, kappa_c, eta_c, _, _ = spectral(Xc)
    w_star_c = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    w = np.zeros(2)
    for _ in range(60):
        w = w - eta_c * (Xc.T @ (Xc @ w - yc)) / n
    rel60c = float(np.linalg.norm(w - w_star_c) / np.linalg.norm(w_star_c))
    out.append(dict(case=cases[2][0], r=0.99, scale2=100.0, kappa=kappa_c,
                    eta_opt=eta_c, eta_crit=2.0 / float(lam[-1]), rel_err_60=rel60c))
    print(f"[E1] (c): kappa={kappa_c:.4g}, 60步相对误差={rel60c:.3e}")
    ax = axes[2]
    names = [f"(a)\n$\\kappa$={out[0]['kappa']:.3g}", f"(b)\n$\\kappa$={out[1]['kappa']:.3g}", f"(c)\n$\\kappa$={out[2]['kappa']:.2g}"]
    vals = [o["rel_err_60"] for o in out]
    bars = ax.bar(names, vals, color=["#4C72B0", "#DD8452", "#C44E52"], width=0.55)
    ax.set_yscale("log")
    ax.axhline(1.0, ls=":", color="gray", lw=1)
    ax.set_ylim(1e-4, 8)
    for b, v in zip(bars, vals):
        va = "bottom" if v >= 1e-3 else "top"
        y_text = min(v * 1.6, 4.0) if va == "bottom" else max(v * 0.5, 1.5e-4)
        ax.text(b.get_x() + b.get_width() / 2, y_text, f"{v:.1e}", ha="center", va=va, fontsize=6.8)
    ax.set_ylabel("60步后相对误差", fontsize=7.5)
    ax.set_title("(c) 同样60步，进展悬殊", fontsize=8.0)
    ax.tick_params(labelsize=6.6)
    ax.grid(alpha=0.3, axis="y")
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.18, top=0.88, wspace=0.32)
    fig.savefig(os.path.join(FIG_DIR, "fig1_geometry.png"), bbox_inches="tight")
    plt.close(fig)
    RESULTS["exp1_geometry"] = out


def _hessian_from_kappa(kappa, d=5, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    lam = np.geomspace(1.0, float(kappa), d)
    return Q @ np.diag(lam) @ Q.T, lam


def exp2_kappa_sweep():
    kappas = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    records, curves = [], {}
    for kappa in kappas:
        H, lam = _hessian_from_kappa(kappa, seed=SEED + kappa)
        eta_opt = 2.0 / (lam.max() + lam.min())
        rho_th = (kappa - 1) / (kappa + 1)
        t_pred = 1 if kappa == 1 else int(np.ceil(np.log(EPS) / np.log(rho_th)))
        rng = np.random.default_rng(SEED + 7 * kappa)
        e = rng.normal(size=5)
        e /= np.linalg.norm(e)
        rel = [1.0]
        for _ in range(max(int(40 * kappa), 400)):
            e = e - eta_opt * (H @ e)
            rel.append(float(np.linalg.norm(e)))
            if rel[-1] <= 1e-11:
                break
        rel = np.asarray(rel)
        t_meas = first_below(rel)
        rho_emp = empirical_rate(rel)
        if kappa in (10, 100, 1000):
            curves[kappa] = rel[: int(12 * kappa) + 5]
        records.append(dict(kappa=kappa, eta_opt=float(eta_opt), rho_theory=float(rho_th),
                            t_theory=t_pred, t_measured=t_meas, rho_empirical=rho_emp,
                            ratio_t=(t_meas / t_pred) if t_meas else None,
                            rel_err_at_t_theory=float(rel[min(t_pred, len(rel) - 1)])))
        print(f"[E2] kappa={kappa}: t_theory={t_pred}, t_measured={t_meas}, rho_emp={rho_emp:.6f}")
    kk = np.array([r["kappa"] for r in records], float)
    tt = np.array([r["t_measured"] for r in records], float)
    m = kk >= 50
    slope = float(np.polyfit(np.log(kk[m]), np.log(tt[m]), 1)[0])
    kappa = 1000
    H, lam = _hessian_from_kappa(kappa, seed=SEED + kappa)
    lam_max, lam_min = float(lam.max()), float(lam.min())
    eta_crit = 2.0 / lam_max
    scan = []
    for ratio in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]:
        eta = ratio * eta_crit
        rng = np.random.default_rng(SEED + 99)
        e = rng.normal(size=5)
        e /= np.linalg.norm(e)
        rel = [1.0]
        for _ in range(150000):
            e = e - eta * (H @ e)
            rel.append(float(np.linalg.norm(e)))
            if rel[-1] <= 1e-10 or rel[-1] > 1e8:
                break
        rho_emp = empirical_rate(np.asarray(rel), lo=1e-10, hi=1e-2)
        rho_th = max(abs(1 - eta * lam_max), abs(1 - eta * lam_min))
        scan.append(dict(eta_ratio=ratio, eta=float(eta), rho_empirical=rho_emp, rho_theory=float(rho_th), rel_abs=None))
        print(f"[E2b] eta/eta_crit={ratio}: rho_th={rho_th:.6f}, rho_emp={rho_emp:.6f}")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85))
    ax = axes[0]
    ax.loglog(kk, tt, "o", color="crimson", ms=5.5, label="实测迭代轮数")
    ax.loglog(kk, [r["t_theory"] for r in records], "s--", color="steelblue", ms=4.5, mfc="none", label="理论轮数")
    ax.loglog(kk, tt[1] * kk / kk[1], ":", color="gray", lw=1.2, label="斜率1参考线")
    ax.set_xlabel("条件数 $\\kappa$", fontsize=7.5)
    ax.set_ylabel("收敛到 $10^{-6}$ 所需轮数", fontsize=7.5)
    ax.set_title(f"(a) 轮数与$\\kappa$成正比（斜率{slope:.2f}）", fontsize=8.2)
    ax.tick_params(labelsize=6.6); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=6.3)
    ax = axes[1]
    for k_, rel in curves.items():
        ax.semilogy(np.arange(len(rel)), np.clip(rel, 1e-18, None), lw=1.5, label=f"$\\kappa$={k_}")
    ax.axhline(EPS, ls=":", color="gray", lw=1.0)
    ax.set_xlabel("迭代轮数", fontsize=7.5); ax.set_ylabel("相对参数误差", fontsize=7.5)
    ax.set_title("(b) 半对数坐标下为直线", fontsize=8.2)
    ax.tick_params(labelsize=6.6); ax.set_ylim(1e-18, 3); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=6.3)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig2_kappa_sweep.png"), bbox_inches="tight")
    plt.close(fig)
    RESULTS["exp2_kappa_sweep"] = dict(records=records, slope_loglog=slope, eta_scan_kappa1000=scan)


def exp3_real_data():
    data = fetch_california_housing()
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    Xtr_raw = np.column_stack([np.ones(len(Xtr)), Xtr])
    Xte_raw = np.column_stack([np.ones(len(Xte)), Xte])
    sc = StandardScaler().fit(Xtr)
    Xtr_std = np.column_stack([np.ones(len(Xtr)), sc.transform(Xtr)])
    Xte_std = np.column_stack([np.ones(len(Xte)), sc.transform(Xte)])
    res = {}
    for tag, A in [("raw", Xtr_raw), ("std", Xtr_std)]:
        lam, kappa, eta_opt, eta_crit, rho = spectral(A)
        res[tag] = dict(kappa=kappa, lam_max=float(lam[-1]), lam_min=float(lam[0]),
                        eta_opt=eta_opt, eta_crit=eta_crit, rho=rho,
                        spectrum=[float(v) for v in lam], cond_X=float(np.linalg.cond(A)))
        print(f"[E3] {tag}: kappa={kappa:.4e}, eta_opt={eta_opt:.4e}")
    lam_s, k_s, eta_s, crit_s, rho_s = spectral(Xtr_std)
    t0 = time.perf_counter()
    rel_s, mse_s, w_s = gd_quadratic(Xtr_std, ytr, eta_s, 6000, tol=1e-10)
    t_std = time.perf_counter() - t0
    rho_emp_s = empirical_rate(rel_s)
    t_meas_s = first_below(rel_s)
    t_pred_s = int(np.ceil(np.log(EPS) / np.log(rho_s)))
    lam_r, k_r, eta_r, crit_r, rho_r = spectral(Xtr_raw)
    t0 = time.perf_counter()
    rel_r, mse_r, w_r = gd_quadratic(Xtr_raw, ytr, eta_r, 20000)
    t_raw = time.perf_counter() - t0
    rho_emp_r = empirical_rate(rel_r, lo=1e-30, hi=1e-6)
    t_pred_r = int(np.ceil(np.log(EPS) / np.log(rho_r)))
    lr = LinearRegression().fit(Xtr, ytr)
    res["sklearn"] = dict(rmse_train=float(np.sqrt(np.mean((lr.predict(Xtr) - ytr) ** 2))),
                          rmse_test=float(np.sqrt(np.mean((lr.predict(Xte) - yte) ** 2))))
    res["std"].update(rel_curve=[float(v) for v in rel_s[::5]], mse_curve=[float(v) for v in mse_s[::5]],
                      t_measured=t_meas_s, t_theory=t_pred_s, rho_empirical=rho_emp_s, wall_time_s=t_std,
                      rmse_train=float(np.sqrt(np.mean((Xtr_std @ w_s - ytr) ** 2))),
                      rmse_test=float(np.sqrt(np.mean((Xte_std @ w_s - yte) ** 2))), epochs_run=len(rel_s) - 1)
    res["raw"].update(rel_curve=[float(v) for v in rel_r[::100]], mse_curve=[float(v) for v in mse_r[::100]],
                      t_theory=t_pred_r, rho_empirical=rho_emp_r, wall_time_s=t_raw, rel_err_final=float(rel_r[-1]),
                      rmse_train=float(np.sqrt(np.mean((Xtr_raw @ w_r - ytr) ** 2))),
                      rmse_test=float(np.sqrt(np.mean((Xte_raw @ w_r - yte) ** 2))), epochs_run=len(rel_r) - 1,
                      projected_years=t_raw / 20000 * t_pred_r / 3600 / 24 / 365)
    print(f"[E3] std: theory={t_pred_s}, measured={t_meas_s}; raw: 20000轮误差={rel_r[-1]:.6f}")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85))
    ax = axes[0]
    ax.loglog(np.arange(len(rel_s)) + 1, np.clip(rel_s, 1e-17, None), color="steelblue", lw=1.6, label=f"标准化后（$\\kappa$={k_s:.1f}）")
    ax.loglog(np.arange(len(rel_r)) + 1, np.clip(rel_r, 1e-17, None), color="crimson", lw=1.6, label=f"未标准化（$\\kappa$={k_r:.2e}）")
    ax.axhline(EPS, ls=":", color="gray", lw=1.0, label="目标精度 $10^{-6}$")
    ax.axvline(t_meas_s, ls="--", color="steelblue", lw=1.1); ax.axvline(t_pred_r, ls="--", color="crimson", lw=1.1)
    ax.text(1.25, 4e-11, f"实测{t_meas_s}轮", fontsize=6.6, color="steelblue", va="center", ha="left")
    ax.text(t_pred_r * 0.6, 0.35, f"理论需{t_pred_r:.2e}轮\n（约{res['raw']['projected_years']:.1f}年，按本次速度外推）", fontsize=7.0, color="crimson", ha="right", va="top")
    ax.set_xlabel("迭代轮数（对数）", fontsize=7.5); ax.set_ylabel("相对误差（对数）", fontsize=7.5)
    ax.set_title("(a) 同精度所需轮数相差 $10^9$ 倍", fontsize=8.2)
    ax.tick_params(labelsize=6.6); ax.set_ylim(1e-17, 3); ax.set_xlim(1, 1e13); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=6.0, loc="lower right")
    ax = axes[1]
    ax.semilogx(np.arange(len(mse_s)) + 1, mse_s, color="steelblue", lw=1.6, label="标准化后训练MSE")
    ax.semilogx(np.arange(len(mse_r)) + 1, mse_r, color="crimson", lw=1.6, label="未标准化训练MSE")
    ax.axhline(res["sklearn"]["rmse_train"] ** 2, ls="--", color="gray", lw=1.1, label="最小二乘最优MSE")
    ax.set_xlabel("迭代轮数（对数）", fontsize=7.5); ax.set_ylabel("训练MSE", fontsize=7.5)
    ax.set_title("(b) 一条落到最优，一条停在1.94", fontsize=8.2)
    ax.tick_params(labelsize=6.6); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=6.3)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig3_real_data.png"), bbox_inches="tight")
    plt.close(fig)
    RESULTS["exp3_real_data"] = res


def exp4_eta_scan():
    data = fetch_california_housing()
    Xtr, _, ytr, _ = train_test_split(data.data, data.target, test_size=0.2, random_state=SEED)
    sc = StandardScaler().fit(Xtr)
    A = np.column_stack([np.ones(len(Xtr)), sc.transform(Xtr)])
    lam, kappa, eta_opt, eta_crit, rho = spectral(A)
    ratios = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0, 1.002, 1.005, 1.01, 1.02, 1.05]
    keep = (0.98, 1.0, 1.002)
    curves, rows = {}, []
    for ratio in ratios:
        eta = ratio * eta_crit
        t0 = time.perf_counter()
        with np.errstate(over="ignore", invalid="ignore"):
            rel, mse, _ = gd_quadratic(A, ytr, eta, 20000, tol=EPS)
        dt = time.perf_counter() - t0
        if ratio in keep:
            curves[ratio] = rel[: min(len(rel), 4000)]
        rows.append(dict(eta_ratio=ratio, eta=float(eta), epochs=first_below(rel), epochs_run=len(rel) - 1,
                         rel_err=float(rel[-1]), mse_final=float(mse[-1]), mse_ratio=float(mse[-1] / mse[0]),
                         time_s=dt, overflow=bool(not np.isfinite(rel[-1]))))
        print(f"[E4] eta/eta_crit={ratio}: 轮数={rows[-1]['epochs']}, 最终误差={rel[-1]:.3e}")
    best = min([r for r in rows if r["epochs"]], key=lambda r: r["epochs"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    ok = [r for r in rows if r["epochs"]]
    bad = [r for r in rows if not r["epochs"]]
    ax.semilogy([r["eta_ratio"] for r in ok], [r["epochs"] for r in ok], "o-", color="crimson", ms=5.5, label="实测收敛轮数")
    top = max(r["epochs"] for r in ok) * 2.2
    ax.plot([r["eta_ratio"] for r in bad], [top] * len(bad), "x", color="k", ms=8, mew=1.6, label="不收敛/数值溢出")
    ax.axvline(kappa / (kappa + 1), ls="--", color="steelblue", lw=1.1); ax.axvline(1.0, ls="--", color="k", lw=1.1)
    ax.text(0.04, 0.95, f"理论最优={kappa/(kappa+1):.3f}\n最低点{best['epochs']}轮", transform=ax.transAxes, fontsize=6.2, va="top", bbox=dict(fc="white", ec="0.75", alpha=0.92))
    ax.set_xlim(0, 1.08); ax.set_ylim(200, top * 1.6)
    ax.set_xlabel("$\\eta/\\eta_{crit}$", fontsize=7.5); ax.set_ylabel("收敛到 $10^{-6}$ 所需轮数", fontsize=7.5)
    ax.tick_params(labelsize=6.6); ax.set_title(f"(a) 轮数呈U形，最低在{best['eta_ratio']}", fontsize=8.2); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=6.2, loc="lower left")
    ax = axes[1]
    styles = {0.98: ("steelblue", "收敛"), 1.0: ("darkorange", "临界"), 1.002: ("crimson", "越界")}
    for r_, rel_v in curves.items():
        c, lab = styles[r_]
        ax.semilogy(np.arange(len(rel_v)) + 1, np.clip(rel_v, 1e-10, 1e12), color=c, lw=1.7, label=lab)
    ax.axhline(1e-6, ls=":", color="gray", lw=1.0, label="目标精度")
    ax.set_xlim(1, 2000); ax.set_ylim(1e-10, 1e12)
    ax.set_xlabel("迭代轮数", fontsize=7.5); ax.set_ylabel("相对参数误差（对数）", fontsize=7.5)
    ax.set_title("(b) 临界点停在平台，越界即爆炸", fontsize=8.2)
    ax.tick_params(labelsize=6.6); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=6.3, loc="upper left")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig4_eta_scan.png"), bbox_inches="tight")
    plt.close(fig)
    RESULTS["exp4_eta_scan"] = dict(kappa=kappa, eta_crit=eta_crit, eta_opt=eta_opt, rows=rows,
                                    best_ratio=best["eta_ratio"], best_epochs=best["epochs"], theory_opt_ratio=kappa/(kappa+1))


def main():
    np.random.seed(SEED)
    exp1_geometry()
    exp2_kappa_sweep()
    exp3_real_data()
    exp4_eta_scan()
    RESULTS["env"] = dict(python=platform.python_version(), numpy=np.__version__,
                          sklearn=__import__("sklearn").__version__, matplotlib=matplotlib.__version__, seed=SEED)
    with open(os.path.join(HERE, "t2_results.json"), "w", encoding="utf-8") as f:
        json.dump(_clean(RESULTS), f, ensure_ascii=False, indent=2)
    print("[done] t2_results.json与t2_figures/已生成")


if __name__ == "__main__":
    main()
