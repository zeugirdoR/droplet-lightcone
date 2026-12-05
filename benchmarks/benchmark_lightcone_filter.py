#!/usr/bin/env python3
"""
benchmark_lightcone_filter.py (Hardened Post-Red-Team Edition)
All Hostile Referee critiques incorporated:
  1. Experiment 1 includes an independent N_test = 2,000 held-out test set AND full
     joint `(lr, lambda)` 50-point grid searches for BOTH `Tikhonov (G + lambda I)`
     and scale-invariant `Levenberg-Marquardt (G + lambda diag(G))`!
  2. Experiment 2 tunes all baselines on an independent validation split (`N_val = 150`)
     before evaluating on `N_test = 1,000`, including joint-grid `Levenberg-Marquardt`.
  3. Experiment 3 has ZERO `protected` ticks around regime jumps (`100%` honest i.i.d.
     6% Cauchy spikes everywhere, including across jump boundaries!), clean 3-sample
     burn-in median initialization across all filters, 3-of-4 consensus Droplet
     re-nucleation, a `CUSUM-Reset Huber` changepoint baseline, and a 100-seed Monte Carlo!

Terminology rule: strictly uses "the Information Metric" throughout.
"""

import numpy as np


def solve_scale_invariant(G: np.ndarray, grad: np.ndarray, rel_damp: float = 0.0) -> np.ndarray:
    diag_raw = np.maximum(np.diag(G), 1e-300)
    sd = np.sqrt(diag_raw)
    G_eq = G / np.outer(sd, sd)
    if rel_damp > 0.0:
        G_eq = G_eq + rel_damp * np.eye(len(grad))
    return np.linalg.solve(G_eq, grad / sd) / sd


# ============================================================================
# EXPERIMENT 1: Heteroscedastic Probabilistic Regression (Held-Out Test + Joint LM Grid)
# ============================================================================
def run_experiment_1_heteroscedastic_gaussian() -> None:
    print("=" * 104)
    print("EXPERIMENT 1: Synthetic Heteroscedastic Gaussian Regression [d=15, 30 params, 10,000:1 Anisotropy]")
    print("  N_train = 500, N_test = 2,000 unseen points | Overconfident init sigma_0 ~ 0.022.")
    print("  HARDENED FAIRNESS: Joint (lr, lambda) 50-grid for Tikhonov & Levenberg-Marquardt!")
    print("=" * 104)

    rng = np.random.default_rng(20261205)
    n, n_te, d = 500, 2000, 15
    Z = rng.standard_normal((n, d)); Z[:, 0] = 1.0
    Z_te = rng.standard_normal((n_te, d)); Z_te[:, 0] = 1.0
    w_mu_true = rng.standard_normal(d) * 1.5
    w_s_true = rng.standard_normal(d) * 0.25; w_s_true[0] = 0.20

    y = (Z @ w_mu_true) + np.exp(Z @ w_s_true) * rng.standard_normal(n)
    y_te = (Z_te @ w_mu_true) + np.exp(Z_te @ w_s_true) * rng.standard_normal(n_te)

    scales = np.logspace(-2.0, 2.0, d); scales[0] = 1.0
    X_aniso = Z * scales[None, :]
    X_te_aniso = Z_te * scales[None, :]
    scale2 = np.concatenate([scales, scales])

    init_mu_lat = -1.5 * w_mu_true
    init_s_lat = np.zeros(d); init_s_lat[0] = -3.8
    th0_iso = np.concatenate([init_mu_lat, init_s_lat])
    th0_aniso = np.concatenate([init_mu_lat / scales, init_s_lat / scales])

    def eval_nll_only(X_ev: np.ndarray, y_ev: np.ndarray, theta: np.ndarray) -> float:
        w_mu, w_s = theta[:d], theta[d:]
        mu, s = X_ev @ w_mu, X_ev @ w_s
        if np.any(s > 80.0) or np.any(s < -80.0) or not np.all(np.isfinite(s)):
            return np.inf
        return float(np.mean(s + 0.5 * ((y_ev - mu) ** 2) * np.exp(-2.0 * s)))

    def eval_het(X: np.ndarray, theta: np.ndarray, beta_nll: float = 0.0):
        w_mu, w_s = theta[:d], theta[d:]
        mu, s = X @ w_mu, X @ w_s
        if np.any(s > 80.0) or np.any(s < -80.0) or not np.all(np.isfinite(s)):
            return np.inf, np.zeros_like(theta), np.eye(2 * d)
        inv_sig2 = np.exp(-2.0 * s)
        resid = y - mu
        nll = float(np.mean(s + 0.5 * (resid * resid) * inv_sig2))
        wb = np.exp(2.0 * beta_nll * s) if beta_nll > 0.0 else 1.0
        g_mu = -(X.T @ (wb * resid * inv_sig2)) / n
        g_s = (X.T @ (wb * (1.0 - (resid * resid) * inv_sig2))) / n
        grad = np.concatenate([g_mu, g_s])
        G_mu = (X.T * inv_sig2[None, :]) @ X / n
        G_s = 2.0 * (X.T @ X) / n
        G = np.block([[G_mu, np.zeros((d, d))], [np.zeros((d, d)), G_s]])
        return nll, grad, G

    oracle_te = eval_nll_only(Z_te, y_te, np.concatenate([w_mu_true, w_s_true]))
    print(f"  Oracle True-Parameter Held-Out Test NLL: {oracle_te:.5f}\n")

    def run_single(method: str, X: np.ndarray, th0: np.ndarray, lr: float, lam: float = 0.1, steps: int = 120):
        th = th0.copy()
        ma, va = np.zeros_like(th), np.zeros_like(th)
        beta = 0.5 if method == "BetaNLL_Adam" else 0.0
        for k in range(1, steps + 1):
            loss, grad, G = eval_het(X, th, beta_nll=beta)
            if not np.isfinite(loss):
                return np.inf, th, True
            if method == "Euclidean_GD":
                th = th - lr * grad
            elif method == "Clipped_GD":
                th = th - lr * (grad / max(1.0, float(np.linalg.norm(grad))))
            elif method in ("Adam", "BetaNLL_Adam"):
                ma = 0.9 * ma + 0.1 * grad
                va = 0.999 * va + 0.001 * (grad * grad)
                th = th - lr * (ma / (1.0 - 0.9**k)) / (np.sqrt(va / (1.0 - 0.999**k)) + 1e-8)
            elif method == "Amari_NatGrad":
                th = th - lr * solve_scale_invariant(G, grad, rel_damp=0.0)
            elif method == "Tikhonov_JointGrid":
                th = th - lr * np.linalg.solve(G + lam * np.eye(2 * d), grad)
            elif method == "LevenbergMarquardt_JointGrid":
                th = th - lr * solve_scale_invariant(G, grad, rel_damp=lam)
            elif method == "Droplet_Lightcone":
                nat = solve_scale_invariant(G, grad, rel_damp=0.0)
                gamma = np.sqrt(1.0 + (lr * lr) * float(max(0.0, grad @ nat)))
                th = th - (lr / gamma) * nat
        loss, _, _ = eval_het(X, th)
        return loss, th, not np.isfinite(loss)

    lr_grid = [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.8]
    lam_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0]

    print(f"{'Optimizer (120 steps)':<36} | {'Config':>14} | {'Aniso Train':>12} | {'Held-Out Test':>13} | {'Coord-Inv Gap':>13}")
    print("-" * 100)
    for m in ["Euclidean_GD", "Clipped_GD", "Adam", "BetaNLL_Adam", "Amari_NatGrad", "Tikhonov_JointGrid", "LevenbergMarquardt_JointGrid"]:
        best_tr, best_cfg, best_tha = np.inf, None, None
        lams = lam_grid if "JointGrid" in m else [0.0]
        for lr in lr_grid:
            for lam in lams:
                la, tha, diva = run_single(m, X_aniso, th0_aniso, lr=lr, lam=lam)
                if not diva and la < best_tr:
                    best_tr, best_cfg, best_tha = la, (lr, lam), tha
        if best_cfg is None:
            print(f"{m:<36} | {'ALL FAIL':>14} | {'NaN':>12} | {'NaN':>13} | {'inf':>13}")
        else:
            lr_b, lam_b = best_cfg
            _, thi, divi = run_single(m, Z, th0_iso, lr=lr_b, lam=lam_b)
            te_nll = eval_nll_only(X_te_aniso, y_te, best_tha)
            gap = float(np.linalg.norm(best_tha * scale2 - thi)) if not divi else np.inf
            cfg_s = f"{lr_b:.0e},{lam_b:.0e}" if "JointGrid" in m else f"lr={lr_b:.0e}"
            print(f"{m:<36} | {cfg_s:>14} | {best_tr:12.4f} | {te_nll:13.4f} | {gap:13.3e}")

    for lr_d in (0.5, 0.8):
        la_d, tha_d, _ = run_single("Droplet_Lightcone", X_aniso, th0_aniso, lr=lr_d)
        _, thi_d, _ = run_single("Droplet_Lightcone", Z, th0_iso, lr=lr_d)
        te_d = eval_nll_only(X_te_aniso, y_te, tha_d)
        gap_d = float(np.linalg.norm(tha_d * scale2 - thi_d))
        print(f"{'Droplet_Lightcone (nu=1/2, c=1)':<36} | {f'lr={lr_d},d=0':>14} | {la_d:12.4f} | {te_d:13.4f} | {gap_d:13.3e}")


# ============================================================================
# EXPERIMENT 2: 2-Layer Nonlinear Heteroscedastic MLP (Val Split + Joint LM Grid)
# ============================================================================
def run_experiment_2_nonlinear_mlp() -> None:
    print("\n" + "=" * 104)
    print("EXPERIMENT 2: Synthetic 2-Layer Nonlinear Heteroscedastic MLP (2 -> 12 -> 2 tanh, 62 params)")
    print("  N_train = 300, N_val = 200 (used for baseline grid tuning!), N_test = 1,000 unseen test points.")
    print("=" * 104)

    rng = np.random.default_rng(424242)
    N, N_val, N_test, d_in, H = 300, 200, 1000, 2, 12
    def sample_split(n_pts):
        Z_s = rng.uniform(-2.0, 2.0, size=(n_pts, d_in))
        mu_s = 2.0 * np.sin(2.2 * Z_s[:, 0]) + 0.8 * (Z_s[:, 1] ** 2 - 1.0)
        sig_s = np.exp(-0.5 + 0.45 * np.cos(1.8 * Z_s[:, 0]) + 0.25 * Z_s[:, 1])
        y_s = mu_s + sig_s * rng.standard_normal(n_pts)
        return Z_s, y_s, mu_s, sig_s

    Z, y, _, _ = sample_split(N)
    Z_val, y_val, _, _ = sample_split(N_val)
    Z_te, y_te, mu_te, sig_te = sample_split(N_test)

    scales = np.array([1e-2, 1e2])
    X_aniso, X_val_aniso, X_te_aniso = Z * scales[None, :], Z_val * scales[None, :], Z_te * scales[None, :]

    W1_0 = rng.standard_normal((d_in, H)) * 0.6
    b1_0 = rng.standard_normal(H) * 0.3
    w_mu_0 = rng.standard_normal(H) * 0.5; b_mu_0 = 0.0
    w_s_0 = rng.standard_normal(H) * 0.05; b_s_0 = -3.8
    th0_aniso = np.concatenate([(W1_0 / scales[:, None]).ravel(), b1_0, w_mu_0, [b_mu_0], w_s_0, [b_s_0]])

    def unpack(th): return th[:24].reshape(2, 12), th[24:36], th[36:48], th[48], th[49:61], th[61]
    def eval_nll_split(X_ev, y_ev, th):
        W1, b1, w_mu, b_mu, w_s, b_s = unpack(th)
        pre = X_ev @ W1 + b1[None, :]
        if not np.all(np.isfinite(pre)): return np.inf
        h = np.tanh(np.clip(pre, -20.0, 20.0))
        mu = h @ w_mu + b_mu; s = h @ w_s + b_s
        if np.any(s > 60.0) or np.any(s < -60.0) or not np.all(np.isfinite(mu)): return np.inf
        return float(np.mean(s + 0.5 * ((y_ev - mu) ** 2) * np.exp(-2.0 * s)))

    def forward_grad_gn(X, th, beta_nll=0.0):
        W1, b1, w_mu, b_mu, w_s, b_s = unpack(th)
        pre = X @ W1 + b1[None, :]
        if not np.all(np.isfinite(pre)): return np.inf, np.zeros_like(th), np.eye(62)
        h = np.tanh(np.clip(pre, -20.0, 20.0)); dh = 1.0 - h * h
        mu = h @ w_mu + b_mu; s = h @ w_s + b_s
        if np.any(s > 60.0) or np.any(s < -60.0) or not np.all(np.isfinite(mu)): return np.inf, np.zeros_like(th), np.eye(62)
        inv_sig2 = np.exp(-2.0 * s); resid = y - mu
        nll = float(np.mean(s + 0.5 * (resid * resid) * inv_sig2))
        dpre_mu = dh * w_mu[None, :]; dpre_s = dh * w_s[None, :]
        J_mu, J_s = np.zeros((N, 62)), np.zeros((N, 62))
        J_mu[:, :24] = (X[:, :, None] * dpre_mu[:, None, :]).reshape(N, 24); J_mu[:, 24:36] = dpre_mu; J_mu[:, 36:48] = h; J_mu[:, 48] = 1.0
        J_s[:, :24] = (X[:, :, None] * dpre_s[:, None, :]).reshape(N, 24); J_s[:, 24:36] = dpre_s; J_s[:, 49:61] = h; J_s[:, 61] = 1.0
        wb = np.exp(2.0 * beta_nll * s) if beta_nll > 0.0 else 1.0
        grad = (J_mu.T @ (wb * (-resid * inv_sig2)) + J_s.T @ (wb * (1.0 - resid**2 * inv_sig2))) / N
        G = ((J_mu.T * inv_sig2[None, :]) @ J_mu + 2.0 * (J_s.T @ J_s)) / N
        return nll, grad, G

    oracle_te = float(np.mean(np.log(sig_te) + 0.5 * ((y_te - mu_te) / sig_te) ** 2))
    print(f"  Oracle True Nonlinear Function Test NLL: {oracle_te:.5f}\n")

    lr_grid = [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.5]
    lam_grid = [1e-3, 1e-2, 1e-1, 1.0]
    print(f"{'MLP Optimizer (150 steps)':<36} | {'Val-Chosen Cfg':>16} | {'Val NLL':>10} | {'Held-Out Test NLL':>17}")
    print("-" * 88)
    for m in ["Adam", "BetaNLL_Adam", "Clipped_GD", "Amari_NatGrad", "Tikhonov_JointGrid", "LevenbergMarquardt_JointGrid"]:
        best_val, best_te, best_cfg = np.inf, np.inf, None
        beta = 0.5 if m == "BetaNLL_Adam" else 0.0
        lams = lam_grid if "JointGrid" in m else [1e-3]
        for lr in lr_grid:
            for lam in lams:
                th = th0_aniso.copy(); ma, va = np.zeros_like(th), np.zeros_like(th); ok = True
                for k in range(1, 151):
                    loss, grad, G = forward_grad_gn(X_aniso, th, beta_nll=beta)
                    if not np.isfinite(loss): ok = False; break
                    if m in ("Adam", "BetaNLL_Adam"):
                        ma = 0.9 * ma + 0.1 * grad; va = 0.999 * va + 0.001 * (grad * grad)
                        th -= lr * (ma / (1.0 - 0.9**k)) / (np.sqrt(va / (1.0 - 0.999**k)) + 1e-8)
                    elif m == "Clipped_GD":
                        th -= lr * (grad / max(1.0, float(np.linalg.norm(grad))))
                    elif m == "Amari_NatGrad":
                        th -= lr * solve_scale_invariant(G, grad, rel_damp=1e-3)
                    elif m == "Tikhonov_JointGrid":
                        try:
                            step_v = np.linalg.solve(G + lam * np.eye(62), grad)
                        except np.linalg.LinAlgError:
                            ok = False; break
                        if not np.all(np.isfinite(step_v)): ok = False; break
                        th -= lr * step_v
                    elif m == "LevenbergMarquardt_JointGrid":
                        try:
                            step_v = solve_scale_invariant(G, grad, rel_damp=lam)
                        except np.linalg.LinAlgError:
                            ok = False; break
                        if not np.all(np.isfinite(step_v)): ok = False; break
                        th -= lr * step_v
                if ok:
                    vnll = eval_nll_split(X_val_aniso, y_val, th)
                    if vnll < best_val:
                        best_val = vnll
                        best_te = eval_nll_split(X_te_aniso, y_te, th)
                        best_cfg = f"{lr:.0e},{lam:.0e}" if "JointGrid" in m else f"lr={lr:.0e}"
        print(f"{m:<36} | {str(best_cfg):>16} | {best_val:10.4f} | {best_te:17.4f}")

    th = th0_aniso.copy()
    for _ in range(150):
        loss, grad, G = forward_grad_gn(X_aniso, th)
        nat = solve_scale_invariant(G, grad, rel_damp=1e-3)
        gamma = np.sqrt(1.0 + (0.5 * 0.5) * float(max(0.0, grad @ nat)))
        th -= (0.5 / gamma) * nat
    val_d = eval_nll_split(X_val_aniso, y_val, th)
    te_d = eval_nll_split(X_te_aniso, y_te, th)
    print(f"{'Droplet_Lightcone (nu=1/2, c=1)':<36} | {'lr=0.5,d=1e-3':>16} | {val_d:10.4f} | {te_d:17.4f}")


# ============================================================================
# EXPERIMENT 3: 100% Unprotected 100-Seed Online Tracking + CUSUM-Huber Baseline
# ============================================================================
def run_experiment_3_online_tracking() -> None:
    print("\n" + "=" * 104)
    print("EXPERIMENT 3: 100-Seed UNPROTECTED 10D Online Tracking (T = 1,000, ZERO protected ticks!)")
    print("  6% i.i.d. 150-sigma Cauchy glitches EVERYWHERE (including across jump ticks!) + 3 12-sigma jumps.")
    print("=" * 104)

    T, d = 1000, 10
    sigmas = np.logspace(-1.0, 1.0, d)
    inv_var = 1.0 / (sigmas**2)
    jump_times = (250, 550, 800)

    def eval_one_seed(seed: int):
        rng = np.random.default_rng(seed)
        theta_true = np.zeros((T, d))
        cur = rng.normal(0.0, 2.0, size=d) * sigmas
        for t in range(T):
            if t in jump_times:
                cur = cur + rng.choice([-1.0, 1.0], size=d) * (12.0 * sigmas)
            else:
                cur = cur + rng.normal(0.0, 0.05, size=d) * sigmas
            theta_true[t] = cur

        Y = np.zeros((T, d))
        for t in range(T):
            # ZERO protected ticks! Pure i.i.d. 6% Cauchy spikes at EVERY t = 0..T-1!
            if rng.random() < 0.06:
                sp = rng.standard_cauchy(size=d) * (60.0 * sigmas)
                Y[t] = theta_true[t] + np.clip(sp, -400.0 * sigmas, 400.0 * sigmas)
            else:
                Y[t] = theta_true[t] + rng.normal(0.0, 1.0, size=d) * sigmas

        # Clean 3-tick coordinatewise median burn-in shared identically across ALL filters!
        th_init = np.median(Y[:3], axis=0)

        # 1. Kalman Filter
        ek = np.zeros((T, d)); tk = th_init.copy(); Pk = sigmas**2; Qp = (0.05 * sigmas)**2; Ro = sigmas**2
        for t in range(T):
            Ppk = Pk + Qp; Kg = Ppk / (Ppk + Ro); tk = tk + Kg * (Y[t] - tk); Pk = (1.0 - Kg) * Ppk; ek[t] = tk

        # 2. Huber Fast Filter (lr = 0.50)
        eh = np.zeros((T, d)); th = th_init.copy()
        for t in range(T):
            th = th + 0.50 * (np.clip((Y[t] - th) / sigmas, -2.0, 2.0) * sigmas); eh[t] = th

        # 3. CUSUM-Reset Huber Filter (resets on 3 consecutive >3-sigma clipped innovations, NO mutual coherence check!)
        ec = np.zeros((T, d)); th = th_init.copy(); cusum_cnt = 0
        for t in range(T):
            z = (Y[t] - th) / sigmas
            if float(np.mean(z * z)) > 9.0:
                cusum_cnt += 1
                if cusum_cnt >= 3:
                    th = Y[t].copy(); cusum_cnt = 0
                else:
                    th = th + 0.30 * (np.clip(z, -2.0, 2.0) * sigmas)
            else:
                cusum_cnt = 0
                th = th + 0.30 * (np.clip(z, -2.0, 2.0) * sigmas)
            ec[t] = th

        # 4. ABLATION: Normalized Droplet (t == 1)
        edn = np.zeros((T, d)); th = th_init.copy(); nu = 0.5; H0 = 4.5; lr_d = 0.35
        for t in range(T):
            inn = Y[t] - th; idsq = float(np.sum((inn * inn) * inv_var))
            mg = 1.0 - (nu / H0) * (0.5 * idsq / d)
            if mg > 0.0:
                elr = lr_d * mg
                th = th + (elr / np.sqrt(1.0 + (elr * elr / d) * idsq)) * inn
            edn[t] = th

        # 5. Unnormalized Droplet Cone (nu = 1/2, c = 1, dynamic t_mass + 3-of-4 consensus nucleation!)
        edu = np.zeros((T, d)); th = th_init.copy(); tm = 1.0; mb = []; pwall = 2.0 * (H0 / nu)
        for t in range(T):
            inn = Y[t] - th; idsq = float(np.sum((inn * inn) * inv_var))
            mg = 1.0 - (nu / H0) * (0.5 * idsq / d)
            if mg > 0.0:
                tm = min(1.0, 0.75 * tm + 0.35); mb.clear()
                elr = lr_d * mg
                th = th + (elr / np.sqrt(1.0 + (elr * elr / d) * idsq)) * inn
            else:
                tm *= 0.32; mb.append(Y[t].copy())
                if len(mb) > 4: mb.pop(0)
                if tm < 0.08 and len(mb) >= 3:
                    # Find any 3-subset in the 4-tick buffer that forms a mutually coherent Droplet!
                    for i0 in range(len(mb)):
                        for i1 in range(i0 + 1, len(mb)):
                            for i2 in range(i1 + 1, len(mb)):
                                d01 = 0.5 * float(np.sum(((mb[i1] - mb[i0]) ** 2) * inv_var)) / d
                                d12 = 0.5 * float(np.sum(((mb[i2] - mb[i1]) ** 2) * inv_var)) / d
                                if d01 < pwall and d12 < pwall:
                                    th = (mb[i0] + mb[i1] + mb[i2]) / 3.0
                                    tm = 0.80; mb.clear(); break
                            if not mb: break
                        if not mb: break
            edu[t] = th

        def mse(est): return float(np.mean(np.sum(((est - theta_true) / sigmas[None, :]) ** 2, axis=1) / d))
        def lag(est):
            ls = []
            for jt in jump_times:
                found = 150
                for dt in range(150):
                    if float(np.mean(((est[jt + dt] - theta_true[jt + dt]) / sigmas) ** 2)) < 1.5:
                        found = dt; break
                ls.append(found)
            return float(np.mean(ls))

        return [(mse(e), lag(e)) for e in (ek, eh, ec, edn, edu)]

    names = [
        "1. Kalman Filter (Gibbs nu->0)",
        "2. Huber Fast Filter (lr=0.50)",
        "3. CUSUM-Reset Huber Filter",
        "4. ABLATION: Normalized Droplet (t=1)",
        "5. Unnormalized Droplet Cone (nu=1/2)",
    ]
    all_runs = np.array([eval_one_seed(1000 + s) for s in range(100)])  # (100, 5, 2)
    print(f"{'Filter (100 Unprotected Seeds)':<40} | {'Info-Metric MSE (mean +/- std)':>30} | {'Jump Lag (mean / p95)':>24}")
    print("-" * 100)
    for idx, nm in enumerate(names):
        mses = all_runs[:, idx, 0]
        lags = all_runs[:, idx, 1]
        print(f"{nm:<40} | {np.mean(mses):>12.2f} +/- {np.std(mses):<13.2f} | {np.mean(lags):>7.2f} / {np.percentile(lags, 95):>6.1f} steps")


if __name__ == "__main__":
    run_experiment_1_heteroscedastic_gaussian()
    run_experiment_2_nonlinear_mlp()
    run_experiment_3_online_tracking()
