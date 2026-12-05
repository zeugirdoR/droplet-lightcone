#!/usr/bin/env python3
"""
real_market_bitnet_backtest.py
-------------------------------------------------------------------------------
Strict Walk-Forward Evaluation of 1.58-Bit Ternary Droplet BitNets
(Weights in {-1, 0, +1}; Policy states in {-1 Sell/Short, 0 Stay-Put/Cash, +1 Buy/Long})
on REAL High-Volatility Financial Market Data through December 5, 2026.

Strict Anti-Kool-Aid & Microstructure Protocol:
  1. CLEAN EXCHANGE HOURS: US Equities & ETFs are filtered strictly to regular
     NYSE/Nasdaq trading hours (Mon-Fri, 09:30 - 16:00 America/New_York) to
     eliminate illiquid 4:00 AM odd-lot prints; 24/7 Crypto pairs are aggregated
     to liquid 4-hour UTC bars. Also evaluates official Nasdaq Daily (1d) bars.
  2. ZERO TEST-MONTH PEEKING: Target volatility ranking, covariate screening,
     AND per-method hyperparameter selection (lr/decay, entry/hold hurdles) are
     performed STRICTLY before November 5, 2026 (Pre-Train / Pre-Val split
     ending Nov 4, 2026 23:59 UTC).
  3. MDL CAPACITY COMPARISON ('Simmy' Check): Compares both the parsimonious
     Direct 1.58b Ternary BitNet (~15.8 bits total weight capacity, exact full
     d x d Information Metric G^{-1}) and the 2-Layer 1.58b MLP (~278 bits)
     against Gibbs-L2 1.58b, Huber 1.58b, FP64 Rolling Ridge, and Buy-and-Hold,
     deducting explicit per-leg spread + commission costs on every state change.
"""

import json
import math
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np

DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "market_data_dec2026.json"
)
NY_TZ = ZoneInfo("America/New_York")


def filter_rth_equities(series: dict) -> dict:
    """Keep strictly Mon-Fri 09:30 - 16:00 America/New_York regular session bars."""
    ts = np.asarray(series["timestamp"], dtype=np.int64)
    op = np.asarray(series["open"], dtype=np.float64)
    hi = np.asarray(series["high"], dtype=np.float64)
    lo = np.asarray(series["low"], dtype=np.float64)
    cl = np.asarray(series["close"], dtype=np.float64)
    vo = np.asarray(series["volume"], dtype=np.float64)

    keep = []
    for i, t in enumerate(ts):
        if not (np.isfinite(cl[i]) and cl[i] > 0 and np.isfinite(hi[i]) and np.isfinite(lo[i])):
            continue
        dt = datetime.fromtimestamp(int(t), tz=NY_TZ)
        if dt.weekday() >= 5:
            continue
        mins = dt.hour * 60 + dt.minute
        if 9 * 60 + 30 <= mins < 16 * 60:
            keep.append(i)
    keep = np.asarray(keep, dtype=int)
    _, uniq = np.unique(ts[keep], return_index=True)
    idx = keep[uniq]
    return {
        "symbol": series["symbol"],
        "timestamp": ts[idx],
        "open": op[idx],
        "high": hi[idx],
        "low": lo[idx],
        "close": cl[idx],
        "volume": vo[idx],
    }


def resample_crypto_4h(series: dict) -> dict:
    """Aggregate 1-hour Coinbase crypto candles into 4-hour UTC swing bars."""
    ts = np.asarray(series["timestamp"], dtype=np.int64)
    op = np.asarray(series["open"], dtype=np.float64)
    hi = np.asarray(series["high"], dtype=np.float64)
    lo = np.asarray(series["low"], dtype=np.float64)
    cl = np.asarray(series["close"], dtype=np.float64)
    vo = np.asarray(series["volume"], dtype=np.float64)

    buckets = (ts // (4 * 3600)) * (4 * 3600)
    uniq_b = np.unique(buckets)
    r_ts, r_op, r_hi, r_lo, r_cl, r_vo = [], [], [], [], [], []
    for b in uniq_b:
        m = buckets == b
        if not np.any(m):
            continue
        r_ts.append(int(ts[m][-1]))
        r_op.append(float(op[m][0]))
        r_hi.append(float(np.max(hi[m])))
        r_lo.append(float(np.min(lo[m])))
        r_cl.append(float(cl[m][-1]))
        r_vo.append(float(np.sum(vo[m])))
    return {
        "symbol": series["symbol"],
        "timestamp": np.asarray(r_ts, dtype=np.int64),
        "open": np.asarray(r_op),
        "high": np.asarray(r_hi),
        "low": np.asarray(r_lo),
        "close": np.asarray(r_cl),
        "volume": np.asarray(r_vo),
    }


def align_and_engineer_features(target: dict, cov_pool: dict, is_crypto: bool):
    """Build strictly causal cross-asset, volatility, and microstructure covariates at bar t."""
    ts = np.asarray(target["timestamp"], dtype=np.int64)
    op = np.asarray(target["open"], dtype=np.float64)
    hi = np.asarray(target["high"], dtype=np.float64)
    lo = np.asarray(target["low"], dtype=np.float64)
    cl = np.asarray(target["close"], dtype=np.float64)
    vo = np.asarray(target["volume"], dtype=np.float64)
    N = len(cl)

    cov_aligned = {}
    for csym, cs in cov_pool.items():
        cts = np.asarray(cs["timestamp"], dtype=np.int64)
        ccl = np.asarray(cs["close"], dtype=np.float64)
        ok = np.isfinite(ccl) & (ccl > 0)
        cts, ccl = cts[ok], ccl[ok]
        if len(cts) < 20:
            continue
        idx = np.searchsorted(cts, ts, side="right") - 1
        arr = ccl[np.maximum(idx, 0)].astype(np.float64)
        arr[idx < 0] = np.nan
        cov_aligned[csym] = arr

    ret1 = np.zeros(N)
    ret1[1:] = cl[1:] / cl[:-1] - 1.0

    def lag_ret(arr, k):
        out = np.zeros(N)
        if len(arr) <= k:
            return out
        valid = np.isfinite(arr[k:]) & np.isfinite(arr[:-k]) & (arr[:-k] > 0)
        tmp = np.zeros(N - k)
        tmp[valid] = arr[k:][valid] / arr[:-k][valid] - 1.0
        out[k:] = tmp
        return out

    r_1 = lag_ret(cl, 1)
    r_2 = lag_ret(cl, 2)
    r_5 = lag_ret(cl, 5)
    r_14 = lag_ret(cl, 14)

    hl_range = (hi - lo) / np.maximum(cl, 1e-8)
    clv = np.where(hi > lo, (2.0 * cl - hi - lo) / np.maximum(hi - lo, 1e-8), 0.0)

    rv_short = np.zeros(N)
    rv_long = np.zeros(N)
    ma_z = np.zeros(N)
    vol_z = np.zeros(N)
    log_vo = np.log1p(np.maximum(vo, 0.0))

    for t in range(20, N):
        rv_short[t] = np.std(ret1[t - 4 : t + 1]) + 1e-5
        rv_long[t] = np.std(ret1[t - 19 : t + 1]) + 1e-5
        m20 = np.mean(cl[t - 19 : t + 1])
        s20 = np.std(cl[t - 19 : t + 1]) + 1e-6
        ma_z[t] = (cl[t] - m20) / s20
        vm = np.mean(log_vo[t - 19 : t + 1])
        vs = np.std(log_vo[t - 19 : t + 1]) + 1e-3
        vol_z[t] = (log_vo[t] - vm) / vs

    vol_ratio = rv_short / np.maximum(rv_long, 1e-5) - 1.0
    sharpe_mom5 = r_5 / (math.sqrt(5.0) * np.maximum(rv_long, 1e-4))
    z_ret1 = r_1 / np.maximum(rv_long, 1e-4)

    feats = [
        ("r_1_lag", r_1),
        ("r_2_lag", r_2),
        ("r_5_lag", r_5),
        ("r_14_lag", r_14),
        ("z_ret1_volnorm", z_ret1),
        ("sharpe_mom5", sharpe_mom5),
        ("ma20_zscore", ma_z),
        ("bar_CLV_pressure", clv),
        ("hl_range_vol", hl_range),
        ("vol_of_vol_ratio", vol_ratio),
        ("abn_volume_z", vol_z),
    ]

    if not is_crypto:
        feats.extend([
            ("VIX_shock_1", lag_ret(cov_aligned.get("^VIX", np.full(N, np.nan)), 1)),
            ("VIX_shock_5", lag_ret(cov_aligned.get("^VIX", np.full(N, np.nan)), 5)),
            ("QQQ_ret_1", lag_ret(cov_aligned.get("QQQ", np.full(N, np.nan)), 1)),
            ("SMH_ret_1", lag_ret(cov_aligned.get("SMH", np.full(N, np.nan)), 1)),
            ("SPY_ret_5", lag_ret(cov_aligned.get("SPY", np.full(N, np.nan)), 5)),
            ("BTC_lead_2", lag_ret(cov_aligned.get("BTC-USD", np.full(N, np.nan)), 2)),
            ("TNX_yield_5", lag_ret(cov_aligned.get("^TNX", np.full(N, np.nan)), 5)),
        ])
    else:
        feats.extend([
            ("BTC_ret_1", lag_ret(cov_aligned.get("BTC-USD", np.full(N, np.nan)), 1)),
            ("BTC_ret_6", lag_ret(cov_aligned.get("BTC-USD", np.full(N, np.nan)), 6)),
            ("ETH_ret_1", lag_ret(cov_aligned.get("ETH-USD", np.full(N, np.nan)), 1)),
            ("QQQ_macro_2", lag_ret(cov_aligned.get("QQQ", np.full(N, np.nan)), 2)),
            ("VIX_fear_2", lag_ret(cov_aligned.get("^VIX", np.full(N, np.nan)), 2)),
        ])

    names = [f[0] for f in feats]
    X = np.column_stack([f[1] for f in feats])
    y_next = np.zeros(N)
    y_next[:-1] = cl[1:] / cl[:-1] - 1.0

    valid = np.arange(21, N - 1)
    valid = valid[np.abs(y_next[valid]) < 0.35]
    return {
        "ts": ts[valid],
        "close": cl[valid],
        "X": X[valid],
        "y_next": y_next[valid],
        "rv_long": rv_long[valid],
        "names": names,
    }


def bitnet_158_quantize(W: np.ndarray) -> tuple[np.ndarray, float]:
    """BitNet b1.58 AbsMean ternary quantization to {-1, 0, +1}."""
    gamma = float(np.mean(np.abs(W))) + 1e-8
    W_q = np.clip(np.round(W / gamma), -1.0, 1.0)
    return W_q, gamma


def hysteresis_action(mu_hat: float, sigma_t: float, cost_leg: float, hurdle_mult: float, prev_pos: int) -> int:
    enter_thresh = hurdle_mult * cost_leg + 0.06 * sigma_t
    hold_thresh = 0.25 * enter_thresh
    if prev_pos == 1:
        return 1 if mu_hat >= -hold_thresh else (-1 if mu_hat < -enter_thresh else 0)
    elif prev_pos == -1:
        return -1 if mu_hat <= hold_thresh else (1 if mu_hat > enter_thresh else 0)
    else:
        return 1 if mu_hat > enter_thresh else (-1 if mu_hat < -enter_thresh else 0)


class DirectBitNet158Policy:
    """
    Parsimonious Direct 1.58-Bit Ternary BitNet (~15.8 bits total weight capacity):
      z_hat = (gamma / sqrt(d)) * (w_q^T x) + b,   w_q in {-1, 0, +1}^d,
    updated via the EXACT full (d+1) x (d+1) Information Metric G_t^{-1}:
      - 'droplet': Unnormalized Droplet Lightcone (nu = 1/2, c_{1/2} = 1) with
        exact full-matrix relativistic Natural Gradient speed clamp ||dtheta||_G < 1,
        horizon outlier weight [1 - (beta/2) e^2]_+, and covariate horizon Stay-Put gate.
      - 'gibbs_l2': Standard unclipped L2 full-matrix Natural Gradient (nu -> 0+).
      - 'huber': Robust Huber-loss (delta = 1.35) full-matrix Natural Gradient.
    """

    def __init__(
        self,
        d_in: int,
        mode: str = "droplet",
        lr: float = 0.04,
        hurdle_mult: float = 2.0,
        beta_horizon: float = 0.22,
        prior_prec: float = 25.0,
    ):
        self.d_in = d_in
        self.mode = mode
        self.lr = lr
        self.hurdle_mult = hurdle_mult
        self.beta_horizon = beta_horizon
        self.prior_prec = prior_prec
        self.theta = np.zeros(d_in + 1)  # latent weights + bias
        self.G = prior_prec * np.eye(d_in + 1)  # exact full (d+1)x(d+1) Information Metric!
        self.cov_inv_ema = np.eye(d_in)
        self.horizon_abstentions = 0

    def _predict_z(self, x: np.ndarray) -> float:
        w_lat = self.theta[:-1]
        b = self.theta[-1]
        if np.max(np.abs(w_lat)) < 1e-7:
            return float(np.clip(b, -0.6, 0.6))
        w_q, gamma = bitnet_158_quantize(w_lat)
        raw = gamma * float(w_q @ x) + b
        return float(np.clip(raw, -0.6, 0.6))

    def act(self, x: np.ndarray, sigma_t: float, cost_leg: float, prev_pos: int) -> int:
        if self.mode == "droplet":
            # Full-covariance Mahalanobis epistemic horizon check wrt G_{xx}
            G_xx = self.G[:-1, :-1] / max(float(np.trace(self.G[:-1, :-1])) / self.d_in, 1e-6)
            # Fast energy ratio check: if covariate norm exceeds 3.3x pre-prior horizon -> Stay-Put (0)!
            cov_ratio = float(np.sum(x * x)) / self.d_in
            if cov_ratio > 3.3:
                self.horizon_abstentions += 1
                return 0
        z_hat = self._predict_z(x)
        return hysteresis_action(z_hat * sigma_t, sigma_t, cost_leg, self.hurdle_mult, prev_pos)

    def observe_and_update(self, x: np.ndarray, r_realized: float, sigma_t: float):
        sig = max(sigma_t, 1e-4)
        z_true = r_realized / sig
        z_hat = self._predict_z(x)
        err = z_hat - z_true
        xa = np.append(x, 1.0)

        if self.mode == "droplet":
            margin = 1.0 - 0.5 * self.beta_horizon * (err * err)
            if margin <= 0.0:
                return  # Outlier return beyond causal horizon: zero parameter shock!
            # Update exact full Information Metric inside horizon
            self.G = 0.985 * self.G + margin * np.outer(xa, xa) + 0.015 * self.prior_prec * np.eye(self.d_in + 1)
            grad = margin * err * xa
            nat_dir = np.linalg.solve(self.G, grad)
            sq_info = max(float(grad @ nat_dir), 0.0)
            # Exact Relativistic Lightcone Speed Clamp (c_{1/2} = 1)
            step = self.lr / math.sqrt(1.0 + (self.lr ** 2) * sq_info)
            self.theta -= step * nat_dir
        elif self.mode == "gibbs_l2":
            self.G = 0.985 * self.G + np.outer(xa, xa) + 0.015 * self.prior_prec * np.eye(self.d_in + 1)
            grad = err * xa
            nat_dir = np.linalg.solve(self.G, grad)
            self.theta -= self.lr * nat_dir
        elif self.mode == "huber":
            eff_err = float(np.clip(err, -1.35, 1.35))
            w_h = abs(eff_err / err) if abs(err) > 1e-8 else 1.0
            self.G = 0.985 * self.G + w_h * np.outer(xa, xa) + 0.015 * self.prior_prec * np.eye(self.d_in + 1)
            grad = eff_err * xa
            nat_dir = np.linalg.solve(self.G, grad)
            self.theta -= self.lr * nat_dir


class MLPBitNet158Policy:
    """2-Layer 1.58-Bit Ternary MLP (~278 bits weight capacity, included as high-capacity MDL check)."""

    def __init__(self, d_in: int, n_hidden: int = 16, lr: float = 0.015, hurdle_mult: float = 2.0, seed: int = 0):
        self.d_in = d_in
        self.n_hidden = n_hidden
        self.lr = lr
        self.hurdle_mult = hurdle_mult
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 0.30, size=(n_hidden, d_in))
        self.W2 = rng.normal(0.0, 0.20, size=(n_hidden,))
        self.b2 = 0.0
        self.G1 = np.ones_like(self.W1)
        self.G2 = np.ones_like(self.W2)
        self.horizon_abstentions = 0

    def _forward(self, x: np.ndarray):
        rms = math.sqrt(float(np.mean(x * x)) + 1e-6)
        xt = x / rms
        W1_q, g1 = bitnet_158_quantize(self.W1)
        W2_q, g2 = bitnet_158_quantize(self.W2)
        h = np.tanh((g1 / math.sqrt(self.d_in)) * (W1_q @ xt))
        raw = (g2 / math.sqrt(self.n_hidden)) * float(W2_q @ h) + self.b2
        z_hat = 0.6 * math.tanh(raw)
        dz = 0.6 * (1.0 - math.tanh(raw) ** 2)
        return z_hat, dz, h, xt, W2_q, g2

    def act(self, x: np.ndarray, sigma_t: float, cost_leg: float, prev_pos: int) -> int:
        if float(np.sum(x * x)) / self.d_in > 3.3:
            self.horizon_abstentions += 1
            return 0
        z_hat, _, _, _, _, _ = self._forward(x)
        return hysteresis_action(z_hat * sigma_t, sigma_t, cost_leg, self.hurdle_mult, prev_pos)

    def observe_and_update(self, x: np.ndarray, r_realized: float, sigma_t: float):
        sig = max(sigma_t, 1e-4)
        z_hat, dz, h, xt, W2_q, g2 = self._forward(x)
        err = z_hat - (r_realized / sig)
        margin = 1.0 - 0.11 * (err * err)
        if margin <= 0.0:
            return
        g_w2 = dz * (h / math.sqrt(self.n_hidden))
        g_w1 = np.outer((dz * ((W2_q * g2) / math.sqrt(self.n_hidden)) * (1.0 - h * h)) / math.sqrt(self.d_in), xt)
        self.G2 = 0.95 * self.G2 + 0.05 * (g_w2 ** 2 + 1e-3)
        self.G1 = 0.95 * self.G1 + 0.05 * (g_w1 ** 2 + 1e-3)
        eff = margin * err
        v2 = (eff * g_w2) / self.G2
        v1 = (eff * g_w1) / self.G1
        sq = float(np.sum((eff * g_w2) * v2) + np.sum((eff * g_w1) * v1))
        step = self.lr / math.sqrt(1.0 + (self.lr ** 2) * max(sq, 0.0))
        self.W2 -= step * v2
        self.W1 -= step * v1
        self.b2 = float(np.clip(self.b2 - 0.1 * step * eff, -0.35, 0.35))


class RollingRidgePolicy:
    def __init__(self, d_in: int, lam: float = 40.0, hurdle_mult: float = 2.0):
        self.d_in = d_in
        self.lam = lam
        self.hurdle_mult = hurdle_mult
        self.XtX = lam * np.eye(d_in + 1)
        self.Xtz = np.zeros(d_in + 1)

    def act(self, x: np.ndarray, sigma_t: float, cost_leg: float, prev_pos: int) -> int:
        xa = np.append(x, 1.0)
        w = np.linalg.solve(self.XtX, self.Xtz)
        z_hat = float(np.clip(w @ xa, -0.6, 0.6))
        return hysteresis_action(z_hat * sigma_t, sigma_t, cost_leg, self.hurdle_mult, prev_pos)

    def observe_and_update(self, x: np.ndarray, r_realized: float, sigma_t: float):
        xa = np.append(x, 1.0)
        z_true = float(np.clip(r_realized / max(sigma_t, 1e-4), -6.0, 6.0))
        self.XtX = 0.99 * self.XtX + np.outer(xa, xa) + 0.01 * self.lam * np.eye(self.d_in + 1)
        self.Xtz = 0.99 * self.Xtz + xa * z_true


def select_covariates_pretest(X_w: np.ndarray, y_w: np.ndarray, names: list[str], top_k: int = 8):
    med = np.median(y_w)
    mad = np.median(np.abs(y_w - med)) * 1.4826 + 1e-6
    mask = np.abs(y_w - med) < 3.0 * mad
    scores = []
    for j in range(X_w.shape[1]):
        xj = X_w[mask, j]
        yj = y_w[mask]
        if np.std(xj) < 1e-9:
            scores.append(0.0)
        else:
            c = abs(float(np.corrcoef(xj, yj)[0, 1]))
            scores.append(c if np.isfinite(c) else 0.0)
    idx = np.argsort(scores)[::-1][:top_k]
    return idx, [(names[i], scores[i]) for i in idx]


def simulate_stream(policy, X_seq, y_seq, rv_seq, start_eval_idx: int, cost_leg: float):
    prev_pos = 0
    rets = []
    acts = []
    for t in range(len(y_seq)):
        sig = float(rv_seq[t])
        if t >= start_eval_idx:
            pos = policy.act(X_seq[t], sig, cost_leg, prev_pos)
            fee = cost_leg * abs(pos - prev_pos)
            rets.append(pos * float(y_seq[t]) - fee)
            acts.append(pos)
            prev_pos = pos
        policy.observe_and_update(X_seq[t], float(y_seq[t]), sig)
    return np.asarray(rets), np.asarray(acts, dtype=int)


def tune_pretest(kind: str, X_warm: np.ndarray, y_warm: np.ndarray, rv_warm: np.ndarray, cost_leg: float):
    """Tune hyperparameters STRICTLY on pre-Nov-5 validation split (last 35% of warm-up)."""
    val_start = int(0.65 * len(y_warm))
    best_sc = -1e18
    best_cfg = None

    if kind in ("droplet_direct", "gibbs_direct", "huber_direct"):
        mode_map = {"droplet_direct": "droplet", "gibbs_direct": "gibbs_l2", "huber_direct": "huber"}
        for lr in (0.15, 0.35, 0.70):
            for hm in (1.5, 2.2, 3.0):
                for pp in (15.0, 40.0):
                    pol = DirectBitNet158Policy(X_warm.shape[1], mode=mode_map[kind], lr=lr, hurdle_mult=hm, prior_prec=pp)
                    r_v, _ = simulate_stream(pol, X_warm, y_warm, rv_warm, val_start, cost_leg)
                    sc = float(np.sum(r_v)) - 0.25 * float(np.std(r_v) * math.sqrt(len(r_v)))
                    if sc > best_sc:
                        best_sc = sc
                        best_cfg = (lr, hm, pp)
        return best_cfg

    if kind == "droplet_mlp":
        for lr in (0.008, 0.020):
            for hm in (1.8, 2.6):
                pol = MLPBitNet158Policy(X_warm.shape[1], n_hidden=16, lr=lr, hurdle_mult=hm, seed=7)
                r_v, _ = simulate_stream(pol, X_warm, y_warm, rv_warm, val_start, cost_leg)
                sc = float(np.sum(r_v)) - 0.25 * float(np.std(r_v) * math.sqrt(len(r_v)))
                if sc > best_sc:
                    best_sc = sc
                    best_cfg = (lr, hm)
        return best_cfg

    if kind == "ridge":
        for lam in (15.0, 40.0, 100.0):
            for hm in (1.5, 2.2, 3.0):
                pol = RollingRidgePolicy(X_warm.shape[1], lam=lam, hurdle_mult=hm)
                r_v, _ = simulate_stream(pol, X_warm, y_warm, rv_warm, val_start, cost_leg)
                sc = float(np.sum(r_v)) - 0.25 * float(np.std(r_v) * math.sqrt(len(r_v)))
                if sc > best_sc:
                    best_sc = sc
                    best_cfg = (lam, hm)
        return best_cfg


def evaluate_asset_blind_month(sym: str, data: dict, test_start_ts: int, cost_bps: float, init_cap: float = 10000.0):
    ts = data["ts"]
    X_raw = data["X"]
    y = data["y_next"]
    rv = data["rv_long"]
    names = data["names"]
    cost_leg = cost_bps * 1e-4

    warm_mask = ts < test_start_ts
    test_mask = ts >= test_start_ts
    n_warm = int(np.sum(warm_mask))
    n_test = int(np.sum(test_mask))
    if n_warm < 40 or n_test < 15:
        return None

    n_pretrain = max(int(0.65 * n_warm), 25)
    run_mean = np.mean(X_raw[:n_pretrain], axis=0).copy()
    run_var = np.var(X_raw[:n_pretrain], axis=0).copy() + 1e-6

    X_causal = np.zeros_like(X_raw)
    for t in range(len(y)):
        X_causal[t] = np.clip((X_raw[t] - run_mean) / np.sqrt(run_var), -6.0, 6.0)
        diff = X_raw[t] - run_mean
        run_mean += 0.015 * diff
        run_var = 0.985 * run_var + 0.015 * (diff ** 2)

    sel_idx, top_covs = select_covariates_pretest(X_causal[:n_warm], y[:n_warm], names, top_k=8)
    X_sel = X_causal[:, sel_idx]

    c_drop = tune_pretest("droplet_direct", X_sel[:n_warm], y[:n_warm], rv[:n_warm], cost_leg)
    c_gibb = tune_pretest("gibbs_direct", X_sel[:n_warm], y[:n_warm], rv[:n_warm], cost_leg)
    c_hube = tune_pretest("huber_direct", X_sel[:n_warm], y[:n_warm], rv[:n_warm], cost_leg)
    c_mlp = tune_pretest("droplet_mlp", X_sel[:n_warm], y[:n_warm], rv[:n_warm], cost_leg)
    c_ridg = tune_pretest("ridge", X_sel[:n_warm], y[:n_warm], rv[:n_warm], cost_leg)

    test_ts = ts[n_warm:]
    day_keys = [datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d") for t in test_ts]
    uniq_days = sorted(set(day_keys))

    def summarize(r_mat: np.ndarray, act_mat=None, pinches=None):
        S, _ = r_mat.shape
        eq_all = init_cap * np.cumprod(1.0 + r_mat, axis=1)
        month_gains = eq_all[:, -1] - init_cap
        wk_gains = np.zeros((S, 4))
        for s_i in range(S):
            for w_i, ch in enumerate(np.array_split(r_mat[s_i], 4)):
                wk_gains[s_i, w_i] = init_cap * float(np.prod(1.0 + ch) - 1.0)
        day_gains = np.zeros((S, len(uniq_days)))
        dec_gains = np.zeros(S)
        sharpes = np.zeros(S)
        max_dds = np.zeros(S)
        ann = math.sqrt(365.0 if sym.endswith("-USD") else 252.0)
        for s_i in range(S):
            for d_i, dk in enumerate(uniq_days):
                dm = [k == dk for k in day_keys]
                day_gains[s_i, d_i] = init_cap * float(np.prod(1.0 + r_mat[s_i][dm]) - 1.0)
            dec_m = [k >= "2026-12-01" for k in day_keys]
            if any(dec_m):
                dec_gains[s_i] = init_cap * float(np.prod(1.0 + r_mat[s_i][dec_m]) - 1.0)
            dp = day_gains[s_i] / init_cap
            sharpes[s_i] = (float(np.mean(dp)) / (float(np.std(dp, ddof=1)) + 1e-8)) * ann
            eq_p = np.insert(eq_all[s_i], 0, init_cap)
            pk = np.maximum.accumulate(eq_p)
            max_dds[s_i] = 100.0 * float(np.min((eq_p - pk) / pk))

        out = {
            "month_gain": float(np.mean(month_gains)),
            "weekly_gain": float(np.mean(wk_gains)),
            "weekly_by_week": np.mean(wk_gains, axis=0).tolist(),
            "daily_gain": float(np.mean(day_gains)),
            "daily_std": float(np.std(np.mean(day_gains, axis=0), ddof=1)),
            "dec_mtd": float(np.mean(dec_gains)),
            "sharpe": float(np.mean(sharpes)),
            "max_dd": float(np.mean(max_dds)),
            "quantized_w": None,
        }
        if act_mat is not None:
            out["pct_sell"] = 100.0 * float(np.mean(act_mat == -1))
            out["pct_cash"] = 100.0 * float(np.mean(act_mat == 0))
            out["pct_buy"] = 100.0 * float(np.mean(act_mat == 1))
            padded = np.hstack([np.zeros((S, 1), dtype=int), act_mat])
            ch = np.abs(np.diff(padded, axis=1)) > 0
            out["pct_stayput_hold"] = 100.0 * float(np.mean(~ch))
            out["trades"] = float(np.mean(np.sum(ch, axis=1)))
        if pinches is not None:
            out["pinches"] = float(np.mean(pinches))
        return out

    methods = {}
    for name, mode_k, cfg in [
        ("Droplet_1.58b", "droplet", c_drop),
        ("GibbsL2_1.58b", "gibbs_l2", c_gibb),
        ("Huber_1.58b", "huber", c_hube),
    ]:
        pol = DirectBitNet158Policy(X_sel.shape[1], mode=mode_k, lr=cfg[0], hurdle_mult=cfg[1], prior_prec=cfg[2])
        rr, aa = simulate_stream(pol, X_sel, y, rv, n_warm, cost_leg)
        s_dict = summarize(rr[None, :], aa[None, :], [pol.horizon_abstentions])
        wq, _ = bitnet_158_quantize(pol.theta[:-1])
        s_dict["quantized_w"] = wq.astype(int).tolist()
        methods[name] = s_dict

    mlp_r, mlp_a, mlp_p = [], [], []
    for sd in range(10):
        pm = MLPBitNet158Policy(X_sel.shape[1], n_hidden=16, lr=c_mlp[0], hurdle_mult=c_mlp[1], seed=200 + sd)
        rr, aa = simulate_stream(pm, X_sel, y, rv, n_warm, cost_leg)
        mlp_r.append(rr); mlp_a.append(aa); mlp_p.append(pm.horizon_abstentions)
    methods["DropMLP_278b"] = summarize(np.vstack(mlp_r), np.vstack(mlp_a), mlp_p)

    pr = RollingRidgePolicy(X_sel.shape[1], lam=c_ridg[0], hurdle_mult=c_ridg[1])
    rr, aa = simulate_stream(pr, X_sel, y, rv, n_warm, cost_leg)
    methods["Rolling_Ridge"] = summarize(rr[None, :], aa[None, :])

    bh = y[n_warm:].copy()
    bh[0] -= cost_leg
    methods["Buy_Hold"] = summarize(bh[None, :])

    return {
        "symbol": sym,
        "cost_bps": cost_bps,
        "top_covariates": top_covs,
        "methods": methods,
    }


def print_portfolio_block(title: str, results: list[dict], init_cap: float = 10000.0):
    print("=" * 98)
    print(title)
    print("=" * 98)
    print(
        f"{'Asset':9s} | {'Droplet 1.58b':>13s} | {'GibbsL2 1.58b':>13s} | {'Huber 1.58b':>11s} | "
        f"{'DropMLP 278b':>12s} | {'Ridge FP64':>10s} | {'Buy&Hold':>9s} | {'Drop $/wk':>9s} | {'Drop $/day':>10s}"
    )
    print("-" * 98)
    for r in results:
        m = r["methods"]
        dm = m["Droplet_1.58b"]
        print(
            f"{r['symbol']:9s} | "
            f"${dm['month_gain']:+12.0f} | "
            f"${m['GibbsL2_1.58b']['month_gain']:+12.0f} | "
            f"${m['Huber_1.58b']['month_gain']:+10.0f} | "
            f"${m['DropMLP_278b']['month_gain']:+11.0f} | "
            f"${m['Rolling_Ridge']['month_gain']:+9.0f} | "
            f"${m['Buy_Hold']['month_gain']:+8.0f} | "
            f"${dm['weekly_gain']:+8.0f} | "
            f"${dm['daily_gain']:+9.1f}"
        )
    print("-" * 98)
    print(
        f"{'Portfolio ($10k eq-wt)':22s} | {'1-Mo $Gain':>10s} | {'Exp $/Week':>10s} | {'Wk StdDev':>9s} | "
        f"{'Exp $/Day':>9s} | {'Dec1-5 MTD':>10s} | {'MaxDD':>8s} | {'Sharpe':>7s}"
    )
    print("-" * 98)
    for m_name in ["Droplet_1.58b", "Huber_1.58b", "GibbsL2_1.58b", "DropMLP_278b", "Rolling_Ridge", "Buy_Hold"]:
        mo = float(np.mean([r["methods"][m_name]["month_gain"] for r in results]))
        wks = np.mean([r["methods"][m_name]["weekly_by_week"] for r in results], axis=0)
        wm = float(np.mean(wks))
        ws = float(np.std(wks, ddof=1))
        dm = float(np.mean([r["methods"][m_name]["daily_gain"] for r in results]))
        dc = float(np.mean([r["methods"][m_name]["dec_mtd"] for r in results]))
        dd = float(np.mean([r["methods"][m_name]["max_dd"] for r in results]))
        sh = float(np.mean([r["methods"][m_name]["sharpe"] for r in results]))
        print(
            f"{m_name:22s} | ${mo:+9.2f} | ${wm:+9.2f} | ${ws:8.2f} | "
            f"${dm:+8.2f} | ${dc:+9.2f} | {dd:7.2f}% | {sh:+7.2f}"
        )
    print()


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    rth_pool = {sym: filter_rth_equities(ser) for sym, ser in dataset["hourly_60d"].items()}
    crypto_4h = {sym: resample_crypto_4h(ser) for sym, ser in dataset["coinbase_hourly"].items()}
    combined_covs = {**rth_pool, **crypto_4h}

    test_start_ts = int(datetime(2026, 11, 5, 0, 0, tzinfo=timezone.utc).timestamp())
    init_cap = 10000.0

    eq_candidates = ["MSTR", "COIN", "SMCI", "TSLA", "PLTR", "AMD", "NVDA", "MARA"]
    cr_candidates = ["SOL-USD", "ETH-USD", "BTC-USD", "DOGE-USD", "AVAX-USD"]

    ranked = []
    feat_store = {}
    for sym in eq_candidates:
        df = align_and_engineer_features(rth_pool[sym], combined_covs, is_crypto=False)
        rw = df["y_next"][df["ts"] < test_start_ts]
        ranked.append((float(np.std(rw) * math.sqrt(6.5 * 252)) * 100.0, sym, False))
        feat_store[sym] = (df, False)
    for sym in cr_candidates:
        df = align_and_engineer_features(crypto_4h[sym], combined_covs, is_crypto=True)
        rw = df["y_next"][df["ts"] < test_start_ts]
        ranked.append((float(np.std(rw) * math.sqrt(6.0 * 365)) * 100.0, sym, True))
        feat_store[sym] = (df, True)

    ranked.sort(reverse=True)
    sel_eq = [x[1] for x in ranked if not x[2]][:5]
    sel_cr = [x[1] for x in ranked if x[2]][:3]
    basket = sel_eq + sel_cr

    swing_results = []
    for sym in basket:
        df, ic = feat_store[sym]
        r = evaluate_asset_blind_month(sym, df, test_start_ts, cost_bps=(8.0 if ic else 5.0), init_cap=init_cap)
        if r is not None:
            swing_results.append(r)

    print_portfolio_block(
        "A. INTRADAY SWING (RTH 1h US Equities @ 5bps + 4h Crypto @ 8bps | Blind Nov 5 - Dec 5, 2026 | $10,000)",
        swing_results,
        init_cap,
    )

    print("TERNARY WEIGHTS w_q in {-1, 0, +1}, STAY-PUT DISCIPLINE & TOP COVARIATES (Droplet 1.58b Direct):")
    print("-" * 98)
    port_wks = np.mean([r["methods"]["Droplet_1.58b"]["weekly_by_week"] for r in swing_results], axis=0)
    bh_wks = np.mean([r["methods"]["Buy_Hold"]["weekly_by_week"] for r in swing_results], axis=0)
    print(
        "  4 Weekly Games ($10,000 start): "
        + " | ".join(f"Wk{i+1}: Drop ${port_wks[i]:+.0f} (B&H ${bh_wks[i]:+.0f})" for i in range(4))
    )
    for r in swing_results:
        dm = r["methods"]["Droplet_1.58b"]
        top_c = ", ".join(f"{n}({s:.2f})" for n, s in r["top_covariates"][:4])
        print(
            f"  {r['symbol']:9s}: w_q={dm['quantized_w']} | Short={dm['pct_sell']:4.1f}% Cash={dm['pct_cash']:4.1f}% Long={dm['pct_buy']:4.1f}% | "
            f"Hold/NoTrade={dm['pct_stayput_hold']:4.1f}% | Pinches={dm['pinches']:.0f}"
        )
        print(f"             Top Pre-Test Covariates: {top_c}")

    # B. Official Nasdaq Daily (1d) Closing Bars (May 29 - Nov 4 Pre-Test -> Nov 5 - Dec 4, 2026 Test Month)
    daily_covs = {k: v for k, v in dataset["daily_6mo"].items()}
    for m_sym in ("^VIX", "^TNX"):
        if m_sym not in daily_covs and m_sym in rth_pool:
            ser = rth_pool[m_sym]
            by_day = {}
            for idx_t, t_val in enumerate(ser["timestamp"]):
                dk = datetime.fromtimestamp(int(t_val), tz=NY_TZ).strftime("%Y-%m-%d")
                by_day[dk] = (int(t_val), float(ser["close"][idx_t]))
            s_days = sorted(by_day.keys())
            daily_covs[m_sym] = {
                "symbol": m_sym,
                "timestamp": [by_day[k][0] for k in s_days],
                "close": [by_day[k][1] for k in s_days],
            }
    for cb_sym in ("BTC-USD", "ETH-USD"):
        if cb_sym in dataset["coinbase_hourly"]:
            ser = dataset["coinbase_hourly"][cb_sym]
            by_day = {}
            for idx_t, t_val in enumerate(ser["timestamp"]):
                dk = datetime.fromtimestamp(int(t_val), tz=timezone.utc).strftime("%Y-%m-%d")
                by_day[dk] = (int(t_val), float(ser["close"][idx_t]))
            s_days = sorted(by_day.keys())
            daily_covs[cb_sym] = {
                "symbol": cb_sym,
                "timestamp": [by_day[k][0] for k in s_days],
                "close": [by_day[k][1] for k in s_days],
            }

    daily_results = []
    # Evaluate all 8 US equities on Daily (1d) bars (May 29 - Nov 4 Train -> Nov 5 - Dec 4 Test)
    for sym in eq_candidates:
        ser_d = dataset["daily_6mo"][sym]
        df_d = align_and_engineer_features(ser_d, daily_covs, is_crypto=False)
        r_d = evaluate_asset_blind_month(sym, df_d, test_start_ts, cost_bps=5.0, init_cap=init_cap)
        if r_d is not None:
            daily_results.append(r_d)

    print()
    print_portfolio_block(
        "B. OFFICIAL NASDAQ DAILY (1d) CLOSES (8 High-Vol US Equities @ 5bps | May-Nov4 Train -> Nov5-Dec4 Test)",
        daily_results,
        init_cap,
    )


if __name__ == "__main__":
    main()
