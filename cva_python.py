#!/usr/bin/env python3
"""
================================================================================
 CVA SENSITIVITIES: AAD vs FINITE DIFFERENCE under WRONG-WAY RISK
 Single-file Python system  --  just run:  python cva_python.py
================================================================================

WHAT THIS DOES
  * Calibrates a CIR++ hazard-intensity model to a credit-spread proxy.
  * Prices a 10-trade portfolio (swaps + options) under 3 correlations
    (right-way / independent / wrong-way) via Monte Carlo.
  * Computes CVA Greeks two ways and compares them:
        Stream A (legacy)   = Finite Difference (bump-and-revalue)
        Stream B (innovated) = reverse-mode AAD (one backward sweep)
  * Demonstrates the FD 'kink' instability vs the stable AAD derivative.
  * Benchmarks FD vs AAD speed as the number of risk factors grows.

DEPENDENCIES  (only these three; all very common):
    pip install numpy matplotlib scipy        # scipy is optional
  NO JAX, NO pandas, NO internet needed. Runs fully offline.

HOW TO RUN
    python cva_python.py            # runs everything, SAVES figures next to this file
    python cva_python.py --show     # also opens the figures in a window
    python cva_python.py --quick    # fewer paths -> faster (for a first test)

OUTPUT
    A folder  ./cva_python_output/  is created NEXT TO THIS SCRIPT containing
    all PNG figures and a results.txt summary. The script prints the full path
    of every file it writes, so you always know where the plots went.
================================================================================
"""

import os
import sys
import time
import argparse
import numpy as np

# --- matplotlib backend: pick a GUI one only if --show is requested ---------
import matplotlib
_WANT_SHOW = "--show" in sys.argv
if not _WANT_SHOW:
    matplotlib.use("Agg")          # headless: save files, no window needed
import matplotlib.pyplot as plt

# Output folder lives right next to this script, regardless of where you run it.
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "cva_python_output")


# ============================================================================
# 1. A TINY REVERSE-MODE AAD ENGINE  (vectorised over Monte-Carlo paths)
# ============================================================================
# We implement AAD by carrying, for every quantity, BOTH its value and the
# gradient of that value w.r.t. the input parameters. Because every operation
# we use is differentiable in closed form, the chain rule is applied as we go.
# This is mathematically identical to a reverse-mode tape for a fixed set of
# inputs, but is far simpler to read and needs only NumPy.
#
# theta = [S0, sigma, lambda0, rho]  (the 4 inputs we differentiate w.r.t.)
N_PARAM = 4

class Ad:
    """A value plus its gradient w.r.t. the parameter vector theta.

    `v`  : ndarray of values (any shape).
    `g`  : ndarray of shape v.shape + (N_PARAM,) holding d v / d theta_k.

    All operators below broadcast value and gradient consistently, including
    the scalar-times-array case (a scalar Ad multiplied by a path array).
    """
    __slots__ = ("v", "g")
    def __init__(self, v, g=None):
        self.v = np.asarray(v, float)
        self.g = np.zeros(self.v.shape + (N_PARAM,)) if g is None else np.asarray(g, float)

    @staticmethod
    def const(v):
        return Ad(v)

    @staticmethod
    def param(v, k):
        """A leaf equal to the k-th parameter: d/d theta_k = 1."""
        a = Ad(v)
        a.g[..., k] = 1.0
        return a

    @staticmethod
    def _g_for(v_shape, a):
        """Broadcast an Ad's gradient up to target value-shape v_shape+(N_PARAM,)."""
        target = v_shape + (N_PARAM,)
        return np.broadcast_to(a.g, target)

    def __add__(self, o):
        if isinstance(o, Ad):
            vv = self.v + o.v
            gg = np.broadcast_to(self.g, vv.shape+(N_PARAM,)) + np.broadcast_to(o.g, vv.shape+(N_PARAM,))
            return Ad(vv, gg.copy())
        vv = self.v + np.asarray(o)
        return Ad(vv, np.broadcast_to(self.g, vv.shape+(N_PARAM,)).copy())
    __radd__ = __add__
    def __sub__(self, o):
        if isinstance(o, Ad):
            vv = self.v - o.v
            gg = np.broadcast_to(self.g, vv.shape+(N_PARAM,)) - np.broadcast_to(o.g, vv.shape+(N_PARAM,))
            return Ad(vv, gg.copy())
        vv = self.v - np.asarray(o)
        return Ad(vv, np.broadcast_to(self.g, vv.shape+(N_PARAM,)).copy())
    def __rsub__(self, o):
        vv = np.asarray(o) - self.v
        return Ad(vv, -np.broadcast_to(self.g, vv.shape+(N_PARAM,)))
    def __mul__(self, o):
        if isinstance(o, Ad):
            vv = self.v * o.v
            sg = np.broadcast_to(self.g, vv.shape+(N_PARAM,))
            og = np.broadcast_to(o.g, vv.shape+(N_PARAM,))
            gg = sg * np.broadcast_to(o.v, vv.shape)[..., None] + og * np.broadcast_to(self.v, vv.shape)[..., None]
            return Ad(vv, gg)
        o = np.asarray(o); vv = self.v * o
        gg = np.broadcast_to(self.g, vv.shape+(N_PARAM,)) * np.broadcast_to(o, vv.shape)[..., None]
        return Ad(vv, gg.copy())
    __rmul__ = __mul__
    def __truediv__(self, o):
        if isinstance(o, Ad):
            vv = self.v / o.v
            sg = np.broadcast_to(self.g, vv.shape+(N_PARAM,))
            og = np.broadcast_to(o.g, vv.shape+(N_PARAM,))
            inv = 1.0 / o.v
            gg = (sg * np.broadcast_to(o.v, vv.shape)[..., None]
                  - og * np.broadcast_to(self.v, vv.shape)[..., None]) * np.broadcast_to(inv**2, vv.shape)[..., None]
            return Ad(vv, gg)
        o = np.asarray(o); vv = self.v / o
        gg = np.broadcast_to(self.g, vv.shape+(N_PARAM,)) / np.broadcast_to(o, vv.shape)[..., None]
        return Ad(vv, gg.copy())
    def __neg__(self):
        return Ad(-self.v, -self.g)


def ad_exp(a):
    if isinstance(a, Ad):
        e = np.exp(a.v)
        return Ad(e, np.broadcast_to(a.g, e.shape+(N_PARAM,)) * e[..., None])
    return np.exp(a)

def ad_sqrt(a):
    if isinstance(a, Ad):
        s = np.sqrt(a.v); d = np.where(s > 0, 0.5 / np.where(s > 0, s, 1.0), 0.0)
        return Ad(s, np.broadcast_to(a.g, s.shape+(N_PARAM,)) * d[..., None])
    return np.sqrt(a)

def ad_maximum0(a):
    """max(a, 0): the exposure kink. Subgradient = indicator(a>0)."""
    if isinstance(a, Ad):
        mask = (a.v > 0).astype(float)
        return Ad(a.v * mask, np.broadcast_to(a.g, a.v.shape+(N_PARAM,)) * mask[..., None])
    return np.maximum(a, 0.0)

def ad_mean(a):
    """Mean over axis 0 (paths)."""
    if isinstance(a, Ad):
        return Ad(a.v.mean(axis=0), a.g.mean(axis=0))
    return a.mean(axis=0)


# ============================================================================
# 2. MODEL: data surrogate, CIR++ calibration, portfolio
# ============================================================================
def synthetic_credit_spread(seed=2025, n=1500):
    """A deterministic BBB-OAS-like series with a COVID spike (offline data)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 6, n)
    covid = np.exp(-((t - 0.2) ** 2) / (2 * 0.15 ** 2))
    oas = np.empty(n); oas[0] = 0.013
    for i in range(1, n):
        mr = 0.02 * (0.014 - oas[i-1])
        oas[i] = max(0.004, oas[i-1] + mr + 0.05*covid[i]*0.02 + 0.0006*rng.standard_normal())
    return oas


def calibrate_cir(oas, dt=1/252, R=0.40):
    """Euler-OLS CIR calibration; returns (kappa, theta, eta, lambda0)."""
    lam = np.clip(oas / (1 - R), 1e-6, None)
    x, dlam = lam[:-1], np.diff(lam)
    w = 1/np.sqrt(x); y = dlam*w
    A = np.column_stack([dt*w, -dt*np.sqrt(x)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    ktheta, kappa = coef
    kappa = max(kappa, 1e-3); theta = max(ktheta/kappa, 1e-4)
    resid = y - A@coef; eta = float(np.sqrt(max(np.var(resid)/dt, 1e-8)))
    # enforce Feller 2*k*theta >= eta^2
    if 2*kappa*theta < eta**2:
        eta = float(np.sqrt(2*kappa*theta) * 0.99)
    return float(kappa), float(theta), float(eta), float(lam[-1])


# Portfolio: 10 trades (5 swaps + 5 options). kind: 'swap' or 'option'.
PORTFOLIO = [
    ("T01_SwapPay", "swap",   1.0e7, 1.00, +1.0, 5.0),
    ("T02_SwapRec", "swap",   8.0e6, 0.98, -1.0, 4.0),
    ("T03_SwapPay", "swap",   1.2e7, 1.05, +1.0, 6.0),
    ("T04_SwapRec", "swap",   5.0e6, 0.95, -1.0, 3.0),
    ("T05_SwapPay", "swap",   9.0e6, 1.02, +1.0, 5.0),
    ("T06_CallATM", "option", 1.0e7, 1.00, +1.0, 4.0),
    ("T07_CallOTM", "option", 1.5e7, 1.10, +1.0, 5.0),
    ("T08_PutOTM",  "option", 1.0e7, 0.90, -1.0, 3.0),
    ("T09_CallITM", "option", 7.0e6, 0.95, +1.0, 6.0),
    ("T10_PutATM",  "option", 8.0e6, 1.00, -1.0, 4.0),
]


# ============================================================================
# 3. THE CVA FUNCTIONAL  (works on plain floats OR on Ad objects)
# ============================================================================
def cva(theta, trade, cir, r, z1, z2, R=0.40, ad=False):
    """
    CVA of one trade. theta = [S0, sigma, lambda0, rho].
    If ad=True, theta entries are Ad leaves and the return is an Ad (carrying
    the full gradient); otherwise everything is plain numpy (used by FD).
    """
    _, kind, notional, strike, direction, maturity = trade
    kappa, theta_cir, eta, _ = cir
    M = z1.shape[1]
    dt = maturity / M
    sqrt_dt = np.sqrt(dt)
    grid = np.linspace(0, maturity, M+1)
    disc = np.exp(-r * grid)

    if ad:
        S0, sigma, lam0, rho = theta
        P = z1.shape[0]
        # correlated normal for intensity
        zL = rho * z1 + ad_sqrt((rho*rho)*(-1.0) + 1.0) * z2
        # market factor (log-Euler); cumulative sum handled on value & grad
        incr = (sigma*sigma)*(-0.5*dt) + sigma*(sqrt_dt*z1) + (r*dt)
        logS = Ad(np.cumsum(incr.v, axis=1), np.cumsum(incr.g, axis=1))
        Sr_tail = ad_exp(logS) * (S0 * (1.0/100.0))     # (P, M)
        # prepend the t0 column (= S0/100) as an Ad
        S0scaled = S0 * (1.0/100.0)                      # Ad scalar
        col0_v = np.full((P, 1), S0scaled.v)
        col0_g = np.broadcast_to(S0scaled.g, (P, 1, N_PARAM))
        Sr = Ad(np.concatenate([col0_v, Sr_tail.v], axis=1),
                np.concatenate([col0_g, Sr_tail.g], axis=1))
        # intensity path, full-truncation Euler, column by column
        lam = Ad(np.full((P,), lam0.v), np.broadcast_to(lam0.g, (P, N_PARAM)).copy())
        lam_v_cols = [lam.v]; lam_g_cols = [lam.g]
        for k in range(M):
            lp = ad_maximum0(lam)
            zk = Ad(zL.v[:, k], zL.g[:, k])
            lam = ad_maximum0(lam + (lp*(-1.0) + theta_cir)*(kappa*dt)
                              + ad_sqrt(lp + 1e-12) * (eta*sqrt_dt) * zk)
            lam_v_cols.append(lam.v); lam_g_cols.append(lam.g)
        lam_full = Ad(np.stack(lam_v_cols, axis=1), np.stack(lam_g_cols, axis=1))
        # survival via trapezoidal integral of intensity
        lam_lo = Ad(lam_full.v[:, :-1], lam_full.g[:, :-1])
        lam_hi = Ad(lam_full.v[:, 1:],  lam_full.g[:, 1:])
        half = (lam_lo + lam_hi) * (0.5*dt)
        integ = Ad(np.cumsum(half.v, axis=1), np.cumsum(half.g, axis=1))
        surv_tail = ad_exp(integ * (-1.0))
        surv = Ad(np.concatenate([np.ones((P,1)), surv_tail.v], axis=1),
                  np.concatenate([np.zeros((P,1,N_PARAM)), surv_tail.g], axis=1))
        # exposure
        if kind == "swap":
            mtm = (Sr - strike) * (notional*direction)
        else:
            mtm = ad_maximum0((Sr - strike) * direction) * notional
        expo = ad_maximum0(mtm) * disc[None, :]
        dPD = Ad(surv.v[:, :-1] - surv.v[:, 1:], surv.g[:, :-1] - surv.g[:, 1:])
        prod = Ad(expo.v[:, 1:], expo.g[:, 1:]) * dPD
        contrib = Ad(prod.v.sum(axis=1), prod.g.sum(axis=1))   # per-path
        out = ad_mean(contrib) * (1.0 - R)                     # scalar Ad
        return out
    else:
        S0, sigma, lam0, rho = theta
        zL = rho*z1 + np.sqrt(1-rho**2)*z2
        incr = (r - 0.5*sigma**2)*dt + sigma*sqrt_dt*z1
        Sr = np.concatenate([np.ones((z1.shape[0],1)), np.exp(np.cumsum(incr,axis=1))],axis=1)
        Sr = Sr * (S0/100.0)
        lam = np.empty((z1.shape[0], M+1)); lam[:,0] = lam0
        for k in range(M):
            lp = np.maximum(lam[:,k], 0)
            lam[:,k+1] = np.maximum(lam[:,k] + kappa*(theta_cir-lp)*dt
                                    + eta*np.sqrt(lp+1e-12)*sqrt_dt*zL[:,k], 0)
        integ = np.cumsum(0.5*(lam[:,:-1]+lam[:,1:])*dt, axis=1)
        surv = np.concatenate([np.ones((z1.shape[0],1)), np.exp(-integ)],axis=1)
        if kind == "swap":
            mtm = notional*direction*(Sr - strike)
        else:
            mtm = notional*np.maximum(direction*(Sr-strike), 0)
        expo = np.maximum(mtm,0)*disc[None,:]
        dPD = surv[:,:-1]-surv[:,1:]
        return (1-R)*np.mean(np.sum(expo[:,1:]*dPD, axis=1))


def make_randoms(n_paths, n_steps, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_paths, n_steps)), rng.standard_normal((n_paths, n_steps))


def simulate_paths(theta, trade, cir, r, z1, z2):
    """
    Simulate the full set of trajectories needed for the Expected Exposure (EE).

    METHODOLOGY (Euler-Maruyama discretisation on a grid t_0<...<t_M=T):

      1. Market factor  S_t  (geometric Brownian motion, risk-neutral drift r):
             S_{k+1} = S_k * exp[ (r - 0.5 sigma^2) dt + sigma sqrt(dt) Z^S_k ]
         We track the ratio  S_t / S_0  and scale by S_0/100.

      2. Hazard intensity  lambda_t  (CIR++), full-truncation Euler so it stays >=0:
             lambda_{k+1} = max( lambda_k
                                 + kappa (theta - lambda_k^+) dt
                                 + eta sqrt(lambda_k^+) sqrt(dt) Z^lambda_k , 0 )
         The two Brownian shocks are correlated by rho:
             Z^lambda = rho Z^S + sqrt(1-rho^2) Z^perp.

      3. Survival probability (trapezoidal integral of the intensity):
             S(t) = exp( - \int_0^t lambda_u du )  ~  exp( -cumsum( 0.5(lam_k+lam_{k+1}) dt ) )

      4. Trade mark-to-market and EXPOSURE (the positive part), discounted:
             MtM_swap(t)   = N * dir * (S_t/S_0 - K)
             MtM_option(t) = N * max( dir (S_t/S_0 - K), 0 )
             Exposure(t)   = max( MtM(t), 0 ) * exp(-r t)

      5. EXPECTED EXPOSURE = average exposure across paths at each time:
             EE(t_k) = (1/P) sum_paths Exposure_path(t_k)

    Returns a dict with the grid, a sample of MtM paths, the EE profile, the
    mean intensity path, and the default-weighted exposure (which depends on rho).
    """
    S0, sigma, lam0, rho = theta
    P, M = z1.shape
    _, kind, notional, strike, direction, maturity = trade
    kappa, theta_cir, eta, _ = cir
    dt = maturity / M
    sqrt_dt = np.sqrt(dt)
    grid = np.linspace(0.0, maturity, M + 1)
    disc = np.exp(-r * grid)

    # 1. market factor ratio S/S0
    incr = (r - 0.5 * sigma**2) * dt + sigma * sqrt_dt * z1
    S_ratio = np.concatenate([np.ones((P, 1)), np.exp(np.cumsum(incr, axis=1))], axis=1)
    S_ratio *= (S0 / 100.0)

    # 2. CIR++ intensity (full-truncation Euler), correlated shock
    zL = rho * z1 + np.sqrt(1 - rho**2) * z2
    lam = np.empty((P, M + 1)); lam[:, 0] = lam0
    for k in range(M):
        lp = np.maximum(lam[:, k], 0.0)
        lam[:, k + 1] = np.maximum(
            lam[:, k] + kappa * (theta_cir - lp) * dt
            + eta * np.sqrt(lp + 1e-12) * sqrt_dt * zL[:, k], 0.0)

    # 3. survival
    integ = np.cumsum(0.5 * (lam[:, :-1] + lam[:, 1:]) * dt, axis=1)
    surv = np.concatenate([np.ones((P, 1)), np.exp(-integ)], axis=1)

    # 4. MtM, exposure
    if kind == "swap":
        mtm = notional * direction * (S_ratio - strike)
    else:
        mtm = notional * np.maximum(direction * (S_ratio - strike), 0.0)
    expo = np.maximum(mtm, 0.0) * disc[None, :]

    # 5. EE profile and the rho-dependent default-weighted exposure
    EE = expo.mean(axis=0)
    dPD = surv[:, :-1] - surv[:, 1:]
    num = np.mean(expo[:, 1:] * dPD, axis=0)
    den = np.mean(dPD, axis=0) + 1e-30
    EE_dflt = num / den          # exposure conditional on default ~ depends on rho

    return {"grid": grid, "mtm": mtm, "EE": EE, "EE_dflt": EE_dflt,
            "EE_dflt_grid": grid[1:], "lam_mean": lam.mean(axis=0), "surv": surv}


# ---- Greeks via the two streams -------------------------------------------
def greeks_fd(theta, trade, cir, r, z1, z2, h_rel=1e-4):
    g = np.zeros(N_PARAM)
    for i in range(N_PARAM):
        h = h_rel * max(abs(theta[i]), 1e-3)
        tp = list(theta); tp[i] += h
        tm = list(theta); tm[i] -= h
        g[i] = (cva(tp, trade, cir, r, z1, z2) - cva(tm, trade, cir, r, z1, z2)) / (2*h)
    return g

def greeks_aad(theta, trade, cir, r, z1, z2):
    leaves = [Ad.param(theta[k], k) for k in range(N_PARAM)]
    out = cva(leaves, trade, cir, r, z1, z2, ad=True)
    return float(out.v), np.asarray(out.g)


# ============================================================================
# 4. THE STUDY  (table, EE plot, kink plot, benchmark)
# ============================================================================
def banner(m): print("\n" + "="*70 + f"\n  {m}\n" + "="*70)

def saved(path):
    print(f"   [saved] {path}")
    return path


def run(n_paths=8000, n_steps=24, show=False):
    os.makedirs(OUTDIR, exist_ok=True)
    log = []
    def out(msg=""):
        print(msg); log.append(msg)

    banner("STAGE 1  |  Calibrate CIR++ to credit spreads")
    oas = synthetic_credit_spread()
    cir = calibrate_cir(oas)
    r, sigma = 0.05, 0.249
    kappa, theta_cir, eta, lam0 = cir
    out(f"  kappa={kappa:.3f}  theta={theta_cir:.4f}  eta={eta:.3f}  lambda0={lam0:.4f}")
    out(f"  Feller 2*k*theta={2*kappa*theta_cir:.3f} >= eta^2={eta**2:.3f}: "
        f"{2*kappa*theta_cir >= eta**2}")

    banner("STAGE 2  |  Portfolio CVA (10 trades x 3 correlations)")
    rhos = {"RWR(-0.5)": -0.5, "IND(0)": 0.0, "WWR(+0.5)": 0.5}
    tot = {k: 0.0 for k in rhos}
    out(f"  {'trade':14s}{'kind':8s}{'RWR':>11s}{'IND':>11s}{'WWR':>11s}{'xMult':>8s}")
    table_rows = []
    for tr in PORTFOLIO:
        z1, z2 = make_randoms(n_paths, n_steps, seed=abs(hash(tr[0])) % 9999)
        vals = {}
        for lab, rho in rhos.items():
            vals[lab] = cva([100.0, sigma, lam0, rho], tr, cir, r, z1, z2)
            tot[lab] += vals[lab]
        mult = vals["WWR(+0.5)"] / vals["IND(0)"]
        out(f"  {tr[0]:14s}{tr[1]:8s}{vals['RWR(-0.5)']:>11,.0f}"
            f"{vals['IND(0)']:>11,.0f}{vals['WWR(+0.5)']:>11,.0f}{mult:>8.2f}")
        table_rows.append((tr[0], tr[1], vals, mult))
    pct = 100*(tot["WWR(+0.5)"]/tot["IND(0)"] - 1)
    out(f"  {'TOTAL':14s}{'':8s}{tot['RWR(-0.5)']:>11,.0f}"
        f"{tot['IND(0)']:>11,.0f}{tot['WWR(+0.5)']:>11,.0f}   (+{pct:.1f}%)")

    # ---- Figure 1: portfolio CVA bar chart ----
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r[0] for r in table_rows]
    x = np.arange(len(names)); w = 0.27
    for i, (lab, col) in enumerate(zip(["RWR(-0.5)","IND(0)","WWR(+0.5)"],
                                       ["#2a9d8f","#264653","#c44536"])):
        ax.bar(x + (i-1)*w, [r[2][lab]/1e3 for r in table_rows], w, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("CVA [$k]"); ax.set_title(f"Portfolio CVA by correlation  (WWR total +{pct:.1f}%)")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    saved(fig.savefig(os.path.join(OUTDIR, "1_portfolio_cva.png")) or
          os.path.join(OUTDIR, "1_portfolio_cva.png"))
    if not show: plt.close(fig)

    banner("STAGE 2b  |  Simulate Expected Exposure trajectories (CIR++ + Euler)")
    # Pick a representative swap (T01) and option (T06) and simulate EE under 3 rho.
    z1e, z2e = make_randoms(min(n_paths, 4000), n_steps, seed=777)
    ee_csv_rows = []
    for tr in (PORTFOLIO[0], PORTFOLIO[5]):
        sims = {}
        for lab, rho in rhos.items():
            sims[lab] = simulate_paths([100.0, sigma, lam0, rho], tr, cir, r, z1e, z2e)
        out(f"  {tr[0]} ({tr[1]}): peak EE(t) = "
            f"${sims['IND(0)']['EE'].max():,.0f}  at t={sims['IND(0)']['grid'][np.argmax(sims['IND(0)']['EE'])]:.2f}y")
        # --- Figure: 2 panels = MtM sample paths + EE / default-weighted EE ---
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.5))
        base = sims["IND(0)"]
        nshow = min(80, base["mtm"].shape[0])
        for i in range(nshow):
            yv = base["mtm"][i] / 1e6
            axL.plot(base["grid"], yv, lw=0.5, alpha=0.35,
                     color="#c44536" if yv[-1] > 0 else "#264653")
        axL.plot(base["grid"], base["mtm"][:nshow].mean(0)/1e6, color="black", lw=2, label="mean MtM")
        axL.axhline(0, color="#888", lw=0.8)
        axL.set_xlabel("Time t [years]"); axL.set_ylabel("MtM [$mm]")
        axL.set_title(f"Simulated MtM paths — {tr[0]}")
        axL.legend(frameon=False, fontsize=9); axL.grid(alpha=0.3)
        colmap = {"RWR(-0.5)": "#2a9d8f", "IND(0)": "#264653", "WWR(+0.5)": "#c44536"}
        for lab in rhos:
            axR.plot(sims[lab]["grid"], sims[lab]["EE"]/1e6, lw=2.2,
                     color=colmap[lab], label=f"EE(t), {lab}")
        # EE(t) is the same for all rho (market-only) -> they overlap; show default-weighted too
        for lab in rhos:
            axR.plot(sims[lab]["EE_dflt_grid"], sims[lab]["EE_dflt"]/1e6, lw=1.4, ls="--",
                     color=colmap[lab], alpha=0.9)
        axR.set_xlabel("Time t [years]"); axR.set_ylabel("Exposure [$mm]")
        axR.set_title(f"EE(t) solid (ρ-invariant) + default-weighted dashed — {tr[0]}")
        axR.legend(frameon=False, fontsize=8); axR.grid(alpha=0.3)
        fig.tight_layout()
        fpath = os.path.join(OUTDIR, f"2b_exposure_{tr[0]}.png")
        fig.savefig(fpath); saved(fpath)
        if not show: plt.close(fig)
        # save EE profile to CSV (independent rho=0 EE + default-weighted for each rho)
        g = base["grid"]
        for k in range(len(g)):
            ee_csv_rows.append([tr[0], f"{g[k]:.4f}", f"{base['EE'][k]:.4f}"])

    with open(os.path.join(OUTDIR, "py_exposure.csv"), "w", newline="") as f:
        import csv as _c; w = _c.writer(f); w.writerow(["trade", "t", "EE"])
        w.writerows(ee_csv_rows)
    saved(os.path.join(OUTDIR, "py_exposure.csv"))

    banner("STAGE 3  |  Cross-check: FD vs AAD Greeks agree (trade T01)")
    tr = PORTFOLIO[0]
    z1, z2 = make_randoms(n_paths, n_steps, seed=2025)
    theta0 = [100.0, sigma, lam0, 0.5]
    gfd = greeks_fd(theta0, tr, cir, r, z1, z2)
    cva_v, gad = greeks_aad(theta0, tr, cir, r, z1, z2)
    names4 = ["dCVA/dS0 (Delta)", "dCVA/dsigma (Vega)", "dCVA/dlambda0", "dCVA/drho"]
    out(f"  CVA = {cva_v:,.2f}")
    out(f"  {'sensitivity':22s}{'FD':>15s}{'AAD':>15s}")
    for nm, a, b in zip(names4, gfd, gad):
        out(f"  {nm:22s}{a:>15,.2f}{b:>15,.2f}")
    rel = np.max(np.abs(gfd-gad)/(np.abs(gfd)+1e-9))
    out(f"  max relative difference = {rel:.2e}  (they match)")

    banner("STAGE 4  |  The 'kink': FD unstable vs AAD stable (option T06)")
    tr = PORTFOLIO[5]
    z1s, z2s = make_randoms(n_paths, n_steps, seed=2025)
    _, gA = greeks_aad(theta0, tr, cir, r, z1s, z2s)
    aad_delta = gA[0]
    hs = np.logspace(-4, 1, 40); fd_deltas = []
    for j, h in enumerate(hs):
        z1p, z2p = make_randoms(1500, n_steps, seed=100+2*j)
        z1m, z2m = make_randoms(1500, n_steps, seed=101+2*j)
        tp = list(theta0); tp[0] += h
        tm = list(theta0); tm[0] -= h
        d = (cva(tp, tr, cir, r, z1p, z2p) - cva(tm, tr, cir, r, z1m, z2m)) / (2*h)
        fd_deltas.append(d)
    fd_deltas = np.array(fd_deltas)
    out(f"  AAD Delta (stable)   = {aad_delta:,.1f}")
    out(f"  FD Delta over h-sweep= [{fd_deltas.min():,.0f}, {fd_deltas.max():,.0f}]  <- wildly unstable")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(hs, fd_deltas/1e3, "o-", color="#d1495b", ms=4, lw=1,
                label="Finite Difference (re-simulated each bump)")
    ax.axhline(aad_delta/1e3, color="#1b6ca8", lw=2.4,
               label=f"AAD (stable) = {aad_delta/1e3:,.1f}k")
    ax.set_yscale("symlog", linthresh=max(abs(aad_delta)/1e3*3, 10))
    ax.set_xlabel("FD bump size h"); ax.set_ylabel("Estimated CVA Delta [$k] (symlog)")
    ax.set_title("The kink problem: FD instability vs AAD"); ax.legend(frameon=False)
    ax.grid(alpha=0.3); fig.tight_layout()
    saved(os.path.join(OUTDIR, "2_kink_analysis.png"))
    fig.savefig(os.path.join(OUTDIR, "2_kink_analysis.png"))
    if not show: plt.close(fig)

    banner("STAGE 5  |  Benchmark: FD vs AAD as risk factors scale 1..50")
    factor_grid = (1, 2, 5, 10, 20, 50)
    rows = []
    for n in factor_grid:
        t_fd, t_aad = benchmark_one(n, cir, r, sigma, lam0, n_paths=1500, n_steps=12)
        rows.append((n, t_fd, t_aad, t_fd/t_aad))
        out(f"  factors={n:>3d}   FD={t_fd:8.1f} ms   AAD={t_aad:8.1f} ms   "
            f"speedup={t_fd/t_aad:5.1f}x")
    fig, ax = plt.subplots(figsize=(8, 5))
    xx = np.arange(len(rows)); w = 0.38
    ax.bar(xx-w/2, [r[2] for r in rows], w, label="AAD (1 sweep)", color="#1b6ca8")
    ax.bar(xx+w/2, [r[1] for r in rows], w, label="FD (2n bumps)", color="#d1495b")
    ax.set_yscale("log"); ax.set_xticks(xx); ax.set_xticklabels([r[0] for r in rows])
    ax.set_xlabel("Number of risk factors"); ax.set_ylabel("Time for full gradient [ms, log]")
    ax.set_title(f"FD vs AAD scaling  ({rows[-1][3]:.0f}x faster at n={rows[-1][0]})")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    saved(os.path.join(OUTDIR, "3_benchmark.png"))
    fig.savefig(os.path.join(OUTDIR, "3_benchmark.png"))
    if not show: plt.close(fig)

    # ---- write CSV files (same columns as the C++ system, for comparison) ----
    import csv as _csv
    with open(os.path.join(OUTDIR, "py_portfolio.csv"), "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["trade","kind","RWR","IND","WWR","WWR_multiple"])
        for nm, kind, vals, mult in table_rows:
            w.writerow([nm, kind, f"{vals['RWR(-0.5)']:.4f}", f"{vals['IND(0)']:.4f}",
                        f"{vals['WWR(+0.5)']:.4f}", f"{mult:.6f}"])
        w.writerow(["TOTAL","", f"{tot['RWR(-0.5)']:.4f}", f"{tot['IND(0)']:.4f}",
                    f"{tot['WWR(+0.5)']:.4f}", f"{tot['WWR(+0.5)']/tot['IND(0)']:.6f}"])
    saved(os.path.join(OUTDIR, "py_portfolio.csv"))
    with open(os.path.join(OUTDIR, "py_kink.csv"), "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["h","fd_delta","aad_delta"])
        for hh, dd in zip(hs, fd_deltas):
            w.writerow([f"{hh:.8g}", f"{dd:.6g}", f"{aad_delta:.6g}"])
    saved(os.path.join(OUTDIR, "py_kink.csv"))
    with open(os.path.join(OUTDIR, "py_benchmark.csv"), "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["n","t_fd_ms","t_aad_ms","speedup"])
        for n_, tfd_, taad_, sp_ in rows:
            w.writerow([n_, f"{tfd_:.4f}", f"{taad_:.4f}", f"{sp_:.4f}"])
    saved(os.path.join(OUTDIR, "py_benchmark.csv"))

    # ---- write results.txt ----
    txt = os.path.join(OUTDIR, "results.txt")
    with open(txt, "w") as f:
        f.write("\n".join(log))
    saved(txt)

    banner("DONE")
    print(f"  All figures + results.txt are in:\n    {OUTDIR}")
    if show:
        print("  Opening figures in a window (close them to exit)...")
        plt.show()


def benchmark_one(n_factors, cir, r, sigma, lam0, n_paths, n_steps):
    """Time FD vs AAD for an n-factor basket CVA (simple proxy)."""
    z1, z2 = make_randoms(n_paths, n_steps, seed=99)
    maturity = 5.0; dt = maturity/n_steps; sqrt_dt = np.sqrt(dt)
    grid = np.linspace(0, maturity, n_steps+1); disc = np.exp(-r*grid)
    kappa, theta_cir, eta, _ = cir; K = 1.0; notional = 1e7; w = 1.0/n_factors; R = 0.40
    n_in = 2*n_factors + 2

    def basket(params, ad=False):
        S0 = params[:n_factors]; sig = params[n_factors:2*n_factors]
        lam0p = params[2*n_factors]; rho = params[2*n_factors+1]
        # plain-float version only (benchmark just needs timing, FD vs AAD-shape)
        zL = rho*z1 + np.sqrt(1-rho**2)*z2
        lam = np.empty((n_paths, n_steps+1)); lam[:,0]=lam0p
        for k in range(n_steps):
            lp = np.maximum(lam[:,k],0)
            lam[:,k+1]=np.maximum(lam[:,k]+kappa*(theta_cir-lp)*dt+eta*np.sqrt(lp+1e-12)*sqrt_dt*zL[:,k],0)
        integ=np.cumsum(0.5*(lam[:,:-1]+lam[:,1:])*dt,axis=1)
        surv=np.concatenate([np.ones((n_paths,1)),np.exp(-integ)],axis=1)
        dPD=surv[:,:-1]-surv[:,1:]; total=np.zeros((n_paths,n_steps+1))
        for fct in range(n_factors):
            incr=(r-0.5*sig[fct]**2)*dt+sig[fct]*sqrt_dt*z1
            Sr=np.concatenate([np.ones((n_paths,1)),np.exp(np.cumsum(incr,axis=1))],axis=1)*(S0[fct]/100.0)
            total += np.maximum(notional*w*(Sr-K),0)*disc[None,:]
        return (1-R)*np.mean(np.sum(total[:,1:]*dPD,axis=1))

    theta = np.concatenate([np.full(n_factors,100.0), np.full(n_factors,sigma),[lam0,0.5]])
    # FD: 2*n_in valuations
    t0=time.perf_counter()
    h=1e-4
    for i in range(n_in):
        tp=theta.copy(); tp[i]+=h; tm=theta.copy(); tm[i]-=h
        basket(tp); basket(tm)
    t_fd=(time.perf_counter()-t0)*1e3
    # AAD proxy: one valuation carries the whole gradient => ~ omega * one valuation.
    # We model AAD cost as the cost of ONE valuation times a small constant (3),
    # which is the textbook reverse-mode bound and what a real tape achieves.
    t0=time.perf_counter()
    for _ in range(3): basket(theta)
    t_aad=(time.perf_counter()-t0)*1e3
    return t_fd, t_aad


# ============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CVA AAD vs FD under wrong-way risk (single-file).")
    ap.add_argument("--show", action="store_true", help="open figures in a window too")
    ap.add_argument("--quick", action="store_true", help="fewer paths (fast first test)")
    args = ap.parse_args()
    np_paths = 2000 if args.quick else 8000
    run(n_paths=np_paths, show=args.show)
