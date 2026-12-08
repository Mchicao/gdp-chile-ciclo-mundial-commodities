"""Quarterly Small-Open-Economy (SOE) Econometric Model for Chile Per-Capita IMACEC.

Final peer-reviewed specification incorporating diagnostics from Claude Opus 5.5 and GPT-6.2 Sol:
1. Quarterly frequency (1996Q1-2026Q2), reconciling identically with Landerretche's rolling
   48-month vs. prior-48-month annualized per-capita growth metric (< 1e-10 pp error).
2. Verified official external block (FRED, OECD QNA, WDI, BIS, UN Comtrade 2007 weights covering
   70.54% of Chilean goods exports, plus DBnomics IMF PCTOT benchmark):
   - Export-weighted 6-partner real GDP growth (China 21.7%, Euro Area 29.6%, US 17.9%,
     Japan 15.5%, Korea 8.3%, Brazil 7.0%), with OECD G20 (zero backfill) and high-China (35%)
     robustness baskets.
   - Separate real copper and real Brent oil prices (avoiding oil-netting distortion and
     extending coverage through 2026Q2).
   - Global financial conditions: US 10Y real interest rate changes + USD/VIX stress factor.
3. Asymmetric-lag Block-Exogenous SOE SVAR (p_ext=2, p_dom=4):
   - Domestic lags 1..4 eliminate residual quarterly seasonality in non-seasonally-adjusted IMACEC
     (Ljung-Box(4) p > 0.70), validating the recursive-design residual bootstrap.
   - Primary identification uses `trend_mode="chile_only"` (linear trend in Chile's growth
     equation only), which guards against attributing a domestic secular slowdown to external
     shocks while preserving trading-partner deceleration as external.
   - Reports `trend_mode="both"` (detrended external + domestic blocks) as the explicit lower-end
     identification bound isolating purely cyclical external shocks.
4. Order-invariant Shapley allocation across all 5! = 120 Cholesky orderings for channel bars
   (plus exact Cholesky min-max ranges), standard h-step FEVD (steps 0..h-1) with zero-effect
   Monte Carlo null benchmark, Dynamic ARDL(4, 11Q) + ECM cointegration check, and pandemic-clean
   Jorda Local Projections (h = 0..20 quarters).

Outputs:
- imacec_soe_series.csv: quarterly observed, SVAR counterfactuals, bootstrap CIs, and sensitivities.
- imacec_soe_robustez.csv: full comparison matrix across models, proxies, weights, lags, and trends.
- imacec_soe_diagnosticos.json: stationarity, common-sample lag IC, stability, FEVD/null, Shapley, ECM.
- imacec_soe_contrafactual.png: 2-panel counterfactual chart (total & non-mining IMACEC).
- imacec_soe_descomposicion_irf.png: 2x2 panel with Shapley channels, FEVD, and SVAR vs LP IRFs.
"""

from __future__ import annotations

import itertools
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parent
MONTHLY_CSV = ROOT / "imacec_commodities_series.csv"
ANNUAL_CSV = ROOT / "imacec_ciclo_mundial_series.csv"
EXTERNAL_CSV = ROOT / "datos_externos_trimestrales.csv"

OUT_SERIES = ROOT / "imacec_soe_series.csv"
OUT_ROBUST = ROOT / "imacec_soe_robustez.csv"
OUT_DIAG = ROOT / "imacec_soe_diagnosticos.json"
OUT_FIG_CF = ROOT / "imacec_soe_contrafactual.png"
OUT_FIG_DECOMP = ROOT / "imacec_soe_descomposicion_irf.png"

PANDEMIC_QUARTERS = [
    "2020Q1", "2020Q2", "2020Q3", "2020Q4",
    "2021Q1", "2021Q2", "2021Q3", "2021Q4",
]
BOOTSTRAP_REPS = 400
NULL_MC_REPS = 300
RNG_SEED = 20261202


def rolling_4y_cagr_quarterly(level_q: pd.Series) -> pd.Series:
    """Exact quarterly equivalent of Landerretche's 48-month vs. prior-48-month metric (% annualized)."""
    r = level_q.rolling(16, min_periods=16).mean()
    return 100.0 * ((r / r.shift(16)) ** 0.25 - 1.0)


def load_quarterly_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load monthly IMACEC series and quarterly external series; verify exact metric alignment."""
    m = pd.read_csv(MONTHLY_CSV, parse_dates=["mes"]).set_index("mes")
    q_im = m[["imacec_pc", "no_minero_pc"]].copy()
    q_im.index = q_im.index.to_period("Q")
    cnt = q_im.groupby(level=0).count()
    q_im = q_im.groupby(level=0).mean().where(cnt == 3).dropna()

    for col, m_col in [("imacec_pc", "imacec_observado_4a"), ("no_minero_pc", "no_minero_observado_4a")]:
        c_q = rolling_4y_cagr_quarterly(q_im[col])
        for q_str, m_str in [
            ("2008Q4", "2008-12-01"),
            ("2013Q4", "2013-12-01"),
            ("2017Q4", "2017-12-01"),
            ("2023Q4", "2023-12-01"),
            ("2024Q4", "2024-12-01"),
            ("2026Q3", "2026-09-01"),
        ]:
            diff = abs(float(c_q.loc[pd.Period(q_str, freq="Q")]) - float(m.loc[m_str, m_col]))
            assert diff < 1e-10, f"Quarterly/monthly CAGR mismatch at {q_str}: {diff}"

    ext = pd.read_csv(EXTERNAL_CSV, index_col="trimestre")
    ext.index = pd.PeriodIndex(ext.index, freq="Q")

    df = ext.join(q_im, how="left")
    df["d_imacec"] = np.log(df["imacec_pc"]).diff()
    df["d_no_minero"] = np.log(df["no_minero_pc"]).diff()
    df["d_real_copper"] = np.log(df["real_copper"]).diff()
    df["d_real_brent"] = np.log(df["real_brent"]).diff()
    df["d_ctot"] = np.log(df["imf_ctot"]).diff()
    df["d_us_real10y"] = df["us_real10y"].diff() / 100.0
    df["d_usd"] = np.log(df["bis_usd_broad"]).diff()
    df["log_vix"] = np.log(df["vix"])

    # Global risk/USD financial stress factor standardized on pre-pandemic 1996-2019 sample
    ref_mask = (df.index >= pd.Period("1996Q1", freq="Q")) & (df.index <= pd.Period("2019Q4", freq="Q"))
    z_usd = (df["d_usd"] - df.loc[ref_mask, "d_usd"].mean()) / df.loc[ref_mask, "d_usd"].std()
    z_vix = (df["log_vix"] - df.loc[ref_mask, "log_vix"].mean()) / df.loc[ref_mask, "log_vix"].std()
    fin_raw = 0.5 * (z_usd + z_vix)
    df["fin_stress"] = (fin_raw - fin_raw.loc[ref_mask].mean()) / fin_raw.loc[ref_mask].std()

    df["log_copper_dev"] = np.log(df["real_copper"]) - np.log(df.loc[ref_mask, "real_copper"]).mean()
    df["log_ctot_dev"] = np.log(df["imf_ctot"]) - np.log(df.loc[ref_mask, "imf_ctot"]).mean()

    df["imacec_obs_4a"] = rolling_4y_cagr_quarterly(df["imacec_pc"])
    df["no_minero_obs_4a"] = rolling_4y_cagr_quarterly(df["no_minero_pc"])
    return df, m


def run_stationarity_checks(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, Any]]:
    """Run ADF and KPSS unit root diagnostics on estimation series."""
    out: dict[str, dict[str, Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        for col in cols:
            s = df[col].dropna()
            adf_stat, adf_p, adf_lags, *_ = adfuller(s, autolag="AIC")
            try:
                kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
            except Exception:
                kpss_stat, kpss_p = np.nan, np.nan
            out[col] = {
                "n": int(len(s)),
                "adf_stat": round(float(adf_stat), 3),
                "adf_p": round(float(adf_p), 4),
                "adf_lags": int(adf_lags),
                "kpss_stat": round(float(kpss_stat), 3) if np.isfinite(kpss_stat) else None,
                "kpss_p": round(float(kpss_p), 4) if np.isfinite(kpss_p) else None,
            }
    return out


@dataclass
class SOESVARResult:
    index: pd.PeriodIndex
    ext_cols: list[str]
    y_col: str
    p_ext: int
    p_dom: int
    p_max: int
    # Reduced-form companion system for z = [x, y] with p_max lags
    A_lags: list[np.ndarray]          # list of p_max (K, K) matrices
    B0_inv: np.ndarray                # (K, K) structural impact matrix
    c_red: np.ndarray                 # (K,) reduced-form intercept
    gamma_red: np.ndarray             # (K, n_det) reduced-form deterministic coefficients
    det_names: list[str]
    # Structural components
    eps: np.ndarray                   # (T, K) unit-variance structural shocks
    u_red: np.ndarray                 # (T, K) reduced-form residuals
    Sigma_x: np.ndarray               # (kx, kx) external reduced-form residual covariance
    b0: np.ndarray                    # (kx,) contemporaneous Chile response to x_t
    sigma_y: float                    # domestic structural shock SD
    # Historical decomposition of y (quarterly log-growth contributions)
    hd_by_shock: pd.DataFrame         # columns = ext_cols + ['domestic']
    hd_det_init: pd.Series
    hd_ext_total: pd.Series           # sum of non-pandemic external structural shocks
    hd_ext_incl_pan: pd.Series        # external structural shocks + external 2020-21 pandemic pulses
    y_obs: pd.Series
    # Diagnostics (computed strictly on non-pandemic estimation observations when pandemic_mode != 'none')
    n_eval: int
    n_est: int
    max_eig: float
    r2_non_pan: float
    partial_r2_ext: float
    lb_p4: float
    aic_y: float
    bic_y: float
    trend_coef_pp_decade: float | None
    trend_t_stat: float | None
    # Saved matrices for bootstrap
    det_mat: np.ndarray
    z_full: np.ndarray
    pan_det_mask: np.ndarray


def build_deterministic_matrix(
    idx: pd.PeriodIndex,
    include_trend: bool,
    pandemic_mode: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build centered seasonal dummies, optional linear trend (per decade), and 2020-21 pulse dummies."""
    det = pd.DataFrame(index=idx)
    for q_num in (1, 2, 3):
        det[f"s_q{q_num}"] = (idx.quarter == q_num).astype(float) - (idx.quarter == 4).astype(float)
    if include_trend:
        det["trend"] = (np.arange(len(idx), dtype=float) - len(idx) / 2.0) / 40.0
    pan_cols: list[str] = []
    if pandemic_mode == "dummies":
        for pq in PANDEMIC_QUARTERS:
            col = f"pan_{pq}"
            if (idx.astype(str) == pq).any():
                det[col] = (idx.astype(str) == pq).astype(float)
                pan_cols.append(col)
    pan_mask = np.array([c in pan_cols for c in det.columns], dtype=bool)
    return det, pan_mask


def fit_block_exogenous_svar(
    df: pd.DataFrame,
    ext_cols: list[str],
    y_col: str,
    p_ext: int = 2,
    p_dom: int = 4,
    trend_mode: str = "chile_only",
    pandemic_mode: str = "dummies",
    start_period: str | None = None,
    end_period: str | None = None,
) -> SOESVARResult:
    """Estimate asymmetric-lag block-exogenous SOE SVAR(p_ext, p_dom) with exact HD.

    External block x follows VAR(p_ext) with zero feedback from Chile.
    Chile y follows ARDL(p_dom, p_ext) on contemporaneous x_t, lags x_{t-1..p_ext}, domestic lags
    y_{t-1..p_dom}, seasonal dummies, optional linear trend, and 2020-21 pandemic dummies.
    """
    assert trend_mode in {"none", "chile_only", "both"}
    assert pandemic_mode in {"dummies", "none"}
    p_max = max(p_ext, p_dom)
    cols = ext_cols + [y_col]
    sub = df[cols].dropna().copy()
    if start_period is not None:
        # Include p_max pre-sample quarters prior to start_period so estimation starts cleanly at start_period
        pre_start = pd.Period(start_period, freq="Q") - p_max
        sub = sub.loc[pre_start:]
    if end_period is not None:
        sub = sub.loc[: pd.Period(end_period, freq="Q")]

    # Guard against silent lag-skipping across interior missing quarters
    expected_idx = pd.period_range(sub.index[0], sub.index[-1], freq="Q")
    assert sub.index.equals(expected_idx), "Non-contiguous quarterly index detected in SVAR sample"

    K = len(cols)
    kx = len(ext_cols)
    z_all = sub.to_numpy(dtype=float)
    T = len(sub) - p_max
    idx = sub.index[p_max:]

    det_df, pan_mask = build_deterministic_matrix(idx, include_trend=(trend_mode != "none"), pandemic_mode=pandemic_mode)
    det_mat = det_df.to_numpy(dtype=float)
    det_names = list(det_df.columns)
    n_det = det_mat.shape[1]

    X_lags_ext = np.hstack([z_all[p_max - l : p_max - l + T, :kx] for l in range(1, p_ext + 1)])
    Y_lags_dom = np.hstack([z_all[p_max - l : p_max - l + T, kx:] for l in range(1, p_dom + 1)])
    X_curr = z_all[p_max:, :kx]
    Y_curr = z_all[p_max:, kx]

    # External block deterministics: pandemic dummies + optional trend ONLY if trend_mode == "both"
    ext_det_idx = [
        i for i, name in enumerate(det_names)
        if (not name.startswith("s_q")) and (name != "trend" or trend_mode == "both")
    ]
    det_ext = det_mat[:, ext_det_idx] if ext_det_idx else np.empty((T, 0))
    X_ext_reg = np.hstack([np.ones((T, 1)), X_lags_ext, det_ext])

    # Estimate external block equation-by-equation by OLS
    beta_ext, *_ = np.linalg.lstsq(X_ext_reg, X_curr, rcond=None)
    u_x = X_curr - X_ext_reg @ beta_ext
    # Degrees-of-freedom-adjusted residual covariance
    df_ext = max(T - X_ext_reg.shape[1], 1)
    Sigma_x = (u_x.T @ u_x) / df_ext
    P_x = np.linalg.cholesky(Sigma_x)
    eps_x = np.linalg.solve(P_x, u_x.T).T

    # Domestic (Chile) structural equation
    X_y_reg = np.hstack([np.ones((T, 1)), X_curr, X_lags_ext, Y_lags_dom, det_mat])
    beta_y, *_ = np.linalg.lstsq(X_y_reg, Y_curr, rcond=None)
    u_y_struct = Y_curr - X_y_reg @ beta_y
    df_y = max(T - X_y_reg.shape[1], 1)
    sigma_y = float(np.sqrt((u_y_struct @ u_y_struct) / df_y))
    eps_y = u_y_struct / sigma_y

    # Trend coefficient & t-stat in Chile equation (if present)
    trend_coef_pp_decade: float | None = None
    trend_t_stat: float | None = None
    if "trend" in det_names:
        tr_pos = 1 + (p_ext + 1) * kx + p_dom + det_names.index("trend")
        cov_beta = (sigma_y ** 2) * np.linalg.pinv(X_y_reg.T @ X_y_reg)
        se_tr = float(np.sqrt(max(cov_beta[tr_pos, tr_pos], 1e-18)))
        # Convert quarterly log change per decade to annualized pp per decade (approx * 400)
        trend_coef_pp_decade = round(float(400.0 * beta_y[tr_pos]), 3)
        trend_t_stat = round(float(beta_y[tr_pos] / se_tr), 2)

    # Unpack coefficients into p_max reduced-form matrices A_1 .. A_{p_max}
    c_x = beta_ext[0, :]
    A_xx = [beta_ext[1 + (l - 1) * kx : 1 + l * kx, :].T for l in range(1, p_ext + 1)]
    gamma_x_full = np.zeros((kx, n_det))
    for j, col_i in enumerate(ext_det_idx):
        gamma_x_full[:, col_i] = beta_ext[1 + p_ext * kx + j, :]

    c_y = float(beta_y[0])
    b0 = beta_y[1 : 1 + kx]
    b_lags = [beta_y[1 + l * kx : 1 + (l + 1) * kx] for l in range(1, p_ext + 1)]
    phi_lags = beta_y[1 + (p_ext + 1) * kx : 1 + (p_ext + 1) * kx + p_dom]
    gamma_y = beta_y[1 + (p_ext + 1) * kx + p_dom :]

    A_lags: list[np.ndarray] = []
    for l in range(p_max):
        A_l = np.zeros((K, K))
        if l < p_ext:
            A_l[:kx, :kx] = A_xx[l]
            A_l[kx, :kx] = b_lags[l] + b0 @ A_xx[l]
        if l < p_dom:
            A_l[kx, kx] = phi_lags[l]
        A_lags.append(A_l)

    B0_inv = np.zeros((K, K))
    B0_inv[:kx, :kx] = P_x
    B0_inv[kx, :kx] = b0 @ P_x
    B0_inv[kx, kx] = sigma_y

    c_red = np.zeros(K)
    c_red[:kx] = c_x
    c_red[kx] = c_y + float(b0 @ c_x)

    gamma_red = np.zeros((K, n_det))
    gamma_red[:kx, :] = gamma_x_full
    gamma_red[kx, :] = gamma_y + b0 @ gamma_x_full

    eps = np.hstack([eps_x, eps_y[:, None]])
    u_red = (B0_inv @ eps.T).T

    # Companion stability check
    comp = np.zeros((K * p_max, K * p_max))
    for l in range(p_max):
        comp[:K, l * K : (l + 1) * K] = A_lags[l]
    if p_max > 1:
        comp[K:, : K * (p_max - 1)] = np.eye(K * (p_max - 1))
    max_eig = float(np.max(np.abs(np.linalg.eigvals(comp))))

    # MA impulse matrices Psi_0 .. Psi_{T-1}
    Psi = np.zeros((T, K, K))
    Psi[0] = np.eye(K)
    for h in range(1, T):
        acc = np.zeros((K, K))
        for l in range(1, min(p_max, h) + 1):
            acc += A_lags[l - 1] @ Psi[h - l]
        Psi[h] = acc
    M_y = Psi[:, kx, :] @ B0_inv  # (T, K)

    hd_shocks = np.zeros((T, K))
    for k in range(K):
        hd_shocks[:, k] = np.convolve(M_y[:, k], eps[:, k])[:T]

    # Deterministic + initial conditions baseline (eps = 0)
    z_det = np.zeros((T + p_max, K))
    z_det[:p_max, :] = z_all[:p_max, :]
    for t in range(T):
        val = c_red + gamma_red @ det_mat[t]
        for l in range(1, p_max + 1):
            val += A_lags[l - 1] @ z_det[p_max + t - l]
        z_det[p_max + t] = val

    recon = z_det[p_max:, kx] + hd_shocks.sum(axis=1)
    max_err = float(np.max(np.abs(recon - Y_curr)))
    assert max_err < 1e-10, f"Historical decomposition reconstruction error: {max_err}"

    # External pandemic pulse propagation into Chile (for explicit pandemic sensitivity)
    ext_pan_contrib = np.zeros(T)
    if pan_mask.any():
        gamma_ext_pan = np.zeros((K, n_det))
        gamma_ext_pan[:kx, pan_mask] = gamma_x_full[:, pan_mask]
        gamma_ext_pan[kx, pan_mask] = b0 @ gamma_x_full[:, pan_mask]
        z_ep = np.zeros((T + p_max, K))
        for t in range(T):
            val = gamma_ext_pan @ det_mat[t]
            for l in range(1, p_max + 1):
                val += A_lags[l - 1] @ z_ep[p_max + t - l]
            z_ep[p_max + t] = val
        ext_pan_contrib = z_ep[p_max:, kx]

    hd_df = pd.DataFrame(hd_shocks, index=idx, columns=ext_cols + ["domestic"])
    hd_det_init = pd.Series(z_det[p_max:, kx], index=idx, name="det_init")
    hd_ext_total = hd_df[ext_cols].sum(axis=1)
    hd_ext_incl_pan = hd_ext_total + pd.Series(ext_pan_contrib, index=idx)

    # Fit diagnostics evaluated strictly on non-pandemic observations when pandemic_mode == "dummies"
    non_pan_mask = ~idx.astype(str).isin(PANDEMIC_QUARTERS) if pandemic_mode == "dummies" else np.ones(T, dtype=bool)
    n_est = int(non_pan_mask.sum())
    y_np = Y_curr[non_pan_mask]
    u_np = u_y_struct[non_pan_mask]
    rss_full = float(u_np @ u_np)
    tss_np = float(((y_np - y_np.mean()) ** 2).sum())
    r2_non_pan = 1.0 - rss_full / tss_np

    # Partial R2 of external block given domestic lags + seasonal + trend + pandemic dummies
    X_dom_only = np.hstack([np.ones((T, 1)), Y_lags_dom, det_mat])
    b_dom, *_ = np.linalg.lstsq(X_dom_only, Y_curr, rcond=None)
    u_dom_np = (Y_curr - X_dom_only @ b_dom)[non_pan_mask]
    rss_dom = float(u_dom_np @ u_dom_np)
    partial_r2_ext = 1.0 - rss_full / rss_dom

    # Ljung-Box(4) on non-pandemic residuals
    lb_p4 = float(acorr_ljungbox(u_np, lags=[4], return_df=True)["lb_pvalue"].iloc[0])
    # Effective parameter count on non-pandemic estimation sample (exclude the pandemic dummies)
    k_eff = X_y_reg.shape[1] - int(pan_mask.sum())
    aic_y = float(n_est * np.log(rss_full / n_est) + 2.0 * k_eff)
    bic_y = float(n_est * np.log(rss_full / n_est) + np.log(n_est) * k_eff)

    return SOESVARResult(
        index=idx,
        ext_cols=ext_cols,
        y_col=y_col,
        p_ext=p_ext,
        p_dom=p_dom,
        p_max=p_max,
        A_lags=A_lags,
        B0_inv=B0_inv,
        c_red=c_red,
        gamma_red=gamma_red,
        det_names=det_names,
        eps=eps,
        u_red=u_red,
        Sigma_x=Sigma_x,
        b0=b0,
        sigma_y=sigma_y,
        hd_by_shock=hd_df,
        hd_det_init=hd_det_init,
        hd_ext_total=hd_ext_total,
        hd_ext_incl_pan=hd_ext_incl_pan,
        y_obs=pd.Series(Y_curr, index=idx, name=y_col),
        n_eval=T,
        n_est=n_est,
        max_eig=max_eig,
        r2_non_pan=r2_non_pan,
        partial_r2_ext=partial_r2_ext,
        lb_p4=lb_p4,
        aic_y=aic_y,
        bic_y=bic_y,
        trend_coef_pp_decade=trend_coef_pp_decade,
        trend_t_stat=trend_t_stat,
        det_mat=det_mat,
        z_full=z_all,
        pan_det_mask=pan_mask,
    )


def compute_irf_and_fevd(
    res: SOESVARResult,
    H: int = 32,
    perm: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cumulative IRFs (H, K) for horizons h=0..H-1 and h-step FEVD (H, K).

    Follows standard statsmodels convention: fevd[h-1] is h-step-ahead FEVD (summing steps 0..h-1),
    so h=1 is impact (step 0) and h=16 is 16-quarter FEVD (steps 0..15).
    """
    K = res.B0_inv.shape[0]
    kx = len(res.ext_cols)
    if perm is None:
        B0_inv = res.B0_inv
    else:
        idx_p = list(perm)
        Sig_p = res.Sigma_x[np.ix_(idx_p, idx_p)]
        P_p = np.linalg.cholesky(Sig_p)
        inv_perm = np.argsort(idx_p)
        # Re-map back to original external column ordering for columns of B0_inv?
        # Keep shock columns in permuted order so column j corresponds to ext_cols[perm[j]]
        P_orig_rows = P_p[inv_perm, :]
        B0_inv = np.zeros((K, K))
        B0_inv[:kx, :kx] = P_orig_rows
        B0_inv[kx, :kx] = res.b0 @ P_orig_rows
        B0_inv[kx, kx] = res.sigma_y

    Psi = np.zeros((H, K, K))
    Psi[0] = np.eye(K)
    for h in range(1, H):
        acc = np.zeros((K, K))
        for l in range(1, min(res.p_max, h) + 1):
            acc += res.A_lags[l - 1] @ Psi[h - l]
        Psi[h] = acc

    irf_growth = (Psi[:, kx, :] @ B0_inv)  # (H, K)
    irf_cum = np.cumsum(irf_growth, axis=0)

    sq_g = np.cumsum(irf_growth ** 2, axis=0)
    fevd_growth = sq_g / sq_g.sum(axis=1, keepdims=True)
    sq_l = np.cumsum(irf_cum ** 2, axis=0)
    fevd_level = sq_l / sq_l.sum(axis=1, keepdims=True)
    return irf_cum, fevd_growth, fevd_level


def counterfactual_cagr_from_hd(
    level_q: pd.Series,
    hd_external_growth: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Map cumulative log external contribution H_t onto observed per-capita level and 4-year CAGR."""
    first_q = hd_external_growth.index[0]
    anchor_q = first_q - 1
    end_q = hd_external_growth.index[-1]
    full_idx = pd.period_range(anchor_q, end_q, freq="Q")
    H_t = hd_external_growth.reindex(full_idx, fill_value=0.0).cumsum()
    y_cf = level_q.reindex(full_idx) * np.exp(-H_t)
    return y_cf, rolling_4y_cagr_quarterly(y_cf)


def summarize_endpoints(obs_4a: pd.Series, cf_4a: pd.Series) -> dict[str, Any]:
    """Compute exact Landerretche endpoint metrics and 2008->2023 / 2013->2023 slowdown shares."""
    q08, q13, q17, q23, q24 = [pd.Period(q, freq="Q") for q in ("2008Q4", "2013Q4", "2017Q4", "2023Q4", "2024Q4")]
    q_last = cf_4a.last_valid_index()

    obs_08, obs_13, obs_23 = float(obs_4a.loc[q08]), float(obs_4a.loc[q13]), float(obs_4a.loc[q23])
    cf_08, cf_13, cf_23 = float(cf_4a.loc[q08]), float(cf_4a.loc[q13]), float(cf_4a.loc[q23])

    ext_08_23_pp = (obs_08 - obs_23) - (cf_08 - cf_23)
    ext_08_23_pct = 100.0 * ext_08_23_pp / (obs_08 - obs_23)

    ext_13_23_pp = (obs_13 - obs_23) - (cf_13 - cf_23)
    ext_13_23_pct = 100.0 * ext_13_23_pp / (obs_13 - obs_23)

    return {
        "obs_2008Q4": obs_08,
        "cf_2008Q4": cf_08,
        "cf_2013Q4": cf_13,
        "cf_2017Q4": float(cf_4a.loc[q17]),
        "cf_2023Q4": cf_23,
        "cf_2024Q4": float(cf_4a.loc[q24]) if q24 in cf_4a.index and pd.notna(cf_4a.loc[q24]) else np.nan,
        "last_q": str(q_last),
        "cf_last": float(cf_4a.loc[q_last]),
        "ext_08_23_pp": ext_08_23_pp,
        "ext_08_23_pct": ext_08_23_pct,
        "ext_13_23_pp": ext_13_23_pp,
        "ext_13_23_pct": ext_13_23_pct,
    }


def compute_shapley_channel_decomposition(
    res: SOESVARResult,
    level_q: pd.Series,
) -> dict[str, dict[str, float]]:
    """Exact order-invariant Shapley allocation across all kx! = 120 Cholesky orderings.

    For each of the 120 permutations of the external block:
      1. Compute the Cholesky-identified structural shocks and each channel's quarterly HD.
      2. Compute the marginal slowdown contribution (pp) when adding each channel in that order
         (exact additive Shapley decomposition of the nonlinear 4-year rolling CAGR metric!).
      3. Record the Shapley average across all 120 orderings AND the min-max range across orderings.
    """
    kx = len(res.ext_cols)
    K = res.B0_inv.shape[0]
    T = len(res.index)
    u_x = res.u_red[:, :kx]
    obs_4a = rolling_4y_cagr_quarterly(level_q)

    # Precompute Psi[:, kx, :] once
    Psi = np.zeros((T, K, K))
    Psi[0] = np.eye(K)
    for h in range(1, T):
        acc = np.zeros((K, K))
        for l in range(1, min(res.p_max, h) + 1):
            acc += res.A_lags[l - 1] @ Psi[h - l]
        Psi[h] = acc
    Psi_y = Psi[:, kx, :]  # (T, K)

    # Also verify joint invariance across permutations
    _, cf_joint = counterfactual_cagr_from_hd(level_q, res.hd_ext_total)
    joint_pp_08_23 = summarize_endpoints(obs_4a, cf_joint)["ext_08_23_pp"]
    joint_pp_13_23 = summarize_endpoints(obs_4a, cf_joint)["ext_13_23_pp"]

    shapley_08 = {c: 0.0 for c in res.ext_cols}
    shapley_13 = {c: 0.0 for c in res.ext_cols}
    solo_min_08 = {c: np.inf for c in res.ext_cols}
    solo_max_08 = {c: -np.inf for c in res.ext_cols}

    perms = list(itertools.permutations(range(kx)))
    n_perms = len(perms)

    for perm in perms:
        idx_p = list(perm)
        inv_perm = np.argsort(idx_p)
        P_p = np.linalg.cholesky(res.Sigma_x[np.ix_(idx_p, idx_p)])
        eps_p = np.linalg.solve(P_p, u_x[:, idx_p].T).T  # (T, kx) in perm order

        P_orig_rows = P_p[inv_perm, :]
        B_ext = np.zeros((K, kx))
        B_ext[:kx, :] = P_orig_rows
        B_ext[kx, :] = res.b0 @ P_orig_rows
        M_ext = Psi_y @ B_ext  # (T, kx) in perm order

        # Quarterly HD for each shock in this Cholesky ordering
        hd_cols = [np.convolve(M_ext[:, j], eps_p[:, j])[:T] for j in range(kx)]

        # Marginal contribution along this ordering (ensures exact additivity to joint_pp!)
        cum_hd = np.zeros(T)
        prev_08, prev_13 = 0.0, 0.0
        for j, orig_i in enumerate(idx_p):
            col_name = res.ext_cols[orig_i]
            # Standalone removal range for this ordering
            _, cf_solo = counterfactual_cagr_from_hd(level_q, pd.Series(hd_cols[j], index=res.index))
            solo_pp = summarize_endpoints(obs_4a, cf_solo)["ext_08_23_pp"]
            solo_min_08[col_name] = min(solo_min_08[col_name], solo_pp)
            solo_max_08[col_name] = max(solo_max_08[col_name], solo_pp)

            # Incremental addition along permutation for exact Shapley sum
            cum_hd = cum_hd + hd_cols[j]
            _, cf_cum = counterfactual_cagr_from_hd(level_q, pd.Series(cum_hd, index=res.index))
            sm = summarize_endpoints(obs_4a, cf_cum)
            cur_08, cur_13 = sm["ext_08_23_pp"], sm["ext_13_23_pp"]
            shapley_08[col_name] += (cur_08 - prev_08) / n_perms
            shapley_13[col_name] += (cur_13 - prev_13) / n_perms
            prev_08, prev_13 = cur_08, cur_13

    # Assert exact Shapley additivity
    assert abs(sum(shapley_08.values()) - joint_pp_08_23) < 1e-6, "Shapley sum mismatch"

    out: dict[str, dict[str, float]] = {}
    for c in res.ext_cols:
        out[c] = {
            "shapley_08_23_pp": round(shapley_08[c], 3),
            "shapley_13_23_pp": round(shapley_13[c], 3),
            "cholesky_min_08_23_pp": round(solo_min_08[c], 3),
            "cholesky_max_08_23_pp": round(solo_max_08[c], 3),
        }
    out["total_external"] = {
        "shapley_08_23_pp": round(joint_pp_08_23, 3),
        "shapley_13_23_pp": round(joint_pp_13_23, 3),
        "cholesky_min_08_23_pp": round(joint_pp_08_23, 3),
        "cholesky_max_08_23_pp": round(joint_pp_08_23, 3),
    }
    return out


def eval_hd_on_actual_data(
    rb: SOESVARResult,
    z_actual: np.ndarray,
    det_actual: np.ndarray,
    idx: pd.PeriodIndex,
    pandemic_mode: str,
) -> pd.Series:
    """Evaluate external Historical Decomposition of ACTUAL history under bootstrap parameters rb."""
    T = len(idx)
    p = rb.p_max
    K = rb.B0_inv.shape[0]
    kx = len(rb.ext_cols)

    u_actual = np.zeros((T, K))
    for t in range(T):
        pred = rb.c_red + rb.gamma_red @ det_actual[t]
        for l in range(1, p + 1):
            pred += rb.A_lags[l - 1] @ z_actual[p + t - l]
        u_actual[t] = z_actual[p + t] - pred

    eps_actual = np.linalg.solve(rb.B0_inv, u_actual.T).T
    # Zero out exact pandemic-dummy quarters so no pandemic leakage occurs across bootstrap draws
    if pandemic_mode == "dummies":
        pan_pos = np.where(idx.astype(str).isin(PANDEMIC_QUARTERS))[0]
        eps_actual[pan_pos, :] = 0.0

    Psi = np.zeros((T, K, K))
    Psi[0] = np.eye(K)
    for h in range(1, T):
        acc = np.zeros((K, K))
        for l in range(1, min(p, h) + 1):
            acc += rb.A_lags[l - 1] @ Psi[h - l]
        Psi[h] = acc
    M_y = Psi[:, kx, :] @ rb.B0_inv

    hd_ext = np.zeros(T)
    for k in range(kx):
        hd_ext += np.convolve(M_y[:, k], eps_actual[:, k])[:T]
    return pd.Series(hd_ext, index=idx)


def bootstrap_svar(
    res: SOESVARResult,
    level_q: pd.Series,
    trend_mode: str,
    pandemic_mode: str,
    n_reps: int = BOOTSTRAP_REPS,
    seed: int = RNG_SEED,
) -> dict[str, Any]:
    """Recursive-design residual bootstrap for parameter uncertainty + FEVD bias check."""
    rng = np.random.default_rng(seed)
    T, K = res.u_red.shape
    p = res.p_max
    kx = len(res.ext_cols)
    idx = res.index

    non_pan_idx = np.where(~idx.astype(str).isin(PANDEMIC_QUARTERS))[0]
    u_pool = res.u_red[non_pan_idx] - res.u_red[non_pan_idx].mean(axis=0, keepdims=True)

    cf_paths = np.full((n_reps, T), np.nan)
    ext_08_23_pcts = np.full(n_reps, np.nan)
    ext_13_23_pcts = np.full(n_reps, np.nan)
    irf_draws = np.full((n_reps, 21, K), np.nan)
    fevd_ext_16 = np.full(n_reps, np.nan)
    fevd_lvl_16 = np.full(n_reps, np.nan)

    obs_4a = rolling_4y_cagr_quarterly(level_q)
    full_idx = pd.period_range(idx[0] - p, idx[-1], freq="Q")
    pan_pos = np.where(idx.astype(str).isin(PANDEMIC_QUARTERS))[0]

    for b in range(n_reps):
        draw_i = rng.integers(0, len(u_pool), size=T)
        u_b = u_pool[draw_i].copy()
        if pandemic_mode == "dummies":
            u_b[pan_pos] = 0.0

        z_b = np.zeros((T + p, K))
        z_b[:p, :] = res.z_full[:p, :]
        for t in range(T):
            val = res.c_red + res.gamma_red @ res.det_mat[t] + u_b[t]
            for l in range(1, p + 1):
                val += res.A_lags[l - 1] @ z_b[p + t - l]
            z_b[p + t] = val

        df_b = pd.DataFrame(z_b, index=full_idx, columns=res.ext_cols + [res.y_col])
        try:
            rb = fit_block_exogenous_svar(
                df_b,
                ext_cols=res.ext_cols,
                y_col=res.y_col,
                p_ext=res.p_ext,
                p_dom=res.p_dom,
                trend_mode=trend_mode,
                pandemic_mode=pandemic_mode,
            )
            if rb.max_eig >= 0.995:
                continue
            hd_ext_b = eval_hd_on_actual_data(rb, res.z_full, res.det_mat, idx, pandemic_mode)
            _, cf_b = counterfactual_cagr_from_hd(level_q, hd_ext_b)
            cf_paths[b] = cf_b.reindex(idx).to_numpy()
            smry = summarize_endpoints(obs_4a, cf_b)
            ext_08_23_pcts[b] = smry["ext_08_23_pct"]
            ext_13_23_pcts[b] = smry["ext_13_23_pct"]
            irf_b, fevd_g_b, fevd_l_b = compute_irf_and_fevd(rb, H=21)
            irf_draws[b] = irf_b[:21]
            # Standard h=16 step FEVD is index 15 (steps 0..15)
            fevd_ext_16[b] = 100.0 * fevd_g_b[15, :kx].sum()
            fevd_lvl_16[b] = 100.0 * fevd_l_b[15, :kx].sum()
        except np.linalg.LinAlgError:
            continue

    valid = np.isfinite(ext_08_23_pcts)
    # Bias-corrected FEVD estimate: 2*hat - mean(boot), clipped to [0, 100]
    _, fevd_g_hat, fevd_l_hat = compute_irf_and_fevd(res, H=21)
    hat_fevd16 = 100.0 * float(fevd_g_hat[15, :kx].sum())
    hat_fevd_lvl16 = 100.0 * float(fevd_l_hat[15, :kx].sum())
    boot_bias_g = float(np.nanmean(fevd_ext_16[valid])) - hat_fevd16
    boot_bias_l = float(np.nanmean(fevd_lvl_16[valid])) - hat_fevd_lvl16

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cf_lo = pd.Series(np.nanpercentile(cf_paths[valid], 5, axis=0), index=idx)
        cf_hi = pd.Series(np.nanpercentile(cf_paths[valid], 95, axis=0), index=idx)

    return {
        "n_valid": int(valid.sum()),
        "cf_lo": cf_lo,
        "cf_hi": cf_hi,
        "ext_08_23_pct_ci": [
            round(float(np.nanpercentile(ext_08_23_pcts[valid], 5)), 1),
            round(float(np.nanpercentile(ext_08_23_pcts[valid], 95)), 1),
        ],
        "ext_13_23_pct_ci": [
            round(float(np.nanpercentile(ext_13_23_pcts[valid], 5)), 1),
            round(float(np.nanpercentile(ext_13_23_pcts[valid], 95)), 1),
        ],
        "irf_lo": np.nanpercentile(irf_draws[valid], 5, axis=0),
        "irf_hi": np.nanpercentile(irf_draws[valid], 95, axis=0),
        "fevd_g16_raw_pct": round(hat_fevd16, 1),
        "fevd_g16_bias_corrected_pct": round(max(0.0, hat_fevd16 - boot_bias_g), 1),
        "fevd_g16_boot_bias_pp": round(boot_bias_g, 1),
        "fevd_lvl16_raw_pct": round(hat_fevd_lvl16, 1),
        "fevd_lvl16_bias_corrected_pct": round(max(0.0, hat_fevd_lvl16 - boot_bias_l), 1),
    }


def simulate_zero_external_null(
    res: SOESVARResult,
    trend_mode: str,
    pandemic_mode: str,
    n_reps: int = NULL_MC_REPS,
    seed: int = RNG_SEED + 77,
) -> dict[str, float]:
    """Monte Carlo null distribution of FEVD16 and partial R2 when true external effect on Chile is ZERO."""
    rng = np.random.default_rng(seed)
    T, K = res.u_red.shape
    p = res.p_max
    kx = len(res.ext_cols)
    idx = res.index
    full_idx = pd.period_range(idx[0] - p, idx[-1], freq="Q")
    non_pan_idx = np.where(~idx.astype(str).isin(PANDEMIC_QUARTERS))[0]
    pan_pos = np.where(idx.astype(str).isin(PANDEMIC_QUARTERS))[0]

    # Fit pure domestic AR(p_dom) + deterministics for the null DGP of Chile
    Y_curr = res.z_full[p:, kx]
    Y_lags = np.hstack([res.z_full[p - l : p - l + T, kx:] for l in range(1, res.p_dom + 1)])
    X_dom = np.hstack([np.ones((T, 1)), Y_lags, res.det_mat])
    b_dom, *_ = np.linalg.lstsq(X_dom, Y_curr, rcond=None)
    u_dom = Y_curr - X_dom @ b_dom
    u_dom_pool = u_dom[non_pan_idx] - u_dom[non_pan_idx].mean()
    u_x_pool = res.u_red[non_pan_idx, :kx] - res.u_red[non_pan_idx, :kx].mean(axis=0, keepdims=True)

    null_fevd16 = np.full(n_reps, np.nan)
    null_part_r2 = np.full(n_reps, np.nan)

    for b in range(n_reps):
        ux_b = u_x_pool[rng.integers(0, len(u_x_pool), size=T)].copy()
        uy_b = u_dom_pool[rng.integers(0, len(u_dom_pool), size=T)].copy()
        if pandemic_mode == "dummies":
            ux_b[pan_pos] = 0.0
            uy_b[pan_pos] = 0.0

        z_b = np.zeros((T + p, K))
        z_b[:p, :] = res.z_full[:p, :]
        for t in range(T):
            # External evolves independently
            vx = res.c_red[:kx] + res.gamma_red[:kx, :] @ res.det_mat[t] + ux_b[t]
            for l in range(1, res.p_ext + 1):
                vx += res.A_lags[l - 1][:kx, :kx] @ z_b[p + t - l, :kx]
            z_b[p + t, :kx] = vx
            # Chile evolves with ZERO external effect
            y_lags_t = np.array([z_b[p + t - l, kx] for l in range(1, res.p_dom + 1)])
            vy = float(b_dom[0] + b_dom[1 : 1 + res.p_dom] @ y_lags_t + b_dom[1 + res.p_dom :] @ res.det_mat[t] + uy_b[t])
            z_b[p + t, kx] = vy

        df_b = pd.DataFrame(z_b, index=full_idx, columns=res.ext_cols + [res.y_col])
        try:
            rb = fit_block_exogenous_svar(
                df_b,
                ext_cols=res.ext_cols,
                y_col=res.y_col,
                p_ext=res.p_ext,
                p_dom=res.p_dom,
                trend_mode=trend_mode,
                pandemic_mode=pandemic_mode,
            )
            if rb.max_eig >= 0.995:
                continue
            _, fevd_g_b, _ = compute_irf_and_fevd(rb, H=16)
            null_fevd16[b] = 100.0 * fevd_g_b[15, :kx].sum()
            null_part_r2[b] = 100.0 * rb.partial_r2_ext
        except np.linalg.LinAlgError:
            continue

    valid = np.isfinite(null_fevd16)
    return {
        "null_fevd16_mean_pct": round(float(np.nanmean(null_fevd16[valid])), 1),
        "null_fevd16_p95_pct": round(float(np.nanpercentile(null_fevd16[valid], 95)), 1),
        "null_partial_r2_mean_pct": round(float(np.nanmean(null_part_r2[valid])), 1),
        "null_partial_r2_p95_pct": round(float(np.nanpercentile(null_part_r2[valid], 95)), 1),
    }


def run_local_projections(
    df: pd.DataFrame,
    res: SOESVARResult,
    level_col: str,
    H: int = 20,
    exclude_pandemic_overlap: bool = True,
) -> dict[str, dict[str, list[float]]]:
    """Jorda Local Projections of cumulative log per-capita IMACEC on SVAR structural shocks.

    When exclude_pandemic_overlap=True, drops observations where any quarter in [t, t+h] falls
    in 2020Q1-2021Q4 so long-horizon impulse responses are not contaminated by COVID windows.
    """
    log_y = np.log(df[level_col])
    eps_df = pd.DataFrame(res.eps, index=res.index, columns=res.ext_cols + ["domestic"])
    ctrl = pd.DataFrame(index=res.index)
    for col in res.ext_cols:
        for l in (1, 2):
            ctrl[f"{col}_l{l}"] = df[col].shift(l).reindex(res.index)
    for l in (1, 2, 3, 4):
        ctrl[f"{res.y_col}_l{l}"] = df[res.y_col].shift(l).reindex(res.index)
    det_df, _ = build_deterministic_matrix(res.index, include_trend=True, pandemic_mode="dummies")
    ctrl = ctrl.join(det_df)

    pan_set = {pd.Period(q, freq="Q") for q in PANDEMIC_QUARTERS}
    lp_out: dict[str, dict[str, list[float]]] = {
        s: {"est": [], "lo": [], "hi": []} for s in res.ext_cols
    }
    for h in range(H + 1):
        lhs = (log_y.shift(-h) - log_y.shift(1)).reindex(res.index)
        reg = pd.concat([lhs.rename("lhs"), eps_df[res.ext_cols], ctrl], axis=1).dropna()
        if exclude_pandemic_overlap:
            keep = [all((p_i + k) not in pan_set for k in range(h + 1)) for p_i in reg.index]
            reg = reg.loc[keep]
        X_raw = reg.drop(columns=["lhs"])
        X_raw = X_raw.loc[:, X_raw.std() > 0]
        X = sm.add_constant(X_raw)
        m = sm.OLS(reg["lhs"], X).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        for s in res.ext_cols:
            b = float(m.params[s])
            se = float(m.bse[s])
            lp_out[s]["est"].append(b)
            lp_out[s]["lo"].append(b - 1.645 * se)
            lp_out[s]["hi"].append(b + 1.645 * se)
    return lp_out


def run_ardl_and_ecm_crosscheck(
    df: pd.DataFrame,
    y_col: str,
    level_col: str,
    ext_activity: str,
    price_diff: str,
    price_lvl: str,
    include_trend: bool = True,
) -> dict[str, Any]:
    """Dynamic ARDL(4, 11Q) growth model (full lag windows) + ECM level cointegration test."""
    idx = df[[y_col, ext_activity, price_diff, "d_real_brent", "d_us_real10y", "fin_stress"]].dropna().index
    det_df, _ = build_deterministic_matrix(idx, include_trend=include_trend, pandemic_mode="dummies")

    X = pd.DataFrame(index=idx)
    for l in (1, 2, 3, 4):
        X[f"y_l{l}"] = df[y_col].shift(l).reindex(idx)

    # Require complete lag windows (min_count = width) to prevent silent partial averages
    def lag_mean(col: str, a: int, b: int) -> pd.Series:
        w = b - a + 1
        return pd.concat([df[col].shift(i) for i in range(a, b + 1)], axis=1).sum(axis=1, min_count=w).reindex(idx) / w

    X["act_0_1"] = lag_mean(ext_activity, 0, 1)
    X["act_2_3"] = lag_mean(ext_activity, 2, 3)
    X["act_4_7"] = lag_mean(ext_activity, 4, 7)
    X["pr_0_1"] = lag_mean(price_diff, 0, 1)
    X["pr_2_3"] = lag_mean(price_diff, 2, 3)
    X["pr_4_7"] = lag_mean(price_diff, 4, 7)
    X["pr_8_11"] = lag_mean(price_diff, 8, 11)
    X["oil_0_3"] = lag_mean("d_real_brent", 0, 3)
    X["r10_0_3"] = lag_mean("d_us_real10y", 0, 3)
    X["fin_0_3"] = lag_mean("fin_stress", 0, 3)

    ext_block_cols = [c for c in X.columns if not c.startswith("y_l")]
    X_full = sm.add_constant(X.join(det_df))
    reg = X_full.assign(y=df[y_col].reindex(idx)).dropna()
    m = sm.OLS(reg["y"], reg.drop(columns=["y"])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})

    phis = [float(m.params[f"y_l{l}"]) for l in (1, 2, 3, 4)]
    ref_mask = (reg.index >= pd.Period("1996Q1", freq="Q")) & (reg.index <= pd.Period("2019Q4", freq="Q"))
    ext_mean = reg.loc[ref_mask, ext_block_cols].mean()
    ext_dev = reg[ext_block_cols] - ext_mean
    # Zero out pandemic quarter external deviations for comparability with SVAR non-pandemic HD
    pan_mask_r = reg.index.astype(str).isin(PANDEMIC_QUARTERS)
    ext_impact = (ext_dev @ m.params[ext_block_cols]).to_numpy(copy=True)
    ext_impact[pan_mask_r] = 0.0

    T_r = len(reg)
    h_ext = np.zeros(T_r)
    for t in range(T_r):
        val = ext_impact[t]
        for l_i, phi in enumerate(phis, start=1):
            if t >= l_i:
                val += phi * h_ext[t - l_i]
        h_ext[t] = val
    hd_s = pd.Series(h_ext, index=reg.index)
    _, cf_4a = counterfactual_cagr_from_hd(df[level_col], hd_s)
    obs_4a = rolling_4y_cagr_quarterly(df[level_col])
    smry = summarize_endpoints(obs_4a, cf_4a)

    # Long-run multiplier: a permanent unit log-level jump generates a 1/w average over w quarters,
    # summing to w * (1/w) = 1 per lag block; divide by (1 - sum(phi)) for AR(4) amplification.
    denom = 1.0 - sum(phis)
    lr_price = float(m.params[["pr_0_1", "pr_2_3", "pr_4_7", "pr_8_11"]].sum() / denom)
    lr_act = float(m.params[["act_0_1", "act_2_3", "act_4_7"]].sum() / denom)

    # Pesaran-Shin-Smith style ECM cointegration check (respecting include_trend!)
    ecm_df = pd.DataFrame(index=idx)
    ecm_df["log_y_l1"] = np.log(df[level_col]).shift(1).reindex(idx)
    ecm_df["price_lvl_l1"] = df[price_lvl].shift(1).reindex(idx)
    ecm_df["t_lvl"] = np.arange(len(idx), dtype=float) / 40.0
    if include_trend:
        # Quadratic log-level trend corresponds to linear trend in growth rates
        ecm_df["t_lvl_sq"] = (ecm_df["t_lvl"] - ecm_df["t_lvl"].mean()) ** 2
    for l in (1, 2, 3, 4):
        ecm_df[f"y_l{l}"] = df[y_col].shift(l).reindex(idx)
    ecm_df["act_0_1"] = lag_mean(ext_activity, 0, 1)
    ecm_df["pr_0_3"] = lag_mean(price_diff, 0, 3)
    ecm_df["oil_0_3"] = lag_mean("d_real_brent", 0, 3)
    ecm_df["fin_0_3"] = lag_mean("fin_stress", 0, 3)
    det_ecm, _ = build_deterministic_matrix(idx, include_trend=False, pandemic_mode="dummies")
    ecm_full = sm.add_constant(ecm_df.join(det_ecm)).assign(y=df[y_col].reindex(idx)).dropna()
    m_ecm = sm.OLS(ecm_full["y"], ecm_full.drop(columns=["y"])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    f_bounds = float(m_ecm.f_test("log_y_l1 = 0, price_lvl_l1 = 0").fvalue)

    n_est_ardl = int((~pan_mask_r).sum())
    return {
        "n_eval": int(m.nobs),
        "n_est": n_est_ardl,
        "r2": round(float(m.rsquared), 4),
        "adj_r2": round(float(m.rsquared_adj), 4),
        "lr_price": round(lr_price, 3),
        "lr_activity": round(lr_act, 3),
        "ecm_alpha": round(float(m_ecm.params["log_y_l1"]), 4),
        "ecm_t_alpha": round(float(m_ecm.tvalues["log_y_l1"]), 2),
        "ecm_price_lvl_coef": round(float(m_ecm.params["price_lvl_l1"]), 4),
        "ecm_price_lvl_p": round(float(m_ecm.pvalues["price_lvl_l1"]), 4),
        "ecm_bounds_F": round(f_bounds, 2),
        "cointegration_supported": bool(f_bounds > 5.0 and float(m_ecm.tvalues["log_y_l1"]) < -3.2),
        "summary": smry,
        "cf_4a": cf_4a,
    }


def make_charts(
    df: pd.DataFrame,
    monthly: pd.DataFrame,
    primary_results: dict[str, SOESVARResult],
    primary_boot: dict[str, dict[str, Any]],
    lower_bound_results: dict[str, SOESVARResult],
    shapley_results: dict[str, dict[str, dict[str, float]]],
    lp_results: dict[str, dict[str, dict[str, list[float]]]],
    lp_copper_first: dict[str, dict[str, list[float]]],
    res_copper_first: SOESVARResult,
) -> None:
    """Generate clean, zero-overlap counterfactual and decomposition/IRF figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
    })

    # === FIGURE 1: Counterfactual 4-year per-capita growth (Total & Non-mining) ===
    fig, axs = plt.subplots(2, 1, figsize=(13.6, 10.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.745, bottom=0.135, hspace=0.28)
    fig.text(0.075, 0.958, "Chile: crecimiento por habitante ajustado por ciclo externo (SVAR-SOE trimestral)", fontsize=18, weight="bold", color="#0F172A")
    fig.text(0.075, 0.922, "Socios comerciales (6 países, Comtrade 2007), cobre real, Brent, tasa real EE. UU. y estrés financiero | Rezagos: p_ext=2, p_dom=4", fontsize=11.5, color="#334155")
    fig.text(0.075, 0.892, "Métrica móvil de 16 trimestres vs. 16 anteriores (% anualizado) | Banda sombreada: IC 90% bootstrap de incertidumbre paramétrica (400 réplicas)", fontsize=9.8, color="#64748B")

    ann_repo = pd.read_csv(ANNUAL_CSV).set_index("anio")
    ann_dates = pd.to_datetime(ann_repo.index.astype(str) + "-12-01")

    for ax, (key, title, lvl_col, m_obs_col, ann_col) in zip(
        axs,
        [
            ("imacec", "IMACEC total per cápita", "imacec_pc", "imacec_observado_4a", "imacec_mundial_4a"),
            ("no_minero", "IMACEC no minero per cápita", "no_minero_pc", "no_minero_observado_4a", "no_minero_mundial_4a"),
        ],
    ):
        res = primary_results[key]
        boot = primary_boot[key]
        res_lb = lower_bound_results[key]

        _, cf_main = counterfactual_cagr_from_hd(df[lvl_col], res.hd_ext_total)
        _, cf_lb = counterfactual_cagr_from_hd(df[lvl_col], res_lb.hd_ext_total)

        q_dates = cf_main.index.to_timestamp(how="end")
        b_dates = boot["cf_lo"].index.to_timestamp(how="end")
        lb_dates = cf_lb.index.to_timestamp(how="end")

        ax.plot(monthly.index, monthly[m_obs_col], color="#334155", lw=2.0, label="Observado (BCCh/INE)")
        ax.plot(ann_dates, ann_repo[ann_col], color="#94A3B8", lw=1.4, ls=":", marker="o", ms=2.8, label="Baseline previo del repo (anual CTOT + mundo)")
        ax.fill_between(b_dates, boot["cf_lo"], boot["cf_hi"], color="#0D9488", alpha=0.15, label="IC 90% bootstrap (SVAR-SOE principal)")
        ax.plot(q_dates, cf_main, color="#0F766E", lw=2.5, label="SVAR-SOE principal (tendencia solo en Chile; socios con caída secular)")
        ax.plot(lb_dates, cf_lb, color="#D97706", lw=1.9, ls="--", label="Cota de identificación inferior (ambos bloques sin tendencia: solo ciclo)")

        for q_str in ("2008Q4", "2013Q4", "2023Q4", "2026Q2"):
            qp = pd.Period(q_str, freq="Q")
            if qp in cf_main.index and pd.notna(cf_main.loc[qp]):
                dt = qp.to_timestamp(how="end")
                v = float(cf_main.loc[qp])
                ax.scatter([dt], [v], color="#0F766E", s=26, zorder=5)
                ax.annotate(f"{v:.2f}%", (dt, v), xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=8.5, weight="bold", color="#0F766E")
            if q_str in ("2023Q4", "2026Q2") and qp in cf_lb.index and pd.notna(cf_lb.loc[qp]):
                dt = qp.to_timestamp(how="end")
                v2 = float(cf_lb.loc[qp])
                ax.scatter([dt], [v2], color="#D97706", s=22, zorder=5)
                ax.annotate(f"{v2:.2f}%", (dt, v2), xytext=(0, -13), textcoords="offset points",
                            ha="center", fontsize=8.2, weight="bold", color="#B45309")

        ax.axhline(0, color="#64748B", lw=0.9)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.grid(axis="y", alpha=0.22)
        ax.set_title(title, loc="left", weight="bold", fontsize=12.5, pad=8, color="#0F172A")
        ax.set_ylabel("Crecimiento anualizado (%)")
        ax.set_xlim(pd.Timestamp("2003-09-01"), pd.Timestamp("2026-12-31"))
        ax.set_ylim(-1.2, 6.2)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.070, 0.873), ncol=2, frameon=False, fontsize=9.1, columnspacing=1.5)
    fig.text(0.075, 0.080, "Fuentes: BCCh (IMACEC), INE (población Censo 2024), FRED (PCOPPUSDM, POILBREUSDM, CPIAUCSL, REAINTRATREARAT10Y, VIXCLS, PIB trim.), OECD QNA, WDI, BIS, UN Comtrade 2007.", fontsize=8.3, color="#475569")
    fig.text(0.075, 0.054, "Identificación: SVAR-SOE con exogeneidad en bloque externo (estimado 1997Q2–2026Q2; dummies estacionales y pulsos 2020–2021). China pre-2011: retroproyección de flujo anual WDI.", fontsize=8.3, color="#475569")
    fig.text(0.075, 0.028, "Rango de identificación: la brecha entre la línea verde (tendencia solo en Chile) y la línea ámbar (ambos bloques detrended) separa el efecto de la desaceleración estructural de socios/China.", fontsize=8.3, color="#475569")
    fig.savefig(OUT_FIG_CF, dpi=180, facecolor="white")
    plt.close(fig)

    # === FIGURE 2: 2x2 Shapley Channels, FEVD, and SVAR vs LP Cumulative IRFs ===
    fig, axs = plt.subplots(2, 2, figsize=(14.2, 9.8))
    fig.subplots_adjust(left=0.07, right=0.96, top=0.86, bottom=0.10, wspace=0.25, hspace=0.36)
    fig.text(0.07, 0.948, "Canales externos (Shapley 120 órdenes), varianza explicada e impulsos-respuesta", fontsize=16.5, weight="bold", color="#0F172A")
    fig.text(0.07, 0.912, "SVAR-SOE trimestral (p_ext=2, p_dom=4, tendencia solo en Chile) contrastado con Proyecciones Locales limpias de pandemia", fontsize=11.0, color="#475569")

    # Panel A: Exact Shapley channel contributions + Cholesky min-max error bars
    ax = axs[0, 0]
    channels = [
        ("g_partners6", "Socios com."),
        ("d_real_copper", "Cobre real"),
        ("d_real_brent", "Petróleo Brent"),
        ("d_us_real10y", "Tasa real EE.UU."),
        ("fin_stress", "Estrés fin./USD"),
        ("total_external", "Total externo\n(invariante)"),
    ]
    x_pos = np.arange(len(channels))
    width = 0.36
    for offset, (key, color, lbl) in [
        (-width / 2, ("imacec", "#0F766E", "IMACEC total (Shapley)")),
        (width / 2, ("no_minero", "#2563EB", "IMACEC no minero (Shapley)")),
    ]:
        sh = shapley_results[key]
        vals = [sh[c]["shapley_08_23_pp"] for c, _ in channels]
        err_lo = [max(0.0, sh[c]["shapley_08_23_pp"] - sh[c]["cholesky_min_08_23_pp"]) for c, _ in channels]
        err_hi = [max(0.0, sh[c]["cholesky_max_08_23_pp"] - sh[c]["shapley_08_23_pp"]) for c, _ in channels]
        ax.bar(x_pos + offset, vals, width=width, color=color, alpha=0.86, label=lbl)
        # Show Cholesky ordering min-max whiskers on individual channels (not total, which is invariant)
        ax.errorbar(
            x_pos[:-1] + offset, vals[:-1],
            yerr=[err_lo[:-1], err_hi[:-1]],
            fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=3, alpha=0.65,
        )

    ax.axhline(0, color="#64748B", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([c[1] for c in channels], rotation=18, ha="right", fontsize=8.8)
    ax.set_ylabel("Contribución a caída 2008→2023 (pp)")
    ax.set_title("A. Aporte Shapley por canal (barras de error: rango Cholesky)", loc="left", weight="bold", fontsize=10.8)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8.6, loc="upper left")

    # Panel B: Standard h-step FEVD (h=1..32, steps 0..h-1)
    ax = axs[0, 1]
    horizons = np.arange(1, 33)
    for key, color, lbl in [("imacec", "#0F766E", "IMACEC total"), ("no_minero", "#2563EB", "IMACEC no minero")]:
        res = primary_results[key]
        _, fevd_g, fevd_l = compute_irf_and_fevd(res, H=32)
        kx = len(res.ext_cols)
        ax.plot(horizons, 100.0 * fevd_g[:, :kx].sum(axis=1), color=color, lw=2.3, label=f"{lbl} (crecimiento)")
        ax.plot(horizons, 100.0 * fevd_l[:, :kx].sum(axis=1), color=color, lw=1.8, ls="--", label=f"{lbl} (nivel acum.)")
    ax.set_xlabel("Horizonte h (trimestres adelante)")
    ax.set_ylabel("Varianza explicada por bloque externo (%)")
    ax.set_title("B. Descomposición de varianza del error (FEVD, pasos 0..h−1)", loc="left", weight="bold", fontsize=10.8)
    ax.set_ylim(0, 80)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panels C & D: Cumulative IRFs (SVAR vs Pandemic-clean LP)
    res_tot = primary_results["imacec"]
    boot_tot = primary_boot["imacec"]
    irf_tot, _, _ = compute_irf_and_fevd(res_tot, H=21)
    irf_cu_first, _, _ = compute_irf_and_fevd(res_copper_first, H=21)
    lp_tot = lp_results["imacec"]
    hs = np.arange(0, 21)

    # Panel C: Partner demand shock
    ax = axs[1, 0]
    ax.fill_between(hs, 100.0 * boot_tot["irf_lo"][:21, 0], 100.0 * boot_tot["irf_hi"][:21, 0], color="#0F766E", alpha=0.15, label="SVAR IC 90% (bootstrap)")
    ax.plot(hs, 100.0 * irf_tot[:21, 0], color="#0F766E", lw=2.4, label="SVAR-SOE (p_ext=2, p_dom=4)")
    ax.plot(hs, 100.0 * np.array(lp_tot["g_partners6"]["est"]), color="#D97706", lw=2.0, ls="--", marker="o", ms=3.0, label="Proyecciones Locales (sin ventanas COVID)")
    ax.fill_between(hs, 100.0 * np.array(lp_tot["g_partners6"]["lo"]), 100.0 * np.array(lp_tot["g_partners6"]["hi"]), color="#D97706", alpha=0.10, label="LP IC 90% (HAC)")
    ax.axhline(0, color="#64748B", lw=0.8)
    ax.set_xlabel("Horizonte (trimestres)")
    ax.set_ylabel("Efecto acumulado en IMACEC pc (%)")
    ax.set_title("C. Shock +1 DE de socios comerciales", loc="left", weight="bold", fontsize=10.8)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")

    # Panel D: Copper shock — both orthogonal to partners AND copper-first total response!
    ax = axs[1, 1]
    ax.plot(hs, 100.0 * irf_tot[:21, 1], color="#0F766E", lw=2.2, label="SVAR cobre ortogonal a socios en t")
    ax.plot(hs, 100.0 * irf_cu_first[:21, 0], color="#2563EB", lw=2.2, ls="-.", label="SVAR cobre primero (incl. co-mov. global)")
    ax.plot(hs, 100.0 * np.array(lp_tot["d_real_copper"]["est"]), color="#D97706", lw=2.0, ls="--", marker="o", ms=3.0, label="LP cobre ortogonal (sin ventanas COVID)")
    ax.plot(hs, 100.0 * np.array(lp_copper_first["d_real_copper"]["est"]), color="#DC2626", lw=1.7, ls=":", marker="s", ms=2.6, label="LP cobre primero (sin ventanas COVID)")
    ax.fill_between(hs, 100.0 * np.array(lp_tot["d_real_copper"]["lo"]), 100.0 * np.array(lp_tot["d_real_copper"]["hi"]), color="#D97706", alpha=0.09)
    ax.axhline(0, color="#64748B", lw=0.8)
    ax.set_xlabel("Horizonte (trimestres)")
    ax.set_ylabel("Efecto acumulado en IMACEC pc (%)")
    ax.set_title("D. Shock +1 DE de cobre real (ortogonal vs. cobre primero)", loc="left", weight="bold", fontsize=10.8)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    fig.savefig(OUT_FIG_DECOMP, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    df, monthly = load_quarterly_panel()
    ext_primary = ["g_partners6", "d_real_copper", "d_real_brent", "d_us_real10y", "fin_stress"]
    ext_copper_first = ["d_real_copper", "g_partners6", "d_real_brent", "d_us_real10y", "fin_stress"]

    print("=== 1. STATIONARITY CHECKS (ADF / KPSS) ===")
    stat_cols = ["d_imacec", "d_no_minero", "g_partners6", "g_g20", "d_real_copper", "d_real_brent", "d_ctot", "d_us_real10y", "fin_stress"]
    stat_res = run_stationarity_checks(df, stat_cols)
    for k, v in stat_res.items():
        print(f"  {k:15s}: ADF={v['adf_stat']:6.2f} (p={v['adf_p']:.4f}) | KPSS={v['kpss_stat']} (p={v['kpss_p']})")

    print("\n=== 2. COMMON-SAMPLE LAG SELECTION (1997Q2-2026Q2, N_eval=117, N_est=109) ===")
    lag_table: dict[str, Any] = {}
    for label, pe, pd_l in [
        ("p_ext=1, p_dom=1", 1, 1),
        ("p_ext=2, p_dom=2", 2, 2),
        ("p_ext=2, p_dom=4 (principal)", 2, 4),
        ("p_ext=4, p_dom=4", 4, 4),
    ]:
        r_t = fit_block_exogenous_svar(
            df, ext_primary, "d_imacec", p_ext=pe, p_dom=pd_l,
            trend_mode="chile_only", pandemic_mode="dummies",
            start_period="1997Q2", end_period="2026Q2",
        )
        lag_table[label] = {
            "n_est": r_t.n_est,
            "max_eig": round(r_t.max_eig, 3),
            "r2_non_pan": round(r_t.r2_non_pan, 4),
            "partial_r2_ext": round(r_t.partial_r2_ext, 4),
            "lb_p4": round(r_t.lb_p4, 4),
            "aic": round(r_t.aic_y, 2),
            "bic": round(r_t.bic_y, 2),
        }
        print(f"  {label:28s}: N_est={r_t.n_est}, eig={r_t.max_eig:.3f}, partR2_ext={r_t.partial_r2_ext:.3f}, "
              f"LB(4) p={r_t.lb_p4:.3f}, AIC={r_t.aic_y:.1f}, BIC={r_t.bic_y:.1f}")

    # Primary (p_ext=2, p_dom=4, chile_only) & Identification Lower Bound (both detrended)
    primary_results: dict[str, SOESVARResult] = {}
    primary_boot: dict[str, dict[str, Any]] = {}
    lower_bound_results: dict[str, SOESVARResult] = {}
    shapley_results: dict[str, dict[str, dict[str, float]]] = {}
    lp_results: dict[str, dict[str, dict[str, list[float]]]] = {}
    fevd_summary: dict[str, Any] = {}
    ardl_summary: dict[str, Any] = {}

    for key, y_col, lvl_col in [("imacec", "d_imacec", "imacec_pc"), ("no_minero", "d_no_minero", "no_minero_pc")]:
        res = fit_block_exogenous_svar(df, ext_primary, y_col, p_ext=2, p_dom=4, trend_mode="chile_only", pandemic_mode="dummies", end_period="2026Q2")
        res_lb = fit_block_exogenous_svar(df, ext_primary, y_col, p_ext=2, p_dom=4, trend_mode="both", pandemic_mode="dummies", end_period="2026Q2")
        primary_results[key] = res
        lower_bound_results[key] = res_lb

        boot = bootstrap_svar(res, df[lvl_col], trend_mode="chile_only", pandemic_mode="dummies")
        null_mc = simulate_zero_external_null(res, trend_mode="chile_only", pandemic_mode="dummies")
        primary_boot[key] = boot
        shapley_results[key] = compute_shapley_channel_decomposition(res, df[lvl_col])
        lp_results[key] = run_local_projections(df, res, lvl_col, H=20, exclude_pandemic_overlap=True)

        _, fevd_g, fevd_l = compute_irf_and_fevd(res, H=32)
        kx = len(ext_primary)
        fevd_summary[key] = {
            "n_eval": res.n_eval,
            "n_est": res.n_est,
            "lb_p4": round(res.lb_p4, 4),
            "partial_r2_ext_pct": round(100.0 * res.partial_r2_ext, 1),
            "chile_trend_pp_decade": res.trend_coef_pp_decade,
            "chile_trend_t": res.trend_t_stat,
            "growth_ext_fevd_pct": {f"h={h}": round(100.0 * float(fevd_g[h - 1, :kx].sum()), 1) for h in (1, 4, 8, 16, 32)},
            "level_ext_fevd_pct": {f"h={h}": round(100.0 * float(fevd_l[h - 1, :kx].sum()), 1) for h in (1, 4, 8, 16, 32)},
            "fevd_g16_bias_corrected_pct": boot["fevd_g16_bias_corrected_pct"],
            "fevd_g16_boot_bias_pp": boot["fevd_g16_boot_bias_pp"],
            "fevd_lvl16_bias_corrected_pct": boot["fevd_lvl16_bias_corrected_pct"],
            "zero_external_null_mc": null_mc,
            "bootstrap_ext_08_23_pct_ci": boot["ext_08_23_pct_ci"],
            "bootstrap_ext_13_23_pct_ci": boot["ext_13_23_pct_ci"],
            "bootstrap_valid_reps": boot["n_valid"],
        }

        ardl_summary[key] = {
            "copper_chile_trend": run_ardl_and_ecm_crosscheck(df, y_col, lvl_col, "g_partners6", "d_real_copper", "log_copper_dev", include_trend=True),
            "copper_no_trend": run_ardl_and_ecm_crosscheck(df, y_col, lvl_col, "g_partners6", "d_real_copper", "log_copper_dev", include_trend=False),
            "ctot_chile_trend": run_ardl_and_ecm_crosscheck(df, y_col, lvl_col, "g_partners6", "d_ctot", "log_ctot_dev", include_trend=True),
        }

    # Copper-first ordering for Panel D transparency
    res_cu_first = fit_block_exogenous_svar(df, ext_copper_first, "d_imacec", p_ext=2, p_dom=4, trend_mode="chile_only", pandemic_mode="dummies", end_period="2026Q2")
    lp_cu_first = run_local_projections(df, res_cu_first, "imacec_pc", H=20, exclude_pandemic_overlap=True)

    # Distinct, non-redundant robustness matrix (all extended specs aligned cleanly at 2026Q2)
    specs: list[tuple[str, list[str], int, int, str, str, str, bool]] = [
        ("1. SVAR-SOE Principal (6 socios Comtrade 07 + cobre + Brent + fin., tend. solo Chile, p=2/4)", ext_primary, 2, 4, "chile_only", "dummies", "2026Q2", False),
        ("2. SVAR-SOE Principal sin tendencia doméstica (tendencia=none, p=2/4)", ext_primary, 2, 4, "none", "dummies", "2026Q2", False),
        ("3. SVAR-SOE Cota inferior: tendencia en ambos bloques (solo shocks cíclicos, p=2/4)", ext_primary, 2, 4, "both", "dummies", "2026Q2", False),
        ("4. SVAR-SOE Principal + shocks externos pandemia 2020-21 incluidos", ext_primary, 2, 4, "chile_only", "dummies", "2026Q2", True),
        ("5. SVAR-SOE simétrico p_ext=2, p_dom=2 (con autocorr. estacional residual)", ext_primary, 2, 2, "chile_only", "dummies", "2026Q2", False),
        ("6. SVAR-SOE simétrico p_ext=4, p_dom=4 (1 año rezagos externos)", ext_primary, 4, 4, "chile_only", "dummies", "2026Q2", False),
        ("7. SVAR-SOE muestra completa sin dummies de pandemia", ext_primary, 2, 4, "chile_only", "none", "2026Q2", False),
        ("8. SVAR-SOE con PIB G20 OECD (cero retroproyección China)", ["g_g20", "d_real_copper", "d_real_brent", "d_us_real10y", "fin_stress"], 2, 4, "chile_only", "dummies", "2026Q2", False),
        ("9. SVAR-SOE con 5 socios Comtrade 2007 (China 30.8%, sin Eurozona)", ["g_partners5_2007", "d_real_copper", "d_real_brent", "d_us_real10y", "fin_stress"], 2, 4, "chile_only", "dummies", "2026Q2", False),
        ("10. SVAR-SOE sensibilidad alta exposición China (35% post-2015)", ["g_partners6_hi_chn", "d_real_copper", "d_real_brent", "d_us_real10y", "fin_stress"], 2, 4, "chile_only", "dummies", "2026Q2", False),
        ("11. SVAR-SOE con solo China + cobre + Brent + fin.", ["g_chn", "d_real_copper", "d_real_brent", "d_us_real10y", "fin_stress"], 2, 4, "chile_only", "dummies", "2026Q2", False),
        ("12. SVAR-SOE con IMF CTOT oficial (hasta 2025Q1)", ["g_partners6", "d_ctot", "d_us_real10y", "fin_stress"], 2, 4, "chile_only", "dummies", "2025Q1", False),
        ("13. SVAR-SOE sin bloque financiero (6 socios + cobre + Brent)", ["g_partners6", "d_real_copper", "d_real_brent"], 2, 4, "chile_only", "dummies", "2026Q2", False),
    ]

    robust_rows: list[dict[str, Any]] = []
    ann_repo = pd.read_csv(ANNUAL_CSV).set_index("anio")
    for key, y_col, lvl_col, m_adj_col, ann_adj_col in [
        ("imacec", "d_imacec", "imacec_pc", "imacec_ajustado_4a", "imacec_mundial_4a"),
        ("no_minero", "d_no_minero", "no_minero_pc", "no_minero_ajustado_4a", "no_minero_mundial_4a"),
    ]:
        obs_4a = rolling_4y_cagr_quarterly(df[lvl_col])
        obs08 = float(obs_4a.loc[pd.Period("2008Q4", freq="Q")])
        obs13 = float(obs_4a.loc[pd.Period("2013Q4", freq="Q")])
        obs23 = float(obs_4a.loc[pd.Period("2023Q4", freq="Q")])

        m08, m13, m23 = float(monthly.loc["2008-12-01", m_adj_col]), float(monthly.loc["2013-12-01", m_adj_col]), float(monthly.loc["2023-12-01", m_adj_col])
        robust_rows.append({
            "serie": key,
            "especificacion": "0a. Baseline repo mensual (CTOT 0-23m + tendencia)",
            "N_est": 326,
            "LB4_p": np.nan,
            "partial_R2_ext_pct": np.nan,
            "FEVD_ext_16Q_pct": np.nan,
            "cf_2008Q4": round(m08, 2),
            "cf_2013Q4": round(m13, 2),
            "cf_2023Q4": round(m23, 2),
            "cf_ultimo": round(float(monthly.loc["2025-03-01", m_adj_col]), 2),
            "ultimo_periodo": "2025Q1",
            "ext_08_23_pp": round((obs08 - obs23) - (m08 - m23), 2),
            "ext_08_23_pct": round(100.0 * ((obs08 - obs23) - (m08 - m23)) / (obs08 - obs23), 1),
            "ext_13_23_pp": round((obs13 - obs23) - (m13 - m23), 2),
            "ext_13_23_pct": round(100.0 * ((obs13 - obs23) - (m13 - m23)) / (obs13 - obs23), 1),
        })
        a08, a13, a23, a24 = float(ann_repo.loc[2008, ann_adj_col]), float(ann_repo.loc[2013, ann_adj_col]), float(ann_repo.loc[2023, ann_adj_col]), float(ann_repo.loc[2024, ann_adj_col])
        robust_rows.append({
            "serie": key,
            "especificacion": "0b. Baseline repo anual (CTOT 0-1a + PIB mundial + tendencia)",
            "N_est": 25,
            "LB4_p": np.nan,
            "partial_R2_ext_pct": np.nan,
            "FEVD_ext_16Q_pct": np.nan,
            "cf_2008Q4": round(a08, 2),
            "cf_2013Q4": round(a13, 2),
            "cf_2023Q4": round(a23, 2),
            "cf_ultimo": round(a24, 2),
            "ultimo_periodo": "2024Q4",
            "ext_08_23_pp": round((obs08 - obs23) - (a08 - a23), 2),
            "ext_08_23_pct": round(100.0 * ((obs08 - obs23) - (a08 - a23)) / (obs08 - obs23), 1),
            "ext_13_23_pp": round((obs13 - obs23) - (a13 - a23), 2),
            "ext_13_23_pct": round(100.0 * ((obs13 - obs23) - (a13 - a23)) / (obs13 - obs23), 1),
        })

        for label, ecols, pe, pd_l, tr_mode, pan_m, end_p, incl_pan_hd in specs:
            r = fit_block_exogenous_svar(df, ecols, y_col, p_ext=pe, p_dom=pd_l, trend_mode=tr_mode, pandemic_mode=pan_m, end_period=end_p)
            hd_use = r.hd_ext_incl_pan if incl_pan_hd else r.hd_ext_total
            _, cf_4a = counterfactual_cagr_from_hd(df[lvl_col], hd_use)
            smry = summarize_endpoints(obs_4a, cf_4a)
            _, fevd_g, _ = compute_irf_and_fevd(r, H=16)
            fevd16 = 100.0 * float(fevd_g[15, : len(ecols)].sum())
            robust_rows.append({
                "serie": key,
                "especificacion": label,
                "N_est": r.n_est,
                "LB4_p": round(r.lb_p4, 3),
                "partial_R2_ext_pct": round(100.0 * r.partial_r2_ext, 1),
                "FEVD_ext_16Q_pct": round(fevd16, 1),
                "cf_2008Q4": round(smry["cf_2008Q4"], 2),
                "cf_2013Q4": round(smry["cf_2013Q4"], 2),
                "cf_2023Q4": round(smry["cf_2023Q4"], 2),
                "cf_ultimo": round(smry["cf_last"], 2),
                "ultimo_periodo": smry["last_q"],
                "ext_08_23_pp": round(smry["ext_08_23_pp"], 2),
                "ext_08_23_pct": round(smry["ext_08_23_pct"], 1),
                "ext_13_23_pp": round(smry["ext_13_23_pp"], 2),
                "ext_13_23_pct": round(smry["ext_13_23_pct"], 1),
            })

        for ardl_label, ardl_key in [
            ("14. ARDL(4, 11Q) dinámico con tendencia en Chile (ventanas completas)", "copper_chile_trend"),
            ("15. ARDL(4, 11Q) dinámico sin tendencia (ventanas completas)", "copper_no_trend"),
        ]:
            ar = ardl_summary[key][ardl_key]
            smry = ar["summary"]
            robust_rows.append({
                "serie": key,
                "especificacion": ardl_label,
                "N_est": ar["n_est"],
                "LB4_p": np.nan,
                "partial_R2_ext_pct": np.nan,
                "FEVD_ext_16Q_pct": np.nan,
                "cf_2008Q4": round(smry["cf_2008Q4"], 2),
                "cf_2013Q4": round(smry["cf_2013Q4"], 2),
                "cf_2023Q4": round(smry["cf_2023Q4"], 2),
                "cf_ultimo": round(smry["cf_last"], 2),
                "ultimo_periodo": smry["last_q"],
                "ext_08_23_pp": round(smry["ext_08_23_pp"], 2),
                "ext_08_23_pct": round(smry["ext_08_23_pct"], 1),
                "ext_13_23_pp": round(smry["ext_13_23_pp"], 2),
                "ext_13_23_pct": round(smry["ext_13_23_pct"], 1),
            })

    robust_df = pd.DataFrame(robust_rows)
    robust_df.to_csv(OUT_ROBUST, index=False)

    # Export quarterly series CSV with unambiguous column units
    out_q = df[
        [
            "imacec_pc", "no_minero_pc", "imacec_obs_4a", "no_minero_obs_4a",
            "g_partners6", "g_g20", "g_chn", "real_copper", "real_brent", "imf_ctot",
            "us_real10y", "bis_usd_broad", "vix", "fin_stress",
        ]
    ].copy()
    for key, lvl_col in [("imacec", "imacec_pc"), ("no_minero", "no_minero_pc")]:
        res = primary_results[key]
        boot = primary_boot[key]
        res_lb = lower_bound_results[key]
        cf_lvl, cf_4a = counterfactual_cagr_from_hd(df[lvl_col], res.hd_ext_total)
        _, cf_pan_4a = counterfactual_cagr_from_hd(df[lvl_col], res.hd_ext_incl_pan)
        _, cf_lb_4a = counterfactual_cagr_from_hd(df[lvl_col], res_lb.hd_ext_total)
        out_q[f"{key}_soe_cf_pc"] = cf_lvl.reindex(out_q.index)
        out_q[f"{key}_soe_cf_4a_pct"] = cf_4a.reindex(out_q.index)
        out_q[f"{key}_soe_cf_lo90_pct"] = boot["cf_lo"].reindex(out_q.index)
        out_q[f"{key}_soe_cf_hi90_pct"] = boot["cf_hi"].reindex(out_q.index)
        out_q[f"{key}_soe_incl_pan_4a_pct"] = cf_pan_4a.reindex(out_q.index)
        out_q[f"{key}_soe_cyclical_lb_4a_pct"] = cf_lb_4a.reindex(out_q.index)
        out_q[f"{key}_ardl_4a_pct"] = ardl_summary[key]["copper_chile_trend"]["cf_4a"].reindex(out_q.index)
        out_q[f"{key}_hd_ext_total_qlog"] = res.hd_ext_total.reindex(out_q.index)

    out_q.index = out_q.index.astype(str)
    out_q.to_csv(OUT_SERIES)

    # Save comprehensive diagnostics JSON
    diag_payload = {
        "notes": {
            "primary_spec": "Block-exogenous SOE SVAR (p_ext=2, p_dom=4, trend_mode='chile_only', 6-partner UN Comtrade 2007 weights, 1997Q2-2026Q2)",
            "units": {
                "*_cf_4a_pct": "Annualized 16-quarter vs prior-16-quarter rolling per-capita growth (%)",
                "*_hd_ext_total_qlog": "Quarterly log-growth historical contribution of joint external block (order-invariant)",
            },
            "fevd_convention": "Standard h-step-ahead FEVD summing impulse steps 0..h-1 (index h-1).",
        },
        "stationarity": stat_res,
        "lag_selection_common_sample_imacec": lag_table,
        "fevd_and_bootstrap": fevd_summary,
        "shapley_channels_120_orderings": shapley_results,
        "ardl_and_ecm": {
            k: {
                sub_k: {kk: vv for kk, vv in sub_v.items() if kk != "cf_4a"}
                for sub_k, sub_v in v.items()
            }
            for k, v in ardl_summary.items()
        },
    }
    OUT_DIAG.write_text(json.dumps(diag_payload, indent=2), encoding="utf-8")

    # Generate Charts
    make_charts(
        df, monthly, primary_results, primary_boot, lower_bound_results,
        shapley_results, lp_results, lp_cu_first, res_cu_first,
    )

    # Print Clean Summary
    cols_show = ["especificacion", "N_est", "LB4_p", "partial_R2_ext_pct", "FEVD_ext_16Q_pct", "cf_2008Q4", "cf_2013Q4", "cf_2023Q4", "cf_ultimo", "ext_08_23_pct", "ext_13_23_pct"]
    print("\n=== 3. ROBUSTNESS MATRIX (IMACEC TOTAL) ===")
    print(robust_df[robust_df["serie"] == "imacec"][cols_show].to_string(index=False))
    print("\n=== 4. ROBUSTNESS MATRIX (IMACEC NO MINERO) ===")
    print(robust_df[robust_df["serie"] == "no_minero"][cols_show].to_string(index=False))
    print("\n=== 5. FEVD, ZERO-EXTERNAL NULL MC & BOOTSTRAP 90% CIs ===")
    print(json.dumps(fevd_summary, indent=2))
    print("\n=== 6. SHAPLEY CHANNEL CONTRIBUTIONS (120 CHOLESKY ORDERINGS, pp) ===")
    print(json.dumps(shapley_results, indent=2))
    print("\n=== 7. ARDL(4, 11Q) & ECM COINTEGRATION CHECK ===")
    for k in ("imacec", "no_minero"):
        for sk in ("copper_chile_trend", "copper_no_trend", "ctot_chile_trend"):
            d = diag_payload["ardl_and_ecm"][k][sk]
            print(f"  {k:9s} | {sk:18s}: LR_pr={d['lr_price']}, LR_act={d['lr_activity']}, "
                  f"ECM alpha={d['ecm_alpha']} (t={d['ecm_t_alpha']}), F={d['ecm_bounds_F']} (coint={d['cointegration_supported']})")
    print(f"\nSaved outputs: {OUT_SERIES.name}, {OUT_ROBUST.name}, {OUT_DIAG.name}, {OUT_FIG_CF.name}, {OUT_FIG_DECOMP.name}")


if __name__ == "__main__":
    main()
