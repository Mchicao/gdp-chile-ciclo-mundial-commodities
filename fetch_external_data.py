"""Fetch and assemble verified official external macro series for Chile SOE analysis.

Sources (all public official endpoints, no API keys required):
- FRED: PCOPPUSDM (global copper, USD/MT), POILBREUSDM (Brent oil, USD/bbl),
  CPIAUCSL (US CPI-U), REAINTRATREARAT10Y (Cleveland Fed 10Y real interest rate),
  VIXCLS (CBOE VIX), GDPC1 (US real GDP), CLVMNACSCAB1GQEA19 (Euro Area real GDP),
  JPNRGDPEXP (Japan real GDP), NGDPRSAXDCKRQ (Korea real GDP),
  NGDPRSAXDCBRQ (Brazil real GDP).
- BIS SDMX CSV: M.N.B.US (US broad nominal effective exchange rate, 1994-present).
- OECD SDMX: DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_G20 (G20 & China quarterly real GDP q/q).
- World Bank WDI: NY.GDP.MKTP.KD.ZG (annual real GDP growth for CHN, USA, EMU, JPN, KOR, BRA, WLD).
- DBnomics IMF PCTOT: M.CL.xm_gdp.R_FW_IX (Chile Commodity Terms of Trade, through 2025-03).
- UN Comtrade 2007 merchandise exports (Chile, reporterCode=152) for verified pre-peak export weights.

Outputs:
- datos_externos_trimestrales.csv: clean quarterly panel (1995Q1-2026Q3) ready for offline reproduction.
- datos_externos_metadata.json: exact retrieval timestamps, coverage, weights provenance, and gap flags.
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_CSV = ROOT / "datos_externos_trimestrales.csv"
OUT_META = ROOT / "datos_externos_metadata.json"

# UN Comtrade 2007 verified pre-peak Chilean merchandise export weights (6 major partners, EA19 fixed
# membership, covering 70.54% of reported Chilean merchandise exports; fetched dynamically below with
# verified fallback values).
VERIFIED_COMTRADE_2007_6 = {
    "CHN": 0.2167,
    "EMU": 0.2959,
    "USA": 0.1790,
    "JPN": 0.1551,
    "KOR": 0.0832,
    "BRA": 0.0701,
}

# Verified 2007 UN Comtrade 5-partner normalized weights (49.67% coverage, excluding EA19)
VERIFIED_COMTRADE_2007_5 = {
    "CHN": 0.3078,
    "USA": 0.2542,
    "JPN": 0.2202,
    "KOR": 0.1182,
    "BRA": 0.0996,
}

# Sensitivity weights reflecting post-2015 high-China export share (~35-40% of Chilean goods exports)
HIGH_CHINA_SENSITIVITY_6 = {
    "CHN": 0.35,
    "USA": 0.18,
    "EMU": 0.15,
    "JPN": 0.14,
    "KOR": 0.10,
    "BRA": 0.08,
}

EA19_COMTRADE_CODES = [
    40, 56, 196, 233, 246, 251, 276, 300, 372, 380,
    428, 440, 442, 470, 528, 620, 703, 705, 724,
]


def http_get_text(url: str, timeout: int = 30, retries: int = 3) -> str:
    last_err: Exception | None = None
    headers = {"User-Agent": "Chile-SOE-MacroResearch/1.0"}
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed fetching {url} after {retries} attempts: {last_err}")


def fetch_comtrade_2007_weights() -> tuple[dict[str, float], float, str]:
    """Fetch exact 2007 Chilean merchandise export weights from UN Comtrade public preview API."""
    partners = [0, 156, 842, 392, 410, 76] + EA19_COMTRADE_CODES
    p_str = ",".join(str(c) for c in partners)
    url = (
        "https://comtradeapi.un.org/public/v1/preview/C/A/HS?period=2007"
        f"&reporterCode=152&cmdCode=TOTAL&flowCode=X&partnerCode={p_str}"
        "&partner2Code=0&customsCode=C00&motCode=0&maxRecords=500"
    )
    try:
        payload = json.loads(http_get_text(url, timeout=25, retries=2))
        rows = payload.get("data", [])
        by_code: dict[int, float] = {}
        for r in rows:
            code = int(r["partnerCode"])
            val = float(r.get("primaryValue") or 0.0)
            by_code[code] = max(by_code.get(code, 0.0), val)
        total_world = by_code.get(0, 0.0)
        if total_world <= 0:
            raise ValueError("Missing world total in Comtrade response")
        raw = {
            "CHN": by_code[156],
            "USA": by_code[842],
            "EMU": sum(by_code.get(c, 0.0) for c in EA19_COMTRADE_CODES),
            "JPN": by_code[392],
            "KOR": by_code[410],
            "BRA": by_code[76],
        }
        basket_sum = sum(raw.values())
        weights = {k: round(v / basket_sum, 6) for k, v in raw.items()}
        coverage = round(100.0 * basket_sum / total_world, 2)
        return weights, coverage, "UN_COMTRADE_2007_LIVE"
    except Exception:
        return dict(VERIFIED_COMTRADE_2007_6), 70.54, "UN_COMTRADE_2007_VERIFIED_SNAPSHOT"


def fetch_fred_series(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    text = http_get_text(url, timeout=35, retries=4)
    df = pd.read_csv(io.StringIO(text))
    date_col, val_col = df.columns[0], df.columns[1]
    s = pd.to_numeric(df[val_col], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    s = s.dropna().sort_index()
    s.name = series_id
    return s


def fetch_bis_broad_dollar() -> pd.Series:
    url = "https://stats.bis.org/api/v1/data/BIS,WS_EER,1.0/M.N.B.US?format=csv"
    text = http_get_text(url, timeout=35, retries=3)
    df = pd.read_csv(io.StringIO(text))
    time_col = next(c for c in df.columns if "TIME_PERIOD" in c)
    val_col = next(c for c in df.columns if "OBS_VALUE" in c)
    s = pd.to_numeric(df[val_col], errors="coerce")
    s.index = pd.to_datetime(df[time_col] + "-01")
    s = s.dropna().sort_index()
    s.name = "bis_usd_broad"
    return s


def fetch_dbnomics_ctot() -> pd.Series:
    url = "https://api.db.nomics.world/v22/series/IMF/PCTOT/M.CL.xm_gdp.R_FW_IX?observations=1"
    payload = json.loads(http_get_text(url, timeout=30, retries=3))
    doc = payload["series"]["docs"][0]
    periods = doc["period"]
    values = doc["value"]
    s = pd.Series(pd.to_numeric(values, errors="coerce"), index=pd.to_datetime([p + "-01" for p in periods]))
    s = s.dropna().sort_index()
    s.name = "imf_ctot"
    return s


def fetch_oecd_qna_growth(areas: list[str]) -> pd.DataFrame:
    area_str = "+".join(areas)
    url = (
        "https://sdmx.oecd.org/public/rest/v1/data/"
        f"OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_G20,/Q.Y.{area_str}"
        ".S1.S1.B1GQ._Z._Z._Z.PC.L.G1.T0102?format=csvfilewithlabels"
    )
    text = http_get_text(url, timeout=40, retries=3)
    df = pd.read_csv(io.StringIO(text))
    area_col = next(c for c in df.columns if c.startswith("REF_AREA"))
    time_col = next(c for c in df.columns if c.startswith("TIME_PERIOD"))
    val_col = next(c for c in df.columns if c.startswith("OBS_VALUE"))
    df = df[[area_col, time_col, val_col]].copy()
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[val_col])
    piv = df.pivot_table(index=time_col, columns=area_col, values=val_col, aggfunc="last")
    piv.index = pd.PeriodIndex(piv.index, freq="Q")
    return piv.sort_index()


def fetch_wb_annual_gdp_growth(codes: list[str]) -> pd.DataFrame:
    out: dict[str, pd.Series] = {}
    for code in codes:
        url = f"https://api.worldbank.org/v2/country/{code}/indicator/NY.GDP.MKTP.KD.ZG?format=json&per_page=100"
        data = json.loads(http_get_text(url, timeout=30, retries=3))
        rows = data[1]
        vals = {int(r["date"]): float(r["value"]) for r in rows if r["value"] is not None}
        out[code] = pd.Series(vals, name=code).sort_index()
    return pd.DataFrame(out).sort_index()


def annual_flow_benchmark_to_quarterly_log_diff(
    annual_pct: pd.Series,
    start_year: int,
    end_year: int,
    q_index: pd.PeriodIndex,
) -> pd.Series:
    """Disaggregate annual real GDP flow growth into smooth quarterly log-changes via Boot-Feibes-Lisman.

    Solves the exact quadratic minimization min sum_t (q_t - 2*q_{t-1} + q_{t-2})^2 subject to
    mean(q_{y,1..4}) == Y_y for every year y in [start_year, end_year], where Y_y is the annual
    real GDP flow index satisfying Y_y / Y_{y-1} = 1 + g_y/100.

    Note: Retrospective backfill truncated at end_year (2010) so no post-2010 information leaks
    into the pre-2011 China quarterly backfill.
    """
    ann = annual_pct.loc[start_year:end_year].dropna().sort_index()
    years = list(ann.index)
    n_years = len(years)
    n_q = 4 * n_years

    # Annual flow level index anchored at start_year - 1 = 100
    Y = np.empty(n_years, dtype=float)
    lvl = 100.0
    for i, y in enumerate(years):
        lvl *= 1.0 + float(ann.loc[y]) / 100.0
        Y[i] = lvl

    # Second-difference smoothness matrix D2 on quarterly flow levels (n_q - 2, n_q)
    D2 = np.zeros((n_q - 2, n_q), dtype=float)
    for i in range(n_q - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    H = 2.0 * (D2.T @ D2)

    # Exact annual-average flow constraint matrix C (n_years, n_q): mean of 4 quarters = Y_y
    C = np.zeros((n_years, n_q), dtype=float)
    for i in range(n_years):
        C[i, 4 * i : 4 * (i + 1)] = 0.25

    # Solve KKT system [[H, C^T], [C, 0]] [q; lambda] = [0; Y]
    kkt = np.block([[H, C.T], [C, np.zeros((n_years, n_years))]])
    rhs = np.concatenate([np.zeros(n_q), Y])
    sol = np.linalg.solve(kkt, rhs)
    q_lvl = sol[:n_q]
    assert np.all(q_lvl > 0), "Non-positive benchmarked quarterly GDP level"

    # Verify exact annual-flow growth preservation
    ann_check = q_lvl.reshape(n_years, 4).mean(axis=1)
    assert np.max(np.abs(ann_check - Y)) < 1e-9, "Annual flow benchmark constraint failed"

    q_periods = pd.period_range(f"{years[0]}Q1", f"{years[-1]}Q4", freq="Q")
    q_series = pd.Series(q_lvl, index=q_periods)
    return np.log(q_series).diff().reindex(q_index)


def to_quarterly_mean(s: pd.Series, min_obs: int = 3) -> pd.Series:
    q = s.copy()
    q.index = q.index.to_period("Q")
    grp = q.groupby(level=0)
    mean = grp.mean()
    cnt = grp.count()
    return mean.where(cnt >= min_obs)


def main() -> None:
    print("Fetching official external series...")
    meta: dict[str, object] = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {},
        "weights": {},
        "notes": [],
    }

    # 0. Verified 2007 UN Comtrade 6-partner export weights
    w6_comtrade, w6_cov, w6_src = fetch_comtrade_2007_weights()
    meta["weights"]["partners6_comtrade_2007"] = {
        "source": w6_src,
        "coverage_pct_of_chile_exports": w6_cov,
        "weights": w6_comtrade,
    }
    meta["weights"]["partners5_comtrade_2007"] = {
        "source": "UN_COMTRADE_2007_5_PARTNER",
        "coverage_pct_of_chile_exports": 49.67,
        "weights": VERIFIED_COMTRADE_2007_5,
    }
    meta["weights"]["partners6_high_china_sensitivity"] = {
        "source": "POST_2015_HIGH_CHINA_SENSITIVITY",
        "weights": HIGH_CHINA_SENSITIVITY_6,
    }
    print(f"  Comtrade 2007 6-partner weights ({w6_src}, cov={w6_cov}%): {w6_comtrade}")

    # 1. FRED monthly/daily/quarterly series
    fred_ids = {
        "copper_usd": "PCOPPUSDM",
        "brent_usd": "POILBREUSDM",
        "us_cpi": "CPIAUCSL",
        "us_real10y": "REAINTRATREARAT10Y",
        "vix": "VIXCLS",
        "us_gdp_lvl": "GDPC1",
        "ea_gdp_lvl": "CLVMNACSCAB1GQEA19",
        "jpn_gdp_lvl": "JPNRGDPEXP",
        "kor_gdp_lvl": "NGDPRSAXDCKRQ",
        "bra_gdp_lvl": "NGDPRSAXDCBRQ",
    }
    fred_raw: dict[str, pd.Series] = {}
    for key, sid in fred_ids.items():
        s = fetch_fred_series(sid)
        fred_raw[key] = s
        meta["sources"][key] = {
            "provider": "FRED",
            "series_id": sid,
            "start": str(s.index.min().date()),
            "end": str(s.index.max().date()),
            "n_obs": int(len(s)),
        }
        print(f"  FRED {sid:20s}: {s.index.min().date()} -> {s.index.max().date()} (n={len(s)})")

    # 2. BIS broad dollar
    bis_usd = fetch_bis_broad_dollar()
    meta["sources"]["bis_usd_broad"] = {
        "provider": "BIS",
        "series_id": "WS_EER/M.N.B.US",
        "start": str(bis_usd.index.min().date()),
        "end": str(bis_usd.index.max().date()),
        "n_obs": int(len(bis_usd)),
    }
    print(f"  BIS  M.N.B.US            : {bis_usd.index.min().date()} -> {bis_usd.index.max().date()} (n={len(bis_usd)})")

    # 3. DBnomics IMF CTOT
    imf_ctot = fetch_dbnomics_ctot()
    meta["sources"]["imf_ctot"] = {
        "provider": "DBnomics/IMF",
        "series_id": "IMF/PCTOT/M.CL.xm_gdp.R_FW_IX",
        "start": str(imf_ctot.index.min().date()),
        "end": str(imf_ctot.index.max().date()),
        "n_obs": int(len(imf_ctot)),
    }
    print(f"  IMF  PCTOT Chile         : {imf_ctot.index.min().date()} -> {imf_ctot.index.max().date()} (n={len(imf_ctot)})")

    # 4. OECD quarterly real GDP q/q (G20 + China + others)
    oecd_q = fetch_oecd_qna_growth(["G20", "CHN", "USA", "JPN", "KOR", "BRA"])
    meta["sources"]["oecd_qna_g20_chn"] = {
        "provider": "OECD SDMX",
        "dataset": "DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_G20",
        "columns": {
            c: {
                "start": str(oecd_q[c].first_valid_index()),
                "end": str(oecd_q[c].last_valid_index()),
                "n_obs": int(oecd_q[c].notna().sum()),
            }
            for c in oecd_q.columns
        },
    }
    for c in oecd_q.columns:
        print(f"  OECD QNA {c:16s}: {oecd_q[c].first_valid_index()} -> {oecd_q[c].last_valid_index()} (n={int(oecd_q[c].notna().sum())})")

    # 5. World Bank WDI annual growth (for pre-2011 China flow backfill & annual benchmark)
    wb_codes = ["CHN", "USA", "EMU", "JPN", "KOR", "BRA", "WLD"]
    wb_ann = fetch_wb_annual_gdp_growth(wb_codes)
    meta["sources"]["wb_wdi_annual"] = {
        "provider": "World Bank WDI",
        "indicator": "NY.GDP.MKTP.KD.ZG",
        "start": int(wb_ann.index.min()),
        "end": int(wb_ann.index.max()),
    }
    print(f"  WDI  Annual GDP growth   : {wb_ann.index.min()} -> {wb_ann.index.max()} ({len(wb_codes)} economies)")

    # Build clean quarterly index from 1995Q1 through 2026Q3
    q_idx = pd.period_range("1995Q1", "2026Q3", freq="Q")
    q = pd.DataFrame(index=q_idx)
    q.index.name = "trimestre"

    # Handle single missing Oct 2025 US CPI month (BLS federal shutdown gap) transparently
    us_cpi_m = fred_raw["us_cpi"].asfreq("MS")
    cpi_missing_2025 = us_cpi_m.loc["2025-01":"2026-06"][us_cpi_m.loc["2025-01":"2026-06"].isna()]
    if len(cpi_missing_2025) > 0:
        missing_dates = [str(d.date()) for d in cpi_missing_2025.index]
        meta["notes"].append(
            f"US CPI (CPIAUCSL) missing months {missing_dates} (BLS shutdown gap); "
            "linearly interpolated in log-CPI before quarterly averaging."
        )
        us_cpi_filled = np.exp(np.log(us_cpi_m).interpolate(method="linear", limit=2))
    else:
        us_cpi_filled = us_cpi_m

    # Monthly real copper & Brent deflated by US CPI (2018=100 base for readability)
    cpi_base = us_cpi_filled.loc["2018-01":"2018-12"].mean()
    cpi_idx = us_cpi_filled / cpi_base
    real_copper_m = (fred_raw["copper_usd"].asfreq("MS") / cpi_idx).dropna()
    real_brent_m = (fred_raw["brent_usd"].asfreq("MS") / cpi_idx).dropna()

    q["real_copper"] = to_quarterly_mean(real_copper_m, min_obs=3).reindex(q_idx)
    q["real_brent"] = to_quarterly_mean(real_brent_m, min_obs=3).reindex(q_idx)
    q["imf_ctot"] = to_quarterly_mean(imf_ctot, min_obs=3).reindex(q_idx)
    q["us_real10y"] = to_quarterly_mean(fred_raw["us_real10y"], min_obs=3).reindex(q_idx)
    q["bis_usd_broad"] = to_quarterly_mean(bis_usd, min_obs=3).reindex(q_idx)
    q["vix"] = to_quarterly_mean(fred_raw["vix"], min_obs=40).reindex(q_idx)

    # Quarterly real GDP log-changes for major partners
    q["g_usa"] = np.log(fred_raw["us_gdp_lvl"].to_period("Q")).diff().reindex(q_idx)
    q["g_emu"] = np.log(fred_raw["ea_gdp_lvl"].to_period("Q")).diff().reindex(q_idx)
    q["g_jpn"] = np.log(fred_raw["jpn_gdp_lvl"].to_period("Q")).diff().reindex(q_idx)
    q["g_kor"] = np.log(fred_raw["kor_gdp_lvl"].to_period("Q")).diff().reindex(q_idx)
    q["g_bra"] = np.log(fred_raw["bra_gdp_lvl"].to_period("Q")).diff().reindex(q_idx)

    # OECD G20 direct q/q log change (zero interpolation!)
    q["g_g20"] = np.log1p(oecd_q["G20"] / 100.0).reindex(q_idx) if "G20" in oecd_q.columns else np.nan

    # China quarterly real GDP log change: official OECD QNA from 2011Q1 onward,
    # spliced before 2011Q1 with Boot-Feibes-Lisman annual-flow benchmarked disaggregation of WDI
    # truncated strictly at 2010 (so zero post-2010 information leaks into the pre-2011 backfill).
    chn_wdi_q = annual_flow_benchmark_to_quarterly_log_diff(wb_ann["CHN"], start_year=1993, end_year=2010, q_index=q_idx)
    chn_oecd_q = np.log1p(oecd_q["CHN"] / 100.0).reindex(q_idx) if "CHN" in oecd_q.columns else pd.Series(np.nan, index=q_idx)
    q["g_chn"] = chn_oecd_q.combine_first(chn_wdi_q)
    q["g_chn_source"] = np.where(chn_oecd_q.notna(), "OECD_QNA", np.where(chn_wdi_q.notna(), "WDI_FLOW_BACKFILL", "MISSING"))
    meta["notes"].append(
        "China pre-2011 quarterly growth (1995Q2-2010Q4) is a retrospective annual-flow Boot-Feibes-Lisman "
        "backfill preserving exact WDI annual-average GDP growth, truncated at 2010; OECD QNA begins 2011Q1."
    )

    for col, oecd_code in [("g_usa", "USA"), ("g_jpn", "JPN"), ("g_kor", "KOR"), ("g_bra", "BRA")]:
        if oecd_code in oecd_q.columns:
            q[col] = q[col].combine_first(np.log1p(oecd_q[oecd_code] / 100.0).reindex(q_idx))

    def weighted_partner_growth(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
        col_map = {k: f"g_{k.lower()}" for k in weights}
        sub = df[list(col_map.values())]
        w = pd.Series({col_map[k]: v for k, v in weights.items()})
        valid = sub.notna().all(axis=1)
        out = sub.mul(w, axis=1).sum(axis=1)
        return out.where(valid)

    # Primary: verified 2007 UN Comtrade 6-partner weights (70.54% coverage)
    q["g_partners6"] = weighted_partner_growth(q, w6_comtrade)
    # Robustness 1: verified 2007 UN Comtrade 5-partner weights (49.67% coverage)
    q["g_partners5_2007"] = weighted_partner_growth(q, VERIFIED_COMTRADE_2007_5)
    # Robustness 2: post-2015 high-China weight sensitivity (China 35%)
    q["g_partners6_hi_chn"] = weighted_partner_growth(q, HIGH_CHINA_SENSITIVITY_6)

    wld_map = {pd.Period(f"{y}Q4", freq="Q"): v for y, v in wb_ann["WLD"].dropna().items()}
    q["wdi_world_ann_pct"] = pd.Series(wld_map).reindex(q_idx)

    out_df = q.copy()
    out_df.index = out_df.index.astype(str)
    out_df.to_csv(OUT_CSV)
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Quarterly External Dataset Summary ===")
    for col in ["real_copper", "real_brent", "imf_ctot", "us_real10y", "bis_usd_broad", "vix", "g_g20", "g_chn", "g_partners6"]:
        s = q[col].dropna()
        print(f"  {col:16s}: {s.index.min()} -> {s.index.max()} (n={len(s)})")
    print(f"  China splice check: 2010Q4={100*q.loc['2010Q4','g_chn']:.3f}%, 2011Q1={100*q.loc['2011Q1','g_chn']:.3f}%")
    print(f"Saved: {OUT_CSV.name} and {OUT_META.name}")


if __name__ == "__main__":
    main()
