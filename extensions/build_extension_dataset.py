#!/usr/bin/env python3
"""Download and harmonize public datasets (1926–2026) for Course Paper Extensions (E1 & E2):
1. FRED labor market & macro series:
   - IC4WSA (4-Week MA of Initial Claims, weekly -> monthly end-of-period)
   - CE16OV (Civilian Employment Level, LNS12000000, thousands)
   - LNS13026638 (Unemployment Level - Permanent Job Losers, thousands)
   - LNS13026637 (Unemployment Level - On Temporary Layoff, thousands)
   - JTSLDR (JOLTS Layoffs & Discharges Rate, %)
   - JTSQUR (JOLTS Quits Rate, %)
   - PCEPI (Personal Consumption Expenditures Chain-type Price Index)
2. Ken French Data Library:
   - F-F_Research_Data_Factors_CSV.zip (Mkt-RF, SMB, HML, RF)
   - F-F_Research_Data_5_Factors_2x3_CSV.zip (Mkt-RF, SMB, HML, RMW, CMA, RF)
   - F-F_Momentum_Factor_CSV.zip (Mom)
   - 17_Industry_Portfolios_CSV.zip
   - 30_Industry_Portfolios_CSV.zip
   - 25_Portfolios_5x5_CSV.zip
   - Portfolios_Formed_on_BETA_CSV.zip
3. Updated Welch-Goyal Monthly Predictors (goyal_welch_updated.xlsx, 1926–2025),
   matched to Schmidt's exact sign and transformation conventions.
"""

from __future__ import annotations

import io
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ORIG_DATA_DIR = BASE_DIR.parent / "original_package" / "replication_package" / "Data"


def fetch_bytes(url: str) -> bytes:
    res = subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "25", url],
        check=True,
        capture_output=True,
    )
    return res.stdout


def fetch_fred_series(series_id: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    raw = fetch_bytes(url).decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    date_col = df.columns[0]
    val_col = df.columns[1]
    df = df.rename(columns={date_col: "date", val_col: series_id})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def parse_french_monthly_table(zip_url: str, target_header_keyword: str | None = None) -> pd.DataFrame:
    """Extract the first value-weighted monthly table (YYYYMM rows) from a Ken French CSV zip."""
    zbytes = fetch_bytes(zip_url)
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        raw = zf.read(csv_names[0]).decode("latin-1")

    lines = [ln.rstrip("\r") for ln in raw.split("\n")]
    start_idx = 0
    if target_header_keyword:
        for idx, ln in enumerate(lines):
            if target_header_keyword.lower() in ln.lower():
                start_idx = idx
                break

    header_cols = None
    data_rows = []
    started = False
    for idx in range(start_idx, len(lines)):
        line = lines[idx].strip()
        if not line:
            if started and len(data_rows) > 10:
                break
            continue
        parts = [p.strip() for p in lines[idx].split(",")]
        first = parts[0]
        if first.isdigit() and len(first) == 6:
            if not started:
                # Previous non-empty line was header
                for back in range(idx - 1, max(-1, idx - 6), -1):
                    bparts = [p.strip() for p in lines[back].split(",")]
                    if len(bparts) == len(parts):
                        header_cols = ["yyyymm"] + [c if c else f"col_{j}" for j, c in enumerate(bparts[1:], 1)]
                        break
                if header_cols is None:
                    header_cols = ["yyyymm"] + [f"col_{j}" for j in range(1, len(parts))]
                started = True
            vals = [int(first)]
            for v in parts[1:]:
                try:
                    fv = float(v)
                    if fv <= -99.0:
                        fv = np.nan
                except ValueError:
                    fv = np.nan
                vals.append(fv)
            data_rows.append(vals)
        elif started:
            break

    df = pd.DataFrame(data_rows, columns=header_cols)
    df["year"] = df["yyyymm"] // 100
    df["month"] = df["yyyymm"] % 100
    return df


def load_updated_goyal_welch() -> pd.DataFrame:
    xlsx_path = DATA_DIR / "goyal_welch_updated.xlsx"
    if not xlsx_path.exists():
        xlsx_path.write_bytes(fetch_bytes("https://www.ivo-welch.org/research/goyal-welch-data.xlsx"))

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["Monthly"]
    rows = list(ws.iter_rows(values_only=True))
    headers = [str(h).strip() for h in rows[0]]
    df = pd.DataFrame(rows[1:], columns=headers)
    df["yyyymm"] = pd.to_numeric(df["yyyymm"], errors="coerce")
    df = df.dropna(subset=["yyyymm"]).copy()
    df["yyyymm"] = df["yyyymm"].astype(int)
    for c in df.columns:
        if c != "yyyymm":
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("yyyymm").reset_index(drop=True)
    df["year"] = df["yyyymm"] // 100
    df["month"] = df["yyyymm"] % 100
    df["moidx"] = df["year"] * 12 + df["month"]

    # Match exact conventions in Schmidt's GW_predictors.xlsx:
    # dp = ln(D12 / Index), dy = ln(D12 / lag(Index)), ep = ln(Index / E12) [note positive P/E log sign in Schmidt's file!]
    df["gw_dp"] = np.log(df["D12"] / df["Index"])
    df["gw_dy"] = np.log(df["D12"] / df["Index"].shift(1))
    df["gw_ep"] = np.log(df["Index"] / df["E12"])
    df["gw_svar"] = df["svar"]
    df["gw_bm"] = df["b/m"]
    df["gw_tbl"] = df["tbl"]
    df["gw_lty"] = df["lty"]
    df["gw_ltr"] = df["ltr"]
    df["gw_tms"] = df["lty"] - df["tbl"]
    df["gw_dfy"] = df["BAA"] - df["AAA"]
    df["gw_dfr"] = df["corpr"] - df["ltr"]
    df["gw_ntis"] = df["ntis"]
    df["gw_infl"] = df["infl"]

    # Stata tssmooth ma x_ma12 = x, window(12 0 0) -> mean of lags 1..12 (excluding current month 0)
    for col, out_col in [("gw_tbl", "gw_tbl_dt"), ("gw_lty", "gw_lty_dt"), ("gw_infl", "gw_infl_dt")]:
        ma12 = df[col].shift(1).rolling(12, min_periods=1).mean()
        df[out_col] = df[col] - ma12
    df["gw_tms_dt"] = df["gw_lty_dt"] - df["gw_tbl_dt"]

    keep = ["yyyymm", "year", "month", "moidx"] + [c for c in df.columns if c.startswith("gw_")]
    return df[keep]


def load_original_dmf_and_claims() -> pd.DataFrame:
    dmf = pd.read_csv(ORIG_DATA_DIR / "BLS_DMF_factor.csv")
    dmf.columns = [c.strip().lower() for c in dmf.columns]
    wb = openpyxl.load_workbook(ORIG_DATA_DIR / "factors_claims_monthly.xlsx", read_only=True, data_only=True)
    ws = wb["factors"]
    rows = list(ws.iter_rows(values_only=True))
    orig = pd.DataFrame(rows[1:], columns=[str(h).strip() for h in rows[0]])
    for c in orig.columns:
        orig[c] = pd.to_numeric(orig[c], errors="coerce")
    orig = orig.dropna(subset=["year", "month"]).copy()
    orig["year"] = orig["year"].astype(int)
    orig["month"] = orig["month"].astype(int)
    orig = orig[["year", "month", "initial_claims_ratio", "pce_deflator"]].rename(
        columns={
            "initial_claims_ratio": "orig_initial_claims_ratio",
            "pce_deflator": "orig_pce_deflator",
        }
    )
    dmf["year"] = dmf["year"].astype(int)
    dmf["month"] = dmf["month"].astype(int)
    return pd.merge(orig, dmf[["year", "month", "dmf_pca_ew"]], on=["year", "month"], how="outer")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] Fetching FRED labor market & macro series...")
    ic4wsa = fetch_fred_series("IC4WSA")
    ic4wsa["year"] = ic4wsa["date"].dt.year
    ic4wsa["month"] = ic4wsa["date"].dt.month
    # End-of-period monthly aggregation (exact match to Schmidt's Hamilton_Owyang_extended.xlsx)
    ic_mo = ic4wsa.groupby(["year", "month"], as_index=False)["IC4WSA"].last()

    fred_monthly = ic_mo
    for sid in ["CE16OV", "LNS13026638", "LNS13026637", "JTSLDR", "JTSQUR", "PCEPI"]:
        s_df = fetch_fred_series(sid)
        s_df["year"] = s_df["date"].dt.year
        s_df["month"] = s_df["date"].dt.month
        s_mo = s_df.groupby(["year", "month"], as_index=False)[sid].last()
        fred_monthly = pd.merge(fred_monthly, s_mo, on=["year", "month"], how="outer")

    fred_monthly = fred_monthly.sort_values(["year", "month"]).reset_index(drop=True)
    fred_monthly["moidx"] = fred_monthly["year"] * 12 + fred_monthly["month"]
    fred_monthly["lag_CE16OV"] = fred_monthly["CE16OV"].shift(1)

    # Exact formula from Hamilton_Owyang_extended.xlsx sheet 'initial_claims': 12 * IC4WSA_t / (CE16OV_{t-1} * 1000)
    fred_monthly["initial_claims_ratio_fred"] = (
        12.0 * fred_monthly["IC4WSA"] / (fred_monthly["lag_CE16OV"] * 1000.0)
    )
    # Permanent Job Losers vs Temporary Layoffs (% of lagged employment, annualized x100 or ratio)
    fred_monthly["perm_job_loss_ratio"] = fred_monthly["LNS13026638"] / fred_monthly["lag_CE16OV"]
    fred_monthly["temp_layoff_ratio"] = fred_monthly["LNS13026637"] / fred_monthly["lag_CE16OV"]
    fred_monthly["jolts_layoff_rate"] = fred_monthly["JTSLDR"] / 100.0
    fred_monthly["jolts_quit_rate"] = fred_monthly["JTSQUR"] / 100.0

    print("[2/4] Fetching Ken French factor & cross-sectional portfolio returns...")
    ff3 = parse_french_monthly_table(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
    ).rename(columns={"Mkt-RF": "mktmrf", "SMB": "smb", "HML": "hml", "RF": "rf"})

    ff5 = parse_french_monthly_table(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
    ).rename(columns={"RMW": "rmw", "CMA": "cma"})[["year", "month", "rmw", "cma"]]

    mom = parse_french_monthly_table(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"
    )
    mom_col = [c for c in mom.columns if c not in ("yyyymm", "year", "month")][0]
    mom = mom.rename(columns={mom_col: "mom"})[["year", "month", "mom"]]

    ind17 = parse_french_monthly_table(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/17_Industry_Portfolios_CSV.zip"
    )
    ind17.to_csv(DATA_DIR / "ff_17_industries.csv", index=False)

    ind30 = parse_french_monthly_table(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/30_Industry_Portfolios_CSV.zip"
    )
    ind30.to_csv(DATA_DIR / "ff_30_industries.csv", index=False)

    szbm25 = parse_french_monthly_table(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip"
    )
    szbm25.to_csv(DATA_DIR / "ff_25_size_bm.csv", index=False)

    beta_ports = parse_french_monthly_table(
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Portfolios_Formed_on_BETA_CSV.zip"
    )
    beta_ports.to_csv(DATA_DIR / "ff_beta_portfolios.csv", index=False)

    print("[3/4] Loading updated Welch-Goyal monthly predictors & original Schmidt benchmark...")
    gw = load_updated_goyal_welch()
    orig = load_original_dmf_and_claims()

    print("[4/4] Merging & verifying splicing accuracy against Schmidt (1967–2013)...")
    panel = pd.merge(gw, ff3[["year", "month", "mktmrf", "smb", "hml", "rf"]], on=["year", "month"], how="outer")
    panel = pd.merge(panel, ff5, on=["year", "month"], how="left")
    panel = pd.merge(panel, mom, on=["year", "month"], how="left")
    panel = pd.merge(
        panel,
        fred_monthly.drop(columns=["moidx"]),
        on=["year", "month"],
        how="outer",
    )
    panel = pd.merge(panel, orig, on=["year", "month"], how="left")
    panel = panel.sort_values(["year", "month"]).reset_index(drop=True)
    panel["yyyymm"] = panel["year"] * 100 + panel["month"]
    panel["moidx"] = panel["year"] * 12 + panel["month"]
    panel["quarter"] = (panel["month"] - 1) // 3 + 1

    # Splice initial_claims_ratio: use original through 2012-12 for exact in-sample continuity, FRED from 2013-01+
    # Also retain initial_claims_ratio_fred across the whole 1967-2026 period for full-vintage verification.
    panel["initial_claims_ratio"] = np.where(
        (panel["year"] <= 2012) & panel["orig_initial_claims_ratio"].notna(),
        panel["orig_initial_claims_ratio"],
        panel["initial_claims_ratio_fred"],
    )
    panel["log_claims_ratio"] = np.log(panel["initial_claims_ratio"])

    # Log returns matching Stata lines 93-99
    panel["log_mktmrf"] = np.log(1.0 + panel["mktmrf"] / 100.0)
    panel["log_smb"] = np.log(1.0 + panel["smb"] / 100.0)
    panel["log_hml"] = np.log(1.0 + panel["hml"] / 100.0)
    panel["log_dmf"] = np.log(1.0 + panel["dmf_pca_ew"])
    pce = panel["PCEPI"].combine_first(panel["orig_pce_deflator"])
    panel["log_real_mktmrf"] = panel["log_mktmrf"] - np.log(pce) + np.log(pce.shift(1))

    overlap = panel.dropna(subset=["orig_initial_claims_ratio", "initial_claims_ratio_fred"])
    corr = overlap["orig_initial_claims_ratio"].corr(overlap["initial_claims_ratio_fred"])
    max_diff = (overlap["orig_initial_claims_ratio"] - overlap["initial_claims_ratio_fred"]).abs().max()
    print(
        f"  -> Overlap verification (1967-02 to 2013-09, n={len(overlap)}): "
        f"corr = {corr:.6f}, max |orig - FRED| = {max_diff:.6f}"
    )

    valid_ret_claims = panel.dropna(subset=["initial_claims_ratio", "mktmrf"])
    print(
        f"  -> Extended monthly predictability sample: "
        f"{int(valid_ret_claims.yyyymm.iloc[0])} to {int(valid_ret_claims.yyyymm.iloc[-1])} "
        f"(N = {len(valid_ret_claims)} months vs. N = 552 in Schmidt Table 5)"
    )

    out_csv = DATA_DIR / "extended_monthly_panel.csv"
    panel.to_csv(out_csv, index=False)
    print(f"  -> Saved {out_csv} ({len(panel)} rows, {len(panel.columns)} cols)")
    print(
        f"  -> Saved Ken French portfolios: 17-Ind ({len(ind17)} rows), 30-Ind ({len(ind30)} rows), "
        f"25-SizeBM ({len(szbm25)} rows), Beta ({len(beta_ports)} rows)"
    )


if __name__ == "__main__":
    main()
