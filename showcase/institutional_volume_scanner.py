"""
Institutional Volume Scanner  v2
======================================================
Identifies major trend changes and high-conviction swing trades by
combining ATR-normalized price/volume breakouts with institutional
footprint metrics (ATS, Delivery %, 5D/20D Surges, CMF, Force Index,
1Y Binned POC, 200 SMA, RSI, ADX, Fisher(31), Persistence).

Also maintains a forward-only ₹50,000/trade Paper Trading Ledger tracking
INSTITUTIONAL BUY entries and INSTITUTIONAL SELL exits across daily runs.

Signal Taxonomy (4 Tiers):
  INSTITUTIONAL BUY  : Score >= 70, Buy-side, POC > 0, RSI 50-75, ADX >= 20, Turnover >= ₹2 Cr
  ACCUMULATE         : Score 45-69 (or high-score setups pending trend/RSI/ADX gate)
  INSTITUTIONAL SELL : Panic dump, Distribution, Bearish POC breakdown (< -5%), or RSI breakdown
  AVOID              : Score < 45, no upside, retail noise, or illiquid spike

Outputs:
  - outputs/buy_sell Signals/Institutional_Volume_Signals.csv
  - outputs/buy_sell Signals/Institutional_Volume_Paper_Ledger.csv
  - outputs/buy_sell Signals/.institutional_volume_paper_meta.json
  - outputs/buy_sell Signals/Institutional_Volume_Scanner.html  (2 Tabs)
  - docs/Trading_Depository/Strategies/Institutional_Volume_Records.md

Run via: scripts/run_institutional_volume.bat
"""

import io
import json
import math
import os
import sys
import webbrowser
from datetime import datetime

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from src.config import (
    RAW_DATA_PATH as DATA_PATH,
    WATCHLIST_PATH,
    OMNI_SCORE_PATH,
    BUY_SELL_DIR,
    RSI_BUY_MIN,
    ADX_THRESHOLD,
)
from src.core.indicators import calc_rsi, calc_adx, calc_atr

OUTPUT_PATH       = os.path.join(BUY_SELL_DIR, "Institutional_Volume_Scanner.html")
OUTPUT_CSV        = os.path.join(BUY_SELL_DIR, "Institutional_Volume_Signals.csv")
LEDGER_CSV        = os.path.join(BUY_SELL_DIR, "Institutional_Volume_Paper_Ledger.csv")
LEDGER_META       = os.path.join(BUY_SELL_DIR, ".institutional_volume_paper_meta.json")
OBSIDIAN_LOG_PATH = os.path.join(
    _ROOT, "docs", "Trading_Depository", "Strategies", "Institutional_Volume_Records.md"
)

PAPER_CAPITAL_PER_TRADE = 50000.0
RULE_VERSION = "FORWARD_2026_12_23_IVS_V2"
RSI_IVS_BUY_MIN = float(RSI_BUY_MIN)   # 50.0
RSI_IVS_BUY_MAX = 75.0
ADX_IVS_MIN     = float(ADX_THRESHOLD) # 20.0
MIN_BUY_TURNOVER_CR = 2.0
MIN_SCAN_TURNOVER_CR = 0.5
WARMUP_BARS = 35
POC_BINS = 40


# ─── DATA LOADERS ─────────────────────────────────────────────────────────────

def load_watchlist() -> set:
    """Load NSE, BOM, and unprefixed tickers from Watchlist.txt."""
    watchlist = set()
    if not os.path.exists(WATCHLIST_PATH):
        print(f"      WARNING: Watchlist not found ({WATCHLIST_PATH}). Scanning ALL stocks.")
        return watchlist
    with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sym = line.split(":", 1)[1].strip() if ":" in line else line
            if sym:
                watchlist.add(sym)
    return watchlist


def load_raw_bhavcopy(watchlist: set) -> pd.DataFrame:
    """Load and sanitize Raw_Master_Data.csv (trim strings, filter SERIES, dedupe)."""
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["DATE1"] = pd.to_datetime(df["DATE1"], errors="coerce")
    df = df.dropna(subset=["SYMBOL", "DATE1"]).copy()
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()

    if "SERIES" in df.columns:
        df["SERIES"] = df["SERIES"].fillna("").astype(str).str.strip()
        df = df[df["SERIES"].isin(["EQ", "BE", "BZ", "SM", "ST", ""])]

    if watchlist:
        df = df[df["SYMBOL"].isin(watchlist)]

    num_cols = [
        "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
        "TTL_TRD_QNTY", "NO_OF_TRADES", "DELIV_PER", "TURNOVER_LACS",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["CLOSE_PRICE"])
    df = df.sort_values(["SYMBOL", "DATE1"]).drop_duplicates(subset=["SYMBOL", "DATE1"], keep="last")
    return df


def load_sector_map() -> dict:
    """Optional Sector lookup from Omni_Risk_Scored_Output.csv."""
    if not os.path.exists(OMNI_SCORE_PATH):
        return {}
    try:
        omni = pd.read_csv(OMNI_SCORE_PATH)
        sym_col = "TradingView Symbol" if "TradingView Symbol" in omni.columns else "Symbol"
        if sym_col not in omni.columns:
            return {}
        sector_col = next((c for c in ["Sector", "Industry", "sector"] if c in omni.columns), None)
        if not sector_col:
            return {}
        syms = omni[sym_col].astype(str).str.replace("NSE:", "", regex=False).str.strip()
        sectors = omni[sector_col].fillna("—").astype(str).str.strip()
        return dict(zip(syms, sectors))
    except Exception:
        return {}


# ─── INDICATOR ENGINE ─────────────────────────────────────────────────────────

def compute_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def compute_di(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    """Wilder-smoothed +DI / -DI matching src.core.indicators.calc_adx."""
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    up = high.diff()
    dn = -low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=close.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=close.index)
    alpha = 1.0 / period
    trs = tr.ewm(alpha=alpha, adjust=False).mean()
    eps = 1e-10
    pdi = 100.0 * pdm.ewm(alpha=alpha, adjust=False).mean() / (trs + eps)
    ndi = 100.0 * ndm.ewm(alpha=alpha, adjust=False).mean() / (trs + eps)
    return pdi, ndi


def compute_ehlers_fisher(high: pd.Series, low: pd.Series, period: int = 31) -> pd.Series:
    """Ehlers Fisher Transform using HL2 midpoint and proper recursive smoothing."""
    hl2 = (high + low) / 2.0
    hh = hl2.rolling(period, min_periods=max(5, period // 2)).max()
    ll = hl2.rolling(period, min_periods=max(5, period // 2)).min()
    rng = (hh - ll).replace(0, np.nan)
    norm = ((hl2 - ll) / rng).fillna(0.5)

    n = len(hl2)
    value = np.zeros(n, dtype=float)
    fisher = np.zeros(n, dtype=float)
    norm_arr = norm.to_numpy(dtype=float)

    for i in range(1, n):
        v = 0.66 * (norm_arr[i] - 0.5) + 0.67 * value[i - 1]
        v = max(-0.999, min(0.999, v))
        value[i] = v
        fisher[i] = 0.5 * math.log((1.0 + v) / (1.0 - v)) + 0.5 * fisher[i - 1]

    return pd.Series(fisher, index=high.index)


def compute_binned_poc(closes: pd.Series, volumes: pd.Series, n_bins: int = POC_BINS) -> float:
    """Volume-profile Point of Control using equal-width price bins over trailing 1Y."""
    tail_c = closes.iloc[-252:] if len(closes) > 252 else closes
    tail_v = volumes.iloc[-252:] if len(volumes) > 252 else volumes
    if tail_c.empty:
        return float("nan")
    c_min = float(tail_c.min())
    c_max = float(tail_c.max())
    if not np.isfinite(c_min) or not np.isfinite(c_max) or c_max <= c_min:
        return float(tail_c.iloc[-1])

    edges = np.linspace(c_min, c_max, n_bins + 1)
    hist, _ = np.histogram(tail_c.to_numpy(dtype=float), bins=edges, weights=tail_v.fillna(0).to_numpy(dtype=float))
    best_idx = int(np.argmax(hist))
    return float((edges[best_idx] + edges[best_idx + 1]) / 2.0)


def evaluate_symbol_history(grp: pd.DataFrame) -> pd.DataFrame:
    """
    Compute full indicator history, conviction score, and signal tier per bar
    for a single symbol (used for both latest snapshot and forward paper ledger).
    """
    df = grp.sort_values("DATE1").reset_index(drop=True).copy()
    close = df["CLOSE_PRICE"].astype(float)
    prev_close = close.shift(1)
    high = df["HIGH_PRICE"].astype(float)
    low = df["LOW_PRICE"].astype(float)
    vol = df["TTL_TRD_QNTY"].fillna(0.0).astype(float)
    trades = df["NO_OF_TRADES"].fillna(1.0).astype(float) if "NO_OF_TRADES" in df.columns else pd.Series(1.0, index=df.index)
    deliv = df["DELIV_PER"].fillna(0.0).astype(float) if "DELIV_PER" in df.columns else pd.Series(0.0, index=df.index)

    if "TURNOVER_LACS" in df.columns and df["TURNOVER_LACS"].notna().any():
        turnover_cr = df["TURNOVER_LACS"].fillna(0.0).astype(float) / 100.0
    else:
        turnover_cr = (close * vol) / 1e7

    price_gain = (close - prev_close) / prev_close.replace(0, np.nan) * 100.0

    # Shifted ATR-14 prevents lookahead bias on today's breakout magnitude
    atr_raw = calc_atr(high, low, close, 14, method="rolling")
    atr_14_prev = atr_raw.shift(1)
    atr_pct = (atr_14_prev / prev_close.replace(0, np.nan) * 100.0).fillna(2.0)

    # ── Volume Surge Breakdown (1D / 5D / 20D) ──
    vol_1d_surge  = vol / vol.shift(1).replace(0, np.nan)
    vol_5d_avg    = vol.rolling(5, min_periods=3).mean().shift(1)
    vol_20d_avg   = vol.rolling(20, min_periods=10).mean().shift(1)
    vol_5d_surge  = vol / vol_5d_avg.replace(0, np.nan)
    vol_20d_surge = vol / vol_20d_avg.replace(0, np.nan)
    vol_5d_20d    = vol_5d_avg / vol_20d_avg.replace(0, np.nan)
    max_vol_surge = pd.concat([vol_1d_surge, vol_5d_surge, vol_20d_surge], axis=1).max(axis=1)

    # ── ATS Surge Breakdown (5D / 20D) ──
    ats           = vol / trades.replace(0, 1.0)
    ats_5d_avg    = ats.rolling(5, min_periods=3).mean().shift(1)
    ats_20d_avg   = ats.rolling(20, min_periods=10).mean().shift(1)
    ats_5d_surge  = ats / ats_5d_avg.replace(0, np.nan)
    ats_20d_surge = ats / ats_20d_avg.replace(0, np.nan)
    max_ats_surge = pd.concat([ats_5d_surge, ats_20d_surge], axis=1).max(axis=1)

    # ── Delivery Surge Breakdown (5D / 20D) ──
    deliv_5d_avg  = deliv.rolling(5, min_periods=3).mean().shift(1)
    deliv_20d_avg = deliv.rolling(20, min_periods=10).mean().shift(1)
    deliv_5d_srg  = deliv / deliv_5d_avg.replace(0, np.nan)
    deliv_20d_srg = deliv / deliv_20d_avg.replace(0, np.nan)

    # ── Institutional Persistence (5D Count: Green + Vol>=1.5x + Deliv>=45%) ──
    acc_day = ((close > prev_close) & (vol_20d_surge >= 1.5) & (deliv >= 45.0)).astype(int)
    persist_5d = acc_day.rolling(5, min_periods=1).sum()

    # ── Buying Pressure: Close Position, CMF-14, Normalized EFI-13 ──
    day_range = (high - low).replace(0, np.nan)
    close_pos = ((close - low) / day_range).fillna(0.5)
    mf_mult = (((close - low) - (high - close)) / day_range).fillna(0.0)
    cmf_14 = (mf_mult * vol).rolling(14, min_periods=7).sum() / vol.rolling(14, min_periods=7).sum().replace(0, np.nan)
    cmf_14 = cmf_14.fillna(0.0)

    fi_raw = (close - prev_close) * vol
    efi_13 = compute_ema(fi_raw, 13)
    efi_std = efi_13.rolling(60, min_periods=20).std()
    efi_norm = np.tanh(efi_13 / efi_std.replace(0, np.nan)).fillna(0.0)

    # ── Centralized Indicators: RSI-14, ADX-14 (+DI/-DI), Fisher(31) ──
    rsi_14 = calc_rsi(close, 14).fillna(50.0)
    adx_14 = calc_adx(high, low, close, 14).fillna(20.0)
    plus_di, minus_di = compute_di(high, low, close, 14)
    fisher_31 = compute_ehlers_fisher(high, low, 31)

    # ── Trend Regime: EMA(9-31), 200 SMA, 20D Breakout, 52W Range ──
    ema_9 = compute_ema(close, 9)
    ema_31 = compute_ema(close, 31)
    ema_diff = ema_9 - ema_31

    sma_200 = close.rolling(200, min_periods=50).mean()
    sma_200_dev = ((close - sma_200) / sma_200.replace(0, np.nan) * 100.0)

    high_20d = high.rolling(20, min_periods=5).max().shift(1)
    brk_20d = close > high_20d

    high_52w = high.rolling(252, min_periods=20).max()
    low_52w = low.rolling(252, min_periods=20).min()
    rng_52w = (high_52w - low_52w).replace(0, np.nan)
    pos_52w = ((close - low_52w) / rng_52w * 100.0).clip(0, 100).fillna(50.0)

    # ── 1Y Binned POC (computed cleanly on full trailing 252 bars for latest; rolling fallback) ──
    poc_val = compute_binned_poc(close, vol, POC_BINS)
    poc_series = pd.Series(poc_val, index=df.index)
    poc_dev = ((close - poc_series) / poc_series.replace(0, np.nan) * 100.0).fillna(0.0)

    # ── Vectorized Conviction Score (upside price credit only — fixes red-day inflation) ──
    upside_atr_mult = price_gain.clip(lower=0.0) / atr_pct.clip(lower=0.3)
    price_score = (upside_atr_mult / 3.0).clip(0.0, 1.0) * 100.0
    vol_score   = np.sqrt(max_vol_surge.fillna(0.0).clip(lower=0.0) / 15.0).clip(0.0, 1.0) * 100.0
    ats_score   = (max_ats_surge.fillna(0.0).clip(lower=0.0) / 5.0).clip(0.0, 1.0) * 100.0
    deliv_score = (deliv.clip(lower=0.0) / 50.0).clip(0.0, 1.0) * 100.0
    cmf_score   = ((cmf_14 + 1.0) / 2.0 * 100.0).clip(0.0, 100.0)
    efi_score   = ((efi_norm + 1.0) / 2.0 * 100.0).clip(0.0, 100.0)

    raw_score = (
        price_score * 0.25 + vol_score * 0.25
        + ats_score * 0.15 + deliv_score * 0.15
        + cmf_score * 0.10 + efi_score * 0.10
    )
    cp_mult = np.where(close_pos < 0.35, 0.70, np.where(close_pos > 0.70, 1.15, 1.00))
    final_score = (raw_score * cp_mult).clip(0.0, 100.0)
    buy_side = (close_pos >= 0.50) & (cmf_14 >= -0.05) & (efi_norm >= 0.0)

    # ── Assign columns ──
    df["PRICE_GAIN"]    = price_gain
    df["ATR_14"]        = atr_raw
    df["ATR_PCT"]       = atr_pct
    df["ATR_MULT"]      = price_gain.abs() / atr_pct.clip(lower=0.1)
    df["TURNOVER_CR"]   = turnover_cr
    df["VOL_5D_SURGE"]  = vol_5d_surge
    df["VOL_20D_SURGE"] = vol_20d_surge
    df["VOL_5D_20D"]    = vol_5d_20d
    df["MAX_VOL_SURGE"] = max_vol_surge
    df["ATS_5D_SURGE"]  = ats_5d_surge
    df["ATS_20D_SURGE"] = ats_20d_surge
    df["MAX_ATS_SURGE"] = max_ats_surge
    df["DELIV_PER"]     = deliv
    df["DELIV_5D_SRG"]  = deliv_5d_srg
    df["DELIV_20D_SRG"] = deliv_20d_srg
    df["PERSIST_5D"]    = persist_5d
    df["CLOSE_POS"]     = close_pos
    df["CMF_14"]        = cmf_14
    df["EFI_NORM"]      = efi_norm
    df["RSI_14"]        = rsi_14
    df["ADX_14"]        = adx_14
    df["PLUS_DI"]       = plus_di.fillna(20.0)
    df["MINUS_DI"]      = minus_di.fillna(20.0)
    df["FISHER_31"]     = fisher_31
    df["EMA_DIFF"]      = ema_diff
    df["SMA_200"]       = sma_200
    df["SMA_200_DEV"]   = sma_200_dev
    df["BRK_20D"]       = brk_20d
    df["POS_52W"]       = pos_52w
    df["POC"]           = poc_series
    df["POC_DEV"]       = poc_dev
    df["SL_ATR"]        = close - 1.5 * atr_raw.fillna(close * 0.02)
    df["SCORE"]         = final_score.round(1)
    df["BUY_SIDE"]      = buy_side

    # Classify Signal & Context for every row
    tiers, contexts = [], []
    for _, r in df.iterrows():
        t, c = classify_signal_row(r)
        tiers.append(t)
        contexts.append(c)
    df["SIGNAL"] = tiers
    df["CONTEXT"] = contexts
    return df


def classify_signal_row(r: pd.Series) -> tuple:
    gain      = float(r["PRICE_GAIN"]) if pd.notna(r["PRICE_GAIN"]) else 0.0
    vol_surge = float(r["MAX_VOL_SURGE"]) if pd.notna(r["MAX_VOL_SURGE"]) else 0.0
    ats_surge = float(r["MAX_ATS_SURGE"]) if pd.notna(r["MAX_ATS_SURGE"]) else 0.0
    deliv     = float(r["DELIV_PER"]) if pd.notna(r["DELIV_PER"]) else 0.0
    score     = float(r["SCORE"]) if pd.notna(r["SCORE"]) else 0.0
    buy_side  = bool(r["BUY_SIDE"])
    cp        = float(r["CLOSE_POS"]) if pd.notna(r["CLOSE_POS"]) else 0.5
    cmf       = float(r["CMF_14"]) if pd.notna(r["CMF_14"]) else 0.0
    poc_dev   = float(r["POC_DEV"]) if pd.notna(r["POC_DEV"]) else 0.0
    rsi       = float(r["RSI_14"]) if pd.notna(r["RSI_14"]) else 50.0
    adx       = float(r["ADX_14"]) if pd.notna(r["ADX_14"]) else 20.0
    ema_diff  = float(r["EMA_DIFF"]) if pd.notna(r["EMA_DIFF"]) else 0.0
    turn_cr   = float(r["TURNOVER_CR"]) if pd.notna(r["TURNOVER_CR"]) else 0.0

    # ── SELL RULES (Fixed blind POC trigger — requires bearish confirmation) ──
    if gain < -8.0 and vol_surge >= 8.0:
        return "INSTITUTIONAL SELL", "Panic / Inst. Dumping"
    if gain < -3.0 and vol_surge >= 3.0:
        if cp < 0.35 and cmf <= 0.0:
            return "INSTITUTIONAL SELL", "Distribution Signal"
        return "AVOID", "Sell-side pressure"
    if poc_dev <= -5.0 and gain < 0 and (cmf <= 0.0 or rsi < 45.0 or ema_diff < 0):
        return "INSTITUTIONAL SELL", "Bearish < -5% Below POC"
    if gain < -2.0 and rsi < 38.0 and vol_surge >= 2.0:
        return "INSTITUTIONAL SELL", "Momentum Breakdown (RSI<38)"

    # ── BASIC FILTERS ──
    if gain <= 0:
        return "AVOID", "No price action"
    if turn_cr < MIN_SCAN_TURNOVER_CR:
        return "AVOID", f"Low Liquidity (<₹{MIN_SCAN_TURNOVER_CR:.1f} Cr)"
    if 0 < deliv < 15.0 and vol_surge >= 5.0:
        return "AVOID", "Retail Noise — Low Delivery"

    # ── BUY RULES (Strict Momentum + Trend + Liquidity Gates) ──
    rsi_ok = RSI_IVS_BUY_MIN <= rsi <= RSI_IVS_BUY_MAX
    adx_ok = adx >= ADX_IVS_MIN
    liq_ok = turn_cr >= MIN_BUY_TURNOVER_CR

    if score >= 70.0 and buy_side and poc_dev > 0 and rsi_ok and adx_ok and liq_ok:
        if gain >= 10.0 and vol_surge >= 10.0:
            tag = "10x Extreme Anomaly"
        elif gain >= 8.0 and vol_surge >= 8.0:
            tag = "Extreme Inst. Buying"
        elif gain >= 5.0 and ats_surge >= 2.0 and deliv >= 50.0:
            tag = "Stealth Smart Money"
        else:
            tag = "Strong Inst. Conviction"
        return "INSTITUTIONAL BUY", tag

    # High score but waiting on one of the strict gates -> keep visible in ACCUMULATE
    if score >= 45.0:
        if score >= 70.0 and buy_side:
            if not rsi_ok:
                tag = f"Wait RSI ({rsi:.0f})"
            elif not adx_ok:
                tag = f"Weak ADX ({adx:.0f})"
            elif poc_dev <= 0:
                tag = "Below 1Y POC"
            else:
                tag = "Low Turnover (<₹2 Cr)"
        elif ats_surge >= 2.0 and deliv >= 50.0:
            tag = "Inst. Accumulation"
        elif vol_surge >= 3.0 and ats_surge >= 1.5:
            tag = "Developing Breakout"
        elif ats_surge >= 1.5 and deliv >= 40.0:
            tag = "Stealth Accumulation"
        else:
            tag = "Watchlist Setup"
        return "ACCUMULATE", tag

    return "AVOID", "Low institutional conviction"


# ─── PAPER TRADING LEDGER ENGINE (Forward-Only, ₹50,000 / Trade) ─────────────

def _load_ledger_meta() -> dict:
    if os.path.exists(LEDGER_META):
        try:
            with open(LEDGER_META, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_ledger_meta(last_date_str: str, start_date_str: str = ""):
    payload = {"rule_version": RULE_VERSION, "last_processed_date": last_date_str}
    if start_date_str:
        payload["start_date"] = start_date_str
    with open(LEDGER_META, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def update_paper_ledger(evaluated_frames: list, latest_prices: dict, latest_date_map: dict, latest_sl_map: dict) -> tuple:
    """
    Forward-only ₹50,000/trade Paper Trading Engine.
    On first run, starts cleanly from the latest Bhavcopy bar (no historical seeding).
    On subsequent daily runs, processes only bars with DATE1 > last_processed_date.

    Entry: INSTITUTIONAL BUY (no open position in that symbol) -> ₹50,000 allocation.
    Exit : INSTITUTIONAL SELL (when an OPEN position exists in that symbol).
    """
    meta = _load_ledger_meta()
    reuse_existing = (
        os.path.exists(LEDGER_CSV)
        and meta.get("rule_version") == RULE_VERSION
        and bool(meta.get("last_processed_date"))
    )

    global_latest_dt = (
        max(latest_date_map.values())
        if latest_date_map
        else pd.Timestamp.today().normalize()
    )

    trades = []
    last_processed_dt = pd.Timestamp.min
    start_date_str = global_latest_dt.strftime("%Y-%m-%d")
    if reuse_existing:
        existing_df = pd.read_csv(LEDGER_CSV)
        trades = existing_df.to_dict(orient="records")
        last_processed_dt = pd.to_datetime(meta["last_processed_date"])
        start_date_str = meta.get("start_date", start_date_str)

    events = []
    for sym_df in evaluated_frames:
        if len(sym_df) < WARMUP_BARS:
            continue
        post = sym_df.iloc[WARMUP_BARS - 1:]
        if reuse_existing:
            post = post[post["DATE1"] > last_processed_dt]
        else:
            post = post[post["DATE1"] >= global_latest_dt]

        sig_rows = post[post["SIGNAL"].isin(["INSTITUTIONAL BUY", "INSTITUTIONAL SELL"])]
        for _, r in sig_rows.iterrows():
            events.append({
                "date":   r["DATE1"],
                "symbol": str(r["SYMBOL"]),
                "close":  float(r["CLOSE_PRICE"]),
                "score":  round(float(r["SCORE"]), 1) if pd.notna(r["SCORE"]) else 0.0,
                "rsi":    round(float(r["RSI_14"]), 1) if pd.notna(r["RSI_14"]) else None,
                "adx":    round(float(r["ADX_14"]), 1) if pd.notna(r["ADX_14"]) else None,
                "sl":     round(float(r["SL_ATR"]), 2) if pd.notna(r["SL_ATR"]) else None,
                "sig":    f"{r['SIGNAL']} ({r['CONTEXT']})",
                "tier":   str(r["SIGNAL"]),
            })

    events.sort(key=lambda e: (e["date"], e["symbol"]))
    open_idx = {t["Symbol"]: i for i, t in enumerate(trades) if t.get("Status") == "OPEN"}
    next_id = len(trades) + 1

    for ev in events:
        sym = ev["symbol"]
        dt_str = ev["date"].strftime("%Y-%m-%d")
        px = ev["close"]

        if ev["tier"] == "INSTITUTIONAL BUY" and sym not in open_idx and px > 0:
            shares = max(1, int(PAPER_CAPITAL_PER_TRADE // px))
            deployed = round(shares * px, 2)
            trades.append({
                "Trade_ID":      next_id,
                "Symbol":        sym,
                "Status":        "OPEN",
                "Entry_Date":    dt_str,
                "Entry_Price":   round(px, 2),
                "SL_ATR":        ev["sl"],
                "Shares":        shares,
                "Capital_Rs":    deployed,
                "Entry_Signal":  ev["sig"],
                "Entry_Score":   ev["score"],
                "Entry_RSI":     ev["rsi"],
                "Entry_ADX":     ev["adx"],
                "Exit_Date":     "",
                "Exit_Price":    np.nan,
                "Exit_Signal":   "",
                "Current_Price": round(px, 2),
                "Current_Value": deployed,
                "Holding_Days":  0,
                "PnL_Rs":        0.0,
                "PnL_Pct":       0.0,
            })
            open_idx[sym] = len(trades) - 1
            next_id += 1

        elif ev["tier"] == "INSTITUTIONAL SELL" and sym in open_idx:
            idx = open_idx.pop(sym)
            t = trades[idx]
            entry_px = float(t["Entry_Price"])
            shares = int(t["Shares"])
            days = max(0, (ev["date"] - pd.to_datetime(t["Entry_Date"])).days)
            pnl_rs = round((px - entry_px) * shares, 2)
            pnl_pct = round(((px / entry_px) - 1.0) * 100.0, 2) if entry_px > 0 else 0.0

            t["Status"]        = "CLOSED"
            t["Exit_Date"]     = dt_str
            t["Exit_Price"]    = round(px, 2)
            t["Exit_Signal"]   = ev["sig"]
            t["Current_Price"] = round(px, 2)
            t["Current_Value"] = round(px * shares, 2)
            t["Holding_Days"]  = days
            t["PnL_Rs"]        = pnl_rs
            t["PnL_Pct"]       = pnl_pct

    # Refresh Mark-to-Market on OPEN trades
    for t in trades:
        if t.get("Status") == "OPEN":
            sym = t["Symbol"]
            cmp = latest_prices.get(sym, float(t["Entry_Price"]))
            last_dt = latest_date_map.get(sym, global_latest_dt)
            entry_px = float(t["Entry_Price"])
            shares = int(t["Shares"])
            t["Current_Price"] = round(cmp, 2)
            t["Current_Value"] = round(cmp * shares, 2)
            t["Holding_Days"]  = max(0, (last_dt - pd.to_datetime(t["Entry_Date"])).days)
            t["PnL_Rs"]        = round((cmp - entry_px) * shares, 2)
            t["PnL_Pct"]       = round(((cmp / entry_px) - 1.0) * 100.0, 2) if entry_px > 0 else 0.0
            if not t.get("SL_ATR") and sym in latest_sl_map:
                t["SL_ATR"] = latest_sl_map[sym]

    cols = [
        "Trade_ID", "Symbol", "Status", "Entry_Date", "Entry_Price", "SL_ATR", "Shares",
        "Capital_Rs", "Entry_Signal", "Entry_Score", "Entry_RSI", "Entry_ADX",
        "Exit_Date", "Exit_Price", "Exit_Signal", "Current_Price", "Current_Value",
        "Holding_Days", "PnL_Rs", "PnL_Pct",
    ]
    ledger_df = pd.DataFrame(trades, columns=cols)
    os.makedirs(BUY_SELL_DIR, exist_ok=True)
    ledger_df.to_csv(LEDGER_CSV, index=False)

    if latest_date_map:
        _save_ledger_meta(global_latest_dt.strftime("%Y-%m-%d"), start_date_str)

    closed_df = ledger_df[ledger_df["Status"] == "CLOSED"] if not ledger_df.empty else pd.DataFrame()
    open_df   = ledger_df[ledger_df["Status"] == "OPEN"]   if not ledger_df.empty else pd.DataFrame()

    n_closed = len(closed_df)
    n_open   = len(open_df)
    n_wins   = int((closed_df["PnL_Rs"] > 0).sum()) if n_closed > 0 else 0
    n_losses = n_closed - n_wins
    win_rate = round((n_wins / n_closed) * 100.0, 1) if n_closed > 0 else 0.0

    gross_profit = float(closed_df.loc[closed_df["PnL_Rs"] > 0, "PnL_Rs"].sum()) if n_closed > 0 else 0.0
    gross_loss   = float(abs(closed_df.loc[closed_df["PnL_Rs"] < 0, "PnL_Rs"].sum())) if n_closed > 0 else 0.0
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.99 if gross_profit > 0 else 0.0)

    realized_pnl   = round(float(closed_df["PnL_Rs"].sum()), 2) if n_closed > 0 else 0.0
    unrealized_pnl = round(float(open_df["PnL_Rs"].sum()), 2)   if n_open > 0 else 0.0
    total_pnl      = round(realized_pnl + unrealized_pnl, 2)
    open_capital   = round(float(open_df["Capital_Rs"].sum()), 2) if n_open > 0 else 0.0
    closed_capital = round(float(closed_df["Capital_Rs"].sum()), 2) if n_closed > 0 else 0.0
    realized_roi   = round((realized_pnl / closed_capital) * 100.0, 2) if closed_capital > 0 else 0.0

    avg_closed_pct = round(float(closed_df["PnL_Pct"].mean()), 2) if n_closed > 0 else 0.0
    avg_hold_days  = round(float(closed_df["Holding_Days"].mean()), 1) if n_closed > 0 else 0.0
    best_pct       = round(float(closed_df["PnL_Pct"].max()), 2) if n_closed > 0 else 0.0
    worst_pct      = round(float(closed_df["PnL_Pct"].min()), 2) if n_closed > 0 else 0.0

    curve = []
    if n_closed > 0:
        cum = 0.0
        for _, r in closed_df.sort_values("Exit_Date").iterrows():
            cum += float(r["PnL_Rs"])
            curve.append({"date": str(r["Exit_Date"]), "cum_pnl": round(cum, 2), "sym": str(r["Symbol"])})

    summary = {
        "start_date":      start_date_str,
        "last_date":       global_latest_dt.strftime("%Y-%m-%d"),
        "total_trades":    len(ledger_df),
        "open_trades":     n_open,
        "closed_trades":   n_closed,
        "wins":            n_wins,
        "losses":          n_losses,
        "win_rate":        win_rate,
        "profit_factor":   profit_factor,
        "realized_pnl":    realized_pnl,
        "unrealized_pnl":  unrealized_pnl,
        "total_pnl":       total_pnl,
        "open_capital":    open_capital,
        "closed_capital":  closed_capital,
        "realized_roi":    realized_roi,
        "avg_closed_pct":  avg_closed_pct,
        "avg_hold_days":   avg_hold_days,
        "best_pct":        best_pct,
        "worst_pct":       worst_pct,
        "curve":           curve,
    }
    return ledger_df, summary


# ─── HTML GENERATION (2 Tabs: Scanner + ₹50K Paper Trading) ───────────────────

def _jn(v, decimals=2, fallback=0):
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return fallback
        return round(f, decimals)
    except (TypeError, ValueError):
        return fallback


def build_html(
    df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    ps: dict,
    scan_date: str,
    data_date: str,
    total_scanned: int,
) -> str:
    counts = {
        t: int((df["Signal"] == t).sum()) if not df.empty else 0
        for t in ["INSTITUTIONAL BUY", "ACCUMULATE", "INSTITUTIONAL SELL", "AVOID"]
    }

    sectors = sorted({str(s) for s in df["Sector"].dropna().unique() if str(s) not in ("", "—")}) if not df.empty else []
    sector_options = '<option value="ALL">All Sectors</option>' + "".join(
        f'<option value="{s}">{s}</option>' for s in sectors
    )

    records = []
    for _, r in df.iterrows():
        fish_f = _jn(r.get("Fisher(31)", 0), 2)
        if fish_f > 2.0:    fish_lbl = "Extreme OB"
        elif fish_f > 1.0:  fish_lbl = "Overbought"
        elif fish_f < -2.0: fish_lbl = "Extreme OS"
        elif fish_f < -1.0: fish_lbl = "Oversold"
        else:               fish_lbl = "Neutral"

        records.append({
            "sym":      str(r["Symbol"]),
            "sector":   str(r["Sector"]),
            "close":    _jn(r["Close"], 2),
            "sl_atr":   _jn(r["SL (1.5xATR)"], 2),
            "poc":      _jn(r["POC"], 2),
            "poc_dev":  _jn(r["POC Dev%"], 2),
            "sma200_d": _jn(r["200SMA Dev%"], 1),
            "ema_diff": _jn(r["EMA(9-31)"], 2),
            "gain":     _jn(r["Gain%"], 2),
            "turn_cr":  _jn(r["Turnover Cr"], 2),
            "atr_pct":  _jn(r["ATR%"], 2),
            "atr_mult": _jn(r["ATR Mult"], 1),
            "signal":   str(r["Signal"]),
            "context":  str(r["Context"]),
            "score":    _jn(r["Score"], 1),
            "buy_side": bool(r["Buy Side"]),
            "cp":       _jn(r["Close Position"], 2),
            "vol":      _jn(r["Vol Surge"], 1),
            "vol_5d":   _jn(r["Vol 5D Srg"], 1),
            "vol_20d":  _jn(r["Vol 20D Srg"], 1),
            "ats":      _jn(r["ATS Surge"], 1),
            "ats_5d":   _jn(r["ATS 5D Srg"], 1),
            "ats_20d":  _jn(r["ATS 20D Srg"], 1),
            "deliv":    _jn(r["Delivery%"], 1),
            "deliv_5d": _jn(r["Deliv 5D Srg"], 2),
            "deliv_20d":_jn(r["Deliv 20D Srg"], 2),
            "persist":  int(r["Persist 5D"]),
            "cmf":      _jn(r["CMF"], 3),
            "rsi":      _jn(r["RSI"], 1, 50),
            "adx":      _jn(r["ADX"], 1, 20),
            "pdi":      _jn(r["+DI"], 1, 20),
            "mdi":      _jn(r["-DI"], 1, 20),
            "fisher":   fish_f,
            "fisher_lbl": fish_lbl,
            "brk":      str(r["Breakout 20D"]),
            "pos52":    _jn(r["52W Pos%"], 0),
        })
    rows_json = json.dumps(records, ensure_ascii=False)
    curve_json = json.dumps(ps["curve"], ensure_ascii=False)

    # ── Open & Closed Paper Table Rows ──
    open_rows_html = ""
    closed_rows_html = ""
    if not ledger_df.empty:
        for _, t in ledger_df[ledger_df["Status"] == "OPEN"].sort_values("Entry_Date", ascending=False).iterrows():
            pnl_rs = float(t["PnL_Rs"])
            pnl_pct = float(t["PnL_Pct"])
            pcls = "c-green" if pnl_rs >= 0 else "c-red"
            sl_str = f"₹{float(t['SL_ATR']):,.2f}" if pd.notna(t.get("SL_ATR")) else "—"
            open_rows_html += (
                f"<tr>"
                f"<td class='n mono'>{int(t['Trade_ID'])}</td>"
                f"<td><b>{t['Symbol']}</b></td>"
                f"<td class='mono'>{t['Entry_Date']}</td>"
                f"<td><span class='badge b-buy'>{t['Entry_Signal']}</span></td>"
                f"<td class='n mono'>₹{float(t['Entry_Price']):,.2f}</td>"
                f"<td class='n mono c-yellow'>{sl_str}</td>"
                f"<td class='n mono'>₹{float(t['Current_Price']):,.2f}</td>"
                f"<td class='n mono'>{int(t['Shares'])}</td>"
                f"<td class='n mono'>₹{float(t['Capital_Rs']):,.0f}</td>"
                f"<td class='n mono'>{int(t['Holding_Days'])}d</td>"
                f"<td class='n mono'>{t['Entry_Score']} / {t['Entry_RSI']} / {t['Entry_ADX']}</td>"
                f"<td class='n mono fw6 {pcls}'>₹{pnl_rs:+,.0f} ({pnl_pct:+.2f}%)</td>"
                f"</tr>"
            )
        for _, t in ledger_df[ledger_df["Status"] == "CLOSED"].sort_values("Exit_Date", ascending=False).iterrows():
            pnl_rs = float(t["PnL_Rs"])
            pnl_pct = float(t["PnL_Pct"])
            pcls = "c-green" if pnl_rs >= 0 else "c-red"
            closed_rows_html += (
                f"<tr>"
                f"<td class='n mono'>{int(t['Trade_ID'])}</td>"
                f"<td><b>{t['Symbol']}</b></td>"
                f"<td class='mono'>{t['Entry_Date']}</td>"
                f"<td class='mono'>{t['Exit_Date']}</td>"
                f"<td class='n mono'>{int(t['Holding_Days'])}d</td>"
                f"<td><span class='badge b-buy'>{t['Entry_Signal']}</span></td>"
                f"<td><span class='badge b-sell'>{t['Exit_Signal']}</span></td>"
                f"<td class='n mono'>₹{float(t['Entry_Price']):,.2f}</td>"
                f"<td class='n mono'>₹{float(t['Exit_Price']):,.2f}</td>"
                f"<td class='n mono'>{int(t['Shares'])}</td>"
                f"<td class='n mono fw6 {pcls}'>₹{pnl_rs:+,.0f} ({pnl_pct:+.2f}%)</td>"
                f"</tr>"
            )

    if not open_rows_html:
        open_rows_html = "<tr><td colspan='12' class='no-results'>No open paper positions yet. New ₹50,000 BUY trades open automatically from daily INSTITUTIONAL BUY signals.</td></tr>"
    if not closed_rows_html:
        closed_rows_html = "<tr><td colspan='11' class='no-results'>No closed paper trades yet. Open positions close automatically when an INSTITUTIONAL SELL signal fires.</td></tr>"

    total_pnl_cls = "c-green" if ps["total_pnl"] >= 0 else "c-red"
    real_pnl_cls  = "c-green" if ps["realized_pnl"] >= 0 else "c-red"
    unr_pnl_cls   = "c-green" if ps["unrealized_pnl"] >= 0 else "c-red"
    wr_cls        = "c-green" if ps["win_rate"] >= 50 else ("c-yellow" if ps["closed_trades"] == 0 else "c-red")
    pf_cls        = "c-green" if ps["profit_factor"] >= 1.5 else ("c-yellow" if ps["profit_factor"] >= 1.0 or ps["closed_trades"] == 0 else "c-red")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Institutional Volume Scanner v2 &amp; ₹50K Paper Ledger — {data_date}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{{
  --bg:#0d1117;--surface:#161b22;--card:#1c2128;--border:#30363d;
  --text:#e6edf3;--muted:#7d8590;--mono:'JetBrains Mono',monospace;
  --green:#3fb950;--green-dim:rgba(63,185,80,.12);--green-border:rgba(63,185,80,.3);
  --yellow:#d4a017;--yellow-dim:rgba(212,160,23,.12);--yellow-border:rgba(212,160,23,.3);
  --red:#f85149;--red-dim:rgba(248,81,73,.12);--red-border:rgba(248,81,73,.3);
  --gray-dim:rgba(125,133,144,.1);--gray-border:rgba(125,133,144,.25);
  --blue:#58a6ff;
}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;font-size:13px;min-height:100vh}}
.mono{{font-family:var(--mono)}}

/* ── Header ── */
.hdr{{padding:18px 28px 0;background:linear-gradient(180deg,#0d1a12 0%,var(--bg) 100%);border-bottom:1px solid var(--border)}}
.hdr-top{{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;padding-bottom:14px}}
.hdr-title{{display:flex;align-items:center;gap:12px}}
.hdr-icon{{width:36px;height:36px;border-radius:8px;background:linear-gradient(135deg,#1a4d2e,#238636);display:flex;align-items:center;justify-content:center;font-size:18px}}
.hdr-title h1{{font-size:19px;font-weight:700;letter-spacing:-.02em}}
.hdr-title p{{font-size:11px;color:var(--muted);margin-top:2px}}
.hdr-meta{{font-size:11px;color:var(--muted);text-align:right;line-height:1.5}}
.hdr-meta b{{color:var(--text)}}
.rules-grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:0 0 14px}}
.rule-card{{border-radius:8px;padding:9px 13px;font-size:11px;line-height:1.5;border:1px solid var(--border);background:var(--surface)}}
.rule-card.buy-card{{border-left:3px solid var(--green);background:rgba(63,185,80,.06)}}
.rule-card.sell-card{{border-left:3px solid var(--red);background:rgba(248,81,73,.06)}}
.rule-card h4{{font-size:10.5px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}}
.rule-card.buy-card h4{{color:var(--green)}}
.rule-card.sell-card h4{{color:var(--red)}}
.rule-card ul{{margin:0;padding-left:15px;color:var(--text)}}
.rule-card li{{margin:1px 0;font-size:11px;color:#c9d1d9}}
.rule-card b{{color:var(--text)}}
@media(max-width:860px){{.rules-grid{{grid-template-columns:1fr}}}}

/* ── Main Tabs ── */
.main-tabs{{display:flex;gap:8px;padding:0 28px;border-bottom:1px solid var(--border);background:var(--surface)}}
.main-tab-btn{{
  background:none;border:none;border-bottom:2px solid transparent;color:var(--muted);
  padding:11px 16px;font-size:12px;font-weight:600;cursor:pointer;font-family:inherit;transition:all .15s;
}}
.main-tab-btn:hover{{color:var(--text)}}
.main-tab-btn.active{{color:var(--green);border-bottom-color:var(--green)}}
.tab-pane{{display:none}}
.tab-pane.active{{display:block}}

/* ── Tier tiles ── */
.tiles{{display:grid;grid-template-columns:repeat(4,1fr);border-bottom:1px solid var(--border);background:var(--bg)}}
.tile{{padding:15px 22px 13px;border-right:1px solid var(--border);cursor:pointer;transition:background .15s;position:relative;user-select:none}}
.tile:last-child{{border-right:none}}
.tile:hover{{background:rgba(255,255,255,.03)}}
.tile.active::after{{content:'';position:absolute;bottom:0;left:0;right:0;height:2px}}
.tile-buy.active{{background:rgba(63,185,80,.06)}} .tile-buy.active::after{{background:var(--green)}}
.tile-acc.active{{background:rgba(212,160,23,.06)}} .tile-acc.active::after{{background:var(--yellow)}}
.tile-sell.active{{background:rgba(248,81,73,.06)}} .tile-sell.active::after{{background:var(--red)}}
.tile-avoid.active{{background:rgba(125,133,144,.06)}} .tile-avoid.active::after{{background:var(--muted)}}
.tile-label{{font-size:10px;text-transform:uppercase;letter-spacing:.07em;font-weight:600;margin-bottom:4px}}
.tile-count{{font-size:30px;font-weight:700;font-family:var(--mono);line-height:1}}
.tile-sub{{font-size:10px;color:var(--muted);margin-top:4px}}
.tile-buy .tile-label,.tile-buy .tile-count{{color:var(--green)}}
.tile-acc .tile-label,.tile-acc .tile-count{{color:var(--yellow)}}
.tile-sell .tile-label,.tile-sell .tile-count{{color:var(--red)}}
.tile-avoid .tile-label,.tile-avoid .tile-count{{color:var(--muted)}}

/* ── Toolbar ── */
.toolbar{{display:flex;align-items:center;gap:10px;padding:10px 28px;border-bottom:1px solid var(--border);flex-wrap:wrap}}
.toolbar-left{{display:flex;gap:8px;align-items:center;flex:1;flex-wrap:wrap}}
.search-box,.sector-select{{
  background:var(--surface);border:1px solid var(--border);color:var(--text);
  padding:6px 10px;border-radius:7px;font-size:12px;font-family:inherit;outline:none;
}}
.search-box{{width:190px;padding-left:28px}}
.search-box:focus,.sector-select:focus{{border-color:var(--blue)}}
.search-wrap{{position:relative;display:inline-block}}
.search-wrap::before{{content:'⌕';position:absolute;left:9px;top:50%;transform:translateY(-50%);color:var(--muted);font-size:14px;pointer-events:none}}
.btn-tool{{
  background:var(--surface);border:1px solid var(--border);color:var(--muted);
  padding:6px 11px;border-radius:7px;font-size:11px;cursor:pointer;font-family:inherit;transition:all .15s;
}}
.btn-tool:hover{{color:var(--text);border-color:var(--blue)}}
.scanned-badge{{background:var(--card);border:1px solid var(--border);border-radius:6px;padding:5px 10px;font-size:11px;color:var(--muted)}}
.scanned-badge b{{color:var(--text);font-family:var(--mono)}}
.col-picker-wrap{{position:relative;display:inline-block}}
.col-picker-menu{{
  display:none;position:absolute;right:0;top:34px;z-index:50;background:var(--card);
  border:1px solid var(--border);border-radius:8px;padding:10px;width:210px;max-height:360px;overflow-y:auto;
  box-shadow:0 8px 24px rgba(0,0,0,.5);
}}
.col-picker-menu.open{{display:block}}
.col-picker-item{{display:flex;align-items:center;gap:7px;padding:4px 2px;font-size:11px;color:var(--text);cursor:pointer}}
.col-picker-item input{{accent-color:var(--green)}}

/* ── Premise ── */
.premise{{padding:12px 28px;background:rgba(88,166,255,.03);border-bottom:1px solid var(--border);display:none}}
.premise.open{{display:block}}
.premise p{{font-size:12px;color:var(--muted);line-height:1.65;max-width:1000px}}
.formula{{display:flex;gap:7px;margin-top:8px;flex-wrap:wrap;align-items:center}}
.formula-pill{{background:var(--card);border:1px solid var(--border);border-radius:5px;padding:3px 9px;font-size:11px;font-family:var(--mono);color:var(--blue)}}

/* ── Table wrapper ── */
.tbl-wrap{{overflow-x:auto;height:calc(100vh - 285px);overflow-y:auto}}
table{{width:max-content;min-width:100%;border-collapse:collapse;table-layout:fixed}}
thead{{position:sticky;top:0;z-index:10}}
.thead-labels tr th{{background:var(--surface);padding:0;white-space:nowrap;overflow:hidden}}
.th-inner{{
  display:flex;align-items:center;gap:4px;padding:9px 10px 6px;font-size:10px;font-weight:600;
  text-transform:uppercase;letter-spacing:.06em;color:var(--muted);cursor:pointer;user-select:none;
  border-bottom:1px solid var(--border);border-right:1px solid rgba(48,54,61,.5);
}}
.th-inner:hover{{color:var(--text)}}
.th-inner.sorted-asc::after{{content:' ▲';color:var(--blue)}}
.th-inner.sorted-desc::after{{content:' ▼';color:var(--blue)}}
.th-inner.dragging{{opacity:.4}}
.th-inner.drag-over{{border-right:2px solid var(--blue)}}
.thead-filters tr th{{background:var(--surface);padding:4px 6px;border-bottom:1px solid var(--border)}}
.col-filter{{width:100%;background:var(--card);border:1px solid transparent;color:var(--text);padding:3px 6px;border-radius:4px;font-size:11px;outline:none}}
.col-filter:focus{{border-color:var(--blue)}}
tbody tr{{border-bottom:1px solid rgba(48,54,61,.4);transition:background .1s}}
tbody tr:hover{{background:rgba(255,255,255,.025)}}
td{{padding:8px 10px;vertical-align:middle;white-space:nowrap;overflow:hidden;border-right:1px solid rgba(48,54,61,.3);font-size:12px}}
td.n{{text-align:center}}
.no-results{{text-align:center;padding:42px 20px;color:var(--muted)}}

/* ── Score bar & Badges ── */
.score-bar-wrap{{display:flex;align-items:center;gap:6px}}
.score-bar-track{{background:#21262d;border-radius:3px;height:5px;width:46px;overflow:hidden;flex-shrink:0}}
.score-bar-fill{{height:100%;border-radius:3px}}
.score-val{{font-size:11px;font-family:var(--mono);font-weight:600}}
.badge{{display:inline-flex;align-items:center;gap:4px;padding:3px 8px;border-radius:20px;font-size:10px;font-weight:700;white-space:nowrap}}
.b-buy{{background:var(--green-dim);color:var(--green);border:1px solid var(--green-border)}}
.b-acc{{background:var(--yellow-dim);color:var(--yellow);border:1px solid var(--yellow-border)}}
.b-sell{{background:var(--red-dim);color:var(--red);border:1px solid var(--red-border)}}
.b-avoid{{background:var(--gray-dim);color:var(--muted);border:1px solid var(--gray-border)}}
.c-green{{color:var(--green)}} .c-red{{color:var(--red)}} .c-yellow{{color:var(--yellow)}} .c-muted{{color:var(--muted)}} .c-blue{{color:var(--blue)}}
.fw6{{font-weight:600}}
.adx-wrap{{display:flex;align-items:center;gap:4px;justify-content:center}}
.adx-dot{{width:6px;height:6px;border-radius:50%;flex-shrink:0}}

/* ── Paper Trading Tab ── */
.paper-wrap{{padding:18px 28px 28px}}
.stat-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin-bottom:18px}}
.stat-card{{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px}}
.stat-card .num{{font-size:22px;font-weight:700;font-family:var(--mono);margin-bottom:3px}}
.stat-card .lbl{{font-size:11px;color:var(--text);font-weight:600;text-transform:uppercase;letter-spacing:.05em}}
.stat-card .sub{{font-size:10px;color:var(--muted);margin-top:3px}}
.chart-box{{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 18px;margin-bottom:18px}}
.chart-title{{font-size:12px;font-weight:600;color:var(--text);margin-bottom:10px}}
.section-hdr{{font-size:13px;font-weight:700;margin:16px 0 8px;color:var(--text)}}
.paper-tbl-wrap{{overflow-x:auto;background:var(--surface);border:1px solid var(--border);border-radius:10px;margin-bottom:16px}}
.paper-tbl-wrap table{{width:100%;min-width:960px;table-layout:auto}}
.paper-tbl-wrap thead th{{background:var(--card);padding:9px 10px;font-size:10px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);border-bottom:1px solid var(--border);text-align:left}}
.paper-tbl-wrap thead th.n{{text-align:center}}
footer{{text-align:center;padding:14px;color:var(--muted);font-size:10px;border-top:1px solid var(--border)}}
</style>
</head>
<body>

<header class="hdr">
  <div class="hdr-top">
    <div class="hdr-title">
      <div class="hdr-icon">📊</div>
      <div>
        <h1>Institutional Volume Scanner v2</h1>
        <p>ATR-Normalized Conviction &nbsp;·&nbsp; 5D/20D Vol/ATS/Delivery Surge &nbsp;·&nbsp; Binned 1Y POC &nbsp;·&nbsp; RSI · ADX · Fisher(31) &nbsp;·&nbsp; Forward ₹50K Paper Ledger</p>
      </div>
    </div>
    <div class="hdr-meta">
      Bhavcopy Bar: <b>{data_date}</b><br>
      Generated: <b>{scan_date}</b>
    </div>
  </div>
  <div class="rules-grid">
    <div class="rule-card buy-card">
      <h4>▲ BUY — Institutional Buy (₹50,000 / Trade · SL 1.5×ATR)</h4>
      <ul>
        <li><b>Conviction Score &ge; 70</b> (Upside Price 25% + Vol 25% + ATS 15% + Deliv 15% + CMF 10% + EFI 10% &times; CP Mult)</li>
        <li><b>Buy-Side Flow &amp; POC:</b> CP &ge; 50%, CMF &ge; &minus;0.05, EFI &ge; 0 &nbsp;|&nbsp; <b>POC Dev &gt; 0%</b></li>
        <li><b>Momentum &amp; Liquidity Gates:</b> <b>50 &le; RSI &le; 75</b> · <b>ADX &ge; 20</b> · <b>Turnover &ge; ₹2 Cr</b> · Deliv &ge; 15%</li>
        <li><b>Accumulate:</b> Score 45–69 (or Score &ge; 70 waiting on one gate) &nbsp;|&nbsp; Opens paper trade on BUY only</li>
      </ul>
    </div>
    <div class="rule-card sell-card">
      <h4>▼ SELL — Institutional Sell (Closes Open Paper Trade)</h4>
      <ul>
        <li><b>Panic / Inst. Dumping:</b> Gain &lt; &minus;8% <b>AND</b> Vol Surge &ge; 8&times;</li>
        <li><b>Distribution Signal:</b> Gain &lt; &minus;3%, Vol Surge &ge; 3&times;, CP &lt; 35% <b>AND</b> CMF &le; 0</li>
        <li><b>Bearish POC Breakdown:</b> POC Dev &le; &minus;5%, Gain &lt; 0 <b>AND</b> (CMF &le; 0 | RSI &lt; 45 | EMA9 &lt; EMA31)</li>
        <li><b>Momentum Breakdown:</b> Gain &lt; &minus;2%, <b>RSI &lt; 38</b> <b>AND</b> Vol Surge &ge; 2&times;</li>
      </ul>
    </div>
  </div>
</header>

<div class="main-tabs">
  <button class="main-tab-btn active" onclick="switchMainTab('scanTab', this)">📊 Volume Scanner ({total_scanned} scanned)</button>
  <button class="main-tab-btn" onclick="switchMainTab('paperTab', this)">💼 Paper Trading (₹50K/Trade · {ps['open_trades']} Open / {ps['closed_trades']} Closed)</button>
</div>

<!-- ══════════════ TAB 1: VOLUME SCANNER ══════════════ -->
<div id="scanTab" class="tab-pane active">
  <div class="tiles">
    <div class="tile tile-buy active" id="tile-buy" onclick="filterTier('INSTITUTIONAL BUY')">
      <div class="tile-label">&#x25CF; Institutional Buy</div>
      <div class="tile-count">{counts['INSTITUTIONAL BUY']}</div>
      <div class="tile-sub">Score &ge;70 · POC&gt;0 · RSI 50–75 · ADX&ge;20 · &ge;₹2Cr</div>
    </div>
    <div class="tile tile-acc" id="tile-acc" onclick="filterTier('ACCUMULATE')">
      <div class="tile-label">&#x25CF; Accumulate</div>
      <div class="tile-count">{counts['ACCUMULATE']}</div>
      <div class="tile-sub">Score 45–69 or pending gate</div>
    </div>
    <div class="tile tile-sell" id="tile-sell" onclick="filterTier('INSTITUTIONAL SELL')">
      <div class="tile-label">&#x25CF; Institutional Sell</div>
      <div class="tile-count">{counts['INSTITUTIONAL SELL']}</div>
      <div class="tile-sub">Distribution / Bearish POC / RSI&lt;38</div>
    </div>
    <div class="tile tile-avoid" id="tile-avoid" onclick="filterTier('AVOID')">
      <div class="tile-label">&#x25CF; Avoid / Noise</div>
      <div class="tile-count">{counts['AVOID']}</div>
      <div class="tile-sub">Score &lt;45 / low liquidity / red day</div>
    </div>
  </div>

  <div class="toolbar">
    <div class="toolbar-left">
      <div class="search-wrap">
        <input class="search-box" id="globalSearch" placeholder="Search symbol, sector, context..." oninput="applyFilters()">
      </div>
      <select class="sector-select" id="sectorFilter" onchange="applyFilters()">{sector_options}</select>
      <button class="btn-tool" onclick="togglePremise()">&#x24D8; Strategy Rules</button>
      <button class="btn-tool" onclick="filterTier('ALL')">Show All</button>
      <div class="scanned-badge">Scanned: <b>{total_scanned}</b></div>
      <div class="scanned-badge">Showing: <b id="rowCount">—</b></div>
    </div>
    <div style="display:flex;gap:8px;align-items:center">
      <div class="col-picker-wrap">
        <button class="btn-tool" onclick="toggleColMenu()">🎛 Columns</button>
        <div class="col-picker-menu" id="colPickerMenu"></div>
      </div>
      <button class="btn-tool" onclick="exportCsv()">⬇ CSV</button>
      <button class="btn-tool" onclick="resetAll()">Reset</button>
    </div>
  </div>

  <div class="premise" id="premise">
    <p><b>v2 Upgrades:</b> Reuses centralized <code>src/config.py</code> &amp; <code>src/core/indicators.py</code>; fixes red-day price score inflation, blind POC selling (now requires bearish confirmation), and <code>₹0.10</code> POC fragmentation (now 40 equal-width 1Y bins). Adds <b>5D/20D Vol, ATS &amp; Delivery surges</b>, <b>5D persistence</b>, <b>Turnover ₹ Cr</b>, <b>200 SMA %</b>, <b>Ehlers Fisher(31)</b>, and <b>1.5×ATR Stop Loss</b>.</p>
    <div class="formula">
      <span class="formula-pill">Upside Price 25%</span>+<span class="formula-pill">Vol 25%</span>+<span class="formula-pill">ATS 15%</span>+<span class="formula-pill">Delivery 15%</span>+<span class="formula-pill">CMF 10%</span>+<span class="formula-pill">EFI 10%</span>× Close Pos Mult &nbsp;|&nbsp; <span class="formula-pill">Buy Gate: RSI 50–75 · ADX≥20 · Turnover≥₹2Cr · POC&gt;0</span>
    </div>
  </div>

  <div class="tbl-wrap">
    <table id="mainTable">
      <thead class="thead-labels"><tr id="headerRow"></tr></thead>
      <thead class="thead-filters"><tr id="filterRow"></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>

<!-- ══════════════ TAB 2: PAPER TRADING (₹50K/TRADE) ══════════════ -->
<div id="paperTab" class="tab-pane">
  <div class="paper-wrap">
    <div class="stat-grid">
      <div class="stat-card">
        <div class="num {total_pnl_cls}">₹{ps['total_pnl']:+,.0f}</div>
        <div class="lbl">Net Paper P&amp;L</div>
        <div class="sub">Forward since {ps['start_date']}</div>
      </div>
      <div class="stat-card">
        <div class="num {real_pnl_cls}">₹{ps['realized_pnl']:+,.0f}</div>
        <div class="lbl">Realized P&amp;L</div>
        <div class="sub">{ps['closed_trades']} Closed ({ps['realized_roi']:+.2f}% ROI)</div>
      </div>
      <div class="stat-card">
        <div class="num {unr_pnl_cls}">₹{ps['unrealized_pnl']:+,.0f}</div>
        <div class="lbl">Unrealized P&amp;L</div>
        <div class="sub">{ps['open_trades']} Open (₹{ps['open_capital']:,.0f} deployed)</div>
      </div>
      <div class="stat-card">
        <div class="num {wr_cls}">{ps['win_rate']}%</div>
        <div class="lbl">Closed Win Rate</div>
        <div class="sub">{ps['wins']} Wins · {ps['losses']} Losses</div>
      </div>
      <div class="stat-card">
        <div class="num {pf_cls}">{ps['profit_factor']:.2f}</div>
        <div class="lbl">Profit Factor</div>
        <div class="sub">Avg Hold: {ps['avg_hold_days']} days</div>
      </div>
      <div class="stat-card">
        <div class="num {'c-green' if ps['avg_closed_pct'] >= 0 else 'c-red'}">{ps['avg_closed_pct']:+.2f}%</div>
        <div class="lbl">Avg Closed Return</div>
        <div class="sub">Best: {ps['best_pct']:+.1f}% · Worst: {ps['worst_pct']:+.1f}%</div>
      </div>
    </div>

    <div class="chart-box">
      <div class="chart-title">📈 Cumulative Realized Paper P&amp;L Curve (₹50,000 / Trade · Forward-Only)</div>
      <div style="height:200px"><canvas id="paperChart"></canvas></div>
    </div>

    <div class="section-hdr">🟢 Open Paper Positions ({ps['open_trades']})</div>
    <div class="paper-tbl-wrap">
      <table>
        <thead>
          <tr>
            <th class="n">ID</th><th>Symbol</th><th>Entry Date</th><th>Entry Signal</th>
            <th class="n">Buy ₹</th><th class="n">SL (1.5×ATR)</th><th class="n">CMP ₹</th>
            <th class="n">Shares</th><th class="n">Deployed ₹</th><th class="n">Days</th>
            <th class="n">Score / RSI / ADX</th><th class="n">Unrealized P&amp;L</th>
          </tr>
        </thead>
        <tbody>{open_rows_html}</tbody>
      </table>
    </div>

    <div class="section-hdr">📜 Closed Paper Trades History ({ps['closed_trades']})</div>
    <div class="paper-tbl-wrap">
      <table>
        <thead>
          <tr>
            <th class="n">ID</th><th>Symbol</th><th>Entry Date</th><th>Exit Date</th><th class="n">Hold</th>
            <th>Entry Signal</th><th>Exit Signal</th><th class="n">Buy ₹</th><th class="n">Sell ₹</th>
            <th class="n">Shares</th><th class="n">Realized P&amp;L</th>
          </tr>
        </thead>
        <tbody>{closed_rows_html}</tbody>
      </table>
    </div>
  </div>
</div>

<footer>
  Institutional Volume Scanner v2 &nbsp;|&nbsp; Forward-Only ₹50,000/Trade Paper Ledger (Last Date: {ps['last_date']}) &nbsp;|&nbsp; Not financial advice
</footer>

<script>
const RAW_DATA = {rows_json};
const CURVE_DATA = {curve_json};

const g='#3fb950', y='#d4a017', r='#f85149', mu='#7d8590', bl='#58a6ff';

const COLS = [
  {{key:'sym',      label:'Symbol',       width:95,  type:'str', visible:true,  render:row=>`<b style="font-size:12.5px;color:#e6edf3">${{row.sym}}</b>`}},
  {{key:'sector',   label:'Sector',       width:115, type:'str', visible:false, render:row=>`<span style="font-size:11px;color:${{mu}}">${{row.sector}}</span>`}},
  {{key:'close',    label:'Close ₹',      width:88,  type:'num', visible:true,  render:row=>`<span class="mono">₹${{row.close.toLocaleString('en-IN',{{minimumFractionDigits:2,maximumFractionDigits:2}})}}</span>`}},
  {{key:'sl_atr',   label:'SL (1.5×ATR)', width:92,  type:'num', visible:true,  render:row=>`<span class="mono" style="color:${{y}}">₹${{row.sl_atr.toLocaleString('en-IN',{{minimumFractionDigits:2,maximumFractionDigits:2}})}}</span>`}},
  {{key:'gain',     label:'Gain %',       width:76,  type:'num', visible:true,  render:row=>`<span class="mono fw6" style="color:${{row.gain>=0?g:r}}">${{row.gain>=0?'+':''}}${{row.gain.toFixed(2)}}%</span>`}},
  {{key:'signal',   label:'Signal Tier',  width:168, type:'str', visible:true,  render:row=>{{
    const t=row.signal, cls=t==='INSTITUTIONAL BUY'?'b-buy':t==='ACCUMULATE'?'b-acc':t==='INSTITUTIONAL SELL'?'b-sell':'b-avoid';
    const ic=t==='INSTITUTIONAL BUY'?'▲':t==='ACCUMULATE'?'●':t==='INSTITUTIONAL SELL'?'▼':'○';
    return `<span class="badge ${{cls}}">${{ic}} ${{t}}</span>`;
  }}}},
  {{key:'context',  label:'Context',      width:165, type:'str', visible:true,  render:row=>`<span style="font-size:11px;color:${{mu}}">${{row.context}}</span>`}},
  {{key:'score',    label:'Score /100',   width:102, type:'num', visible:true,  render:row=>{{
    const sc=row.score, c=sc>=70?g:sc>=45?y:mu;
    return `<div class="score-bar-wrap"><div class="score-bar-track"><div class="score-bar-fill" style="width:${{sc}}%;background:${{c}}"></div></div><span class="score-val" style="color:${{c}}">${{sc.toFixed(0)}}</span></div>`;
  }}}},
  {{key:'buy_side', label:'Vol Side',     width:82,  type:'str', visible:true,  render:row=>`<span style="color:${{row.buy_side?g:r}};font-weight:600;font-size:11px">${{row.buy_side?'▲ BUY':'▼ SELL'}}</span><br><span style="font-size:10px;color:${{mu}}">CP:${{(row.cp*100).toFixed(0)}}%</span>`}},
  {{key:'turn_cr',  label:'Turnover Cr',  width:85,  type:'num', visible:true,  render:row=>`<span class="mono" style="color:${{row.turn_cr>=10?g:row.turn_cr>=2?bl:mu}}">₹${{row.turn_cr.toFixed(1)}}</span>`}},
  {{key:'vol',      label:'Vol Surge',    width:95,  type:'num', visible:true,  render:row=>`<span class="mono fw6" style="color:${{row.vol>=8?g:row.vol>=3?y:mu}}">${{row.vol.toFixed(1)}}×</span><br><span style="font-size:9.5px;color:${{mu}}">5D:${{row.vol_5d.toFixed(1)}} 20D:${{row.vol_20d.toFixed(1)}}</span>`}},
  {{key:'ats',      label:'ATS Surge',    width:95,  type:'num', visible:true,  render:row=>`<span class="mono fw6" style="color:${{row.ats>=2?g:row.ats>=1.5?y:mu}}">${{row.ats.toFixed(1)}}×</span><br><span style="font-size:9.5px;color:${{mu}}">5D:${{row.ats_5d.toFixed(1)}} 20D:${{row.ats_20d.toFixed(1)}}</span>`}},
  {{key:'deliv',    label:'Delivery %',   width:100, type:'num', visible:true,  render:row=>`<span class="mono fw6" style="color:${{row.deliv>=50?g:row.deliv>=35?y:r}}">${{row.deliv.toFixed(1)}}%</span><br><span style="font-size:9.5px;color:${{mu}}">5D:${{row.deliv_5d.toFixed(1)}}× 20D:${{row.deliv_20d.toFixed(1)}}×</span>`}},
  {{key:'persist',  label:'5D Persist',   width:75,  type:'num', visible:true,  render:row=>`<span class="mono fw6" style="color:${{row.persist>=3?g:row.persist>=1?y:mu}}">${{row.persist}}/5</span>`}},
  {{key:'poc',      label:'POC (1Y)',     width:86,  type:'num', visible:true,  render:row=>`<span class="mono">₹${{row.poc.toLocaleString('en-IN',{{minimumFractionDigits:2,maximumFractionDigits:2}})}}</span>`}},
  {{key:'poc_dev',  label:'POC Dev%',     width:80,  type:'num', visible:true,  render:row=>`<span class="mono fw6" style="color:${{row.poc_dev>0?g:row.poc_dev<0?r:mu}}">${{row.poc_dev>0?'+':''}}${{row.poc_dev.toFixed(1)}}%</span>`}},
  {{key:'sma200_d', label:'200SMA %',     width:78,  type:'num', visible:true,  render:row=>`<span class="mono" style="color:${{row.sma200_d>0?g:r}}">${{row.sma200_d>0?'+':''}}${{row.sma200_d.toFixed(1)}}%</span>`}},
  {{key:'ema_diff', label:'EMA(9-31)',    width:82,  type:'num', visible:false, render:row=>`<span class="mono" style="color:${{row.ema_diff>0?g:r}}">${{row.ema_diff>0?'+':''}}${{row.ema_diff.toFixed(2)}}</span>`}},
  {{key:'atr_mult', label:'ATR Mult',     width:82,  type:'num', visible:false, render:row=>`<span class="mono" style="color:${{row.atr_mult>=2?g:row.atr_mult>=1.5?y:mu}}">${{row.atr_mult.toFixed(1)}}×</span><br><span style="font-size:9.5px;color:${{mu}}">${{row.atr_pct.toFixed(1)}}%</span>`}},
  {{key:'cmf',      label:'CMF-14',       width:76,  type:'num', visible:false, render:row=>`<span class="mono" style="color:${{row.cmf>0.1?g:row.cmf<-0.1?r:mu}}">${{row.cmf>=0?'+':''}}${{row.cmf.toFixed(3)}}</span>`}},
  {{key:'rsi',      label:'RSI-14',       width:70,  type:'num', visible:true,  render:row=>`<span class="mono fw6" style="color:${{row.rsi>=75?r:row.rsi>=50?g:row.rsi<=35?bl:mu}}">${{row.rsi.toFixed(1)}}</span>`}},
  {{key:'adx',      label:'ADX-14',       width:96,  type:'num', visible:true,  render:row=>{{
    const tr=row.adx>=20?(row.pdi>row.mdi?'Bull':'Bear'):'Weak', tc=tr==='Bull'?g:tr==='Bear'?r:mu;
    return `<div class="adx-wrap"><div class="adx-dot" style="background:${{tc}}"></div><span class="mono">${{row.adx.toFixed(1)}}</span><span style="font-size:10px;color:${{tc}}">${{tr}}</span></div>`;
  }}}},
  {{key:'fisher',   label:'Fisher(31)',   width:92,  type:'num', visible:true,  render:row=>`<span class="mono fw6" style="color:${{row.fisher>1?r:row.fisher<-1?g:mu}}">${{row.fisher>=0?'+':''}}${{row.fisher.toFixed(2)}}</span><br><span style="font-size:9.5px;color:${{mu}}">${{row.fisher_lbl}}</span>`}},
  {{key:'brk',      label:'20D Brk',      width:68,  type:'str', visible:true,  render:row=>`<span style="color:${{row.brk==='Yes'?g:mu}};font-weight:700">${{row.brk}}</span>`}},
  {{key:'pos52',    label:'52W Pos%',     width:82,  type:'num', visible:false, render:row=>`<span class="mono" style="color:${{row.pos52>=80?g:row.pos52>=50?y:r}}">${{row.pos52.toFixed(0)}}%</span>`}},
];

let colOrder = COLS.map((_,i)=>i);
// Dynamic default sort by Score /100 (fixes historical index drift bug!)
let sortColIdx = COLS.findIndex(c => c.key === 'score');
let sortDir = -1;
let tierFilter = 'INSTITUTIONAL BUY';
let colFilters = new Array(COLS.length).fill('');
let dragSrcIdx = null;
let filteredRows = [];
let paperChartObj = null;

function switchMainTab(id, btn) {{
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.main-tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  if (id === 'paperTab') renderPaperChart();
}}

function renderPaperChart() {{
  const ctx = document.getElementById('paperChart');
  if (!ctx || paperChartObj) return;
  const labels = CURVE_DATA.length ? CURVE_DATA.map(d => d.date + ' (' + d.sym + ')') : ['Start ({ps["start_date"]})'];
  const vals   = CURVE_DATA.length ? CURVE_DATA.map(d => d.cum_pnl) : [0];
  paperChartObj = new Chart(ctx, {{
    type: 'line',
    data: {{
      labels,
      datasets: [{{
        label: 'Cumulative Realized P&L (₹)',
        data: vals,
        borderColor: '#3fb950',
        backgroundColor: 'rgba(63,185,80,0.12)',
        fill: true,
        tension: 0.25,
        pointRadius: 3
      }}]
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{ legend: {{ labels: {{ color: '#e6edf3', font: {{ size: 11 }} }} }} }},
      scales: {{
        x: {{ ticks: {{ color: '#7d8590', font: {{ size: 10 }} }}, grid: {{ color: 'rgba(48,54,61,.4)' }} }},
        y: {{ ticks: {{ color: '#7d8590', font: {{ size: 10 }} }}, grid: {{ color: 'rgba(48,54,61,.4)' }} }}
      }}
    }}
  }});
}}

function buildColPicker() {{
  const menu = document.getElementById('colPickerMenu');
  menu.innerHTML = COLS.map((c, ci) =>
    `<label class="col-picker-item"><input type="checkbox" ${{c.visible?'checked':''}} onchange="toggleCol(${{ci}}, this.checked)"> ${{c.label}}</label>`
  ).join('');
}}
function toggleColMenu() {{ document.getElementById('colPickerMenu').classList.toggle('open'); }}
function toggleCol(ci, vis) {{ COLS[ci].visible = vis; buildHeader(); renderRows(); }}

function buildHeader() {{
  const headerRow = document.getElementById('headerRow');
  const filterRow = document.getElementById('filterRow');
  headerRow.innerHTML = '';
  filterRow.innerHTML = '';
  colOrder.forEach((ci, pos) => {{
    const col = COLS[ci];
    if (!col.visible) return;
    const th = document.createElement('th');
    th.style.width = col.width + 'px';
    th.style.minWidth = col.width + 'px';
    const inner = document.createElement('div');
    inner.className = 'th-inner' + (sortColIdx === ci ? (sortDir > 0 ? ' sorted-asc' : ' sorted-desc') : '');
    inner.textContent = col.label;
    inner.addEventListener('click', () => setSort(ci));
    inner.draggable = true;
    inner.addEventListener('dragstart', e => {{ dragSrcIdx = pos; inner.classList.add('dragging'); e.dataTransfer.effectAllowed='move'; }});
    inner.addEventListener('dragend', () => inner.classList.remove('dragging'));
    inner.addEventListener('dragover', e => {{ e.preventDefault(); inner.classList.add('drag-over'); }});
    inner.addEventListener('dragleave', () => inner.classList.remove('drag-over'));
    inner.addEventListener('drop', e => {{
      e.preventDefault(); inner.classList.remove('drag-over');
      if (dragSrcIdx !== null && dragSrcIdx !== pos) {{
        const tmp = colOrder[dragSrcIdx]; colOrder[dragSrcIdx] = colOrder[pos]; colOrder[pos] = tmp;
        buildHeader(); renderRows();
      }}
      dragSrcIdx = null;
    }});
    th.appendChild(inner);
    headerRow.appendChild(th);

    const tf = document.createElement('th');
    const inp = document.createElement('input');
    inp.className = 'col-filter'; inp.placeholder = '–'; inp.value = colFilters[ci] || '';
    inp.addEventListener('input', e => {{ colFilters[ci] = e.target.value.toLowerCase(); applyFilters(); }});
    tf.appendChild(inp); filterRow.appendChild(tf);
  }});
}}

function setSort(ci) {{
  if (sortColIdx === ci) sortDir *= -1;
  else {{ sortColIdx = ci; sortDir = -1; }}
  buildHeader(); applyFilters();
}}

function applyFilters() {{
  const q = (document.getElementById('globalSearch').value || '').toLowerCase();
  const sec = document.getElementById('sectorFilter').value;
  filteredRows = RAW_DATA.filter(row => {{
    if (tierFilter !== 'ALL' && row.signal !== tierFilter) return false;
    if (sec !== 'ALL' && row.sector !== sec) return false;
    if (q && !(row.sym.toLowerCase().includes(q) || row.context.toLowerCase().includes(q) || row.sector.toLowerCase().includes(q))) return false;
    for (let ci = 0; ci < COLS.length; ci++) {{
      const f = colFilters[ci];
      if (!f) continue;
      if (!String(row[COLS[ci].key] ?? '').toLowerCase().includes(f)) return false;
    }}
    return true;
  }});
  const col = COLS[sortColIdx];
  filteredRows.sort((a, b) => {{
    let va = a[col.key], vb = b[col.key];
    if (col.type === 'num') return ((Number(va)||0) - (Number(vb)||0)) * sortDir;
    return String(va).localeCompare(String(vb)) * sortDir;
  }});
  renderRows();
}}

function renderRows() {{
  const tbody = document.getElementById('tbody');
  const visCols = colOrder.filter(ci => COLS[ci].visible);
  document.getElementById('rowCount').textContent = filteredRows.length;
  if (!filteredRows.length) {{
    tbody.innerHTML = `<tr><td colspan="${{visCols.length}}" class="no-results">No signals match your current filters.</td></tr>`;
    return;
  }}
  tbody.innerHTML = filteredRows.map(row =>
    '<tr>' + visCols.map(ci => `<td class="${{COLS[ci].type==='num'?'n':''}}">${{COLS[ci].render(row)}}</td>`).join('') + '</tr>'
  ).join('');
}}

function filterTier(tier) {{
  tierFilter = tier;
  ['buy','acc','sell','avoid'].forEach(k => document.getElementById('tile-'+k).classList.remove('active'));
  const map = {{'INSTITUTIONAL BUY':'tile-buy','ACCUMULATE':'tile-acc','INSTITUTIONAL SELL':'tile-sell','AVOID':'tile-avoid'}};
  if (map[tier]) document.getElementById(map[tier]).classList.add('active');
  applyFilters();
}}

function resetAll() {{
  colFilters = new Array(COLS.length).fill('');
  document.getElementById('globalSearch').value = '';
  document.getElementById('sectorFilter').value = 'ALL';
  buildHeader();
  filterTier('INSTITUTIONAL BUY');
}}

function togglePremise() {{ document.getElementById('premise').classList.toggle('open'); }}

function exportCsv() {{
  const visCols = colOrder.filter(ci => COLS[ci].visible).map(ci => COLS[ci]);
  const lines = [visCols.map(c => `"${{c.label}}"`).join(',')];
  filteredRows.forEach(r => lines.push(visCols.map(c => `"${{String(r[c.key]??'').replace(/"/g,'""')}}"`).join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n')], {{type:'text/csv'}}));
  a.download = 'Institutional_Volume_Signals_{data_date}.csv';
  a.click();
}}

buildColPicker();
buildHeader();
filterTier('INSTITUTIONAL BUY');
</script>
</body>
</html>"""


# ─── MAIN RUNNER ──────────────────────────────────────────────────────────────

def run_institutional_scanner(open_browser: bool = True):
    print("=" * 60)
    print("  Institutional Volume Scanner v2  &  ₹50K Paper Ledger")
    print("=" * 60)

    print("\n[1/5] Loading watchlist & sector map...")
    watchlist = load_watchlist()
    sector_map = load_sector_map()
    print(f"      {len(watchlist)} watchlist symbols | {len(sector_map)} sector mappings.")

    print("\n[2/5] Loading & sanitizing raw Bhavcopy data...")
    raw = load_raw_bhavcopy(watchlist)
    total_scanned = int(raw["SYMBOL"].nunique())
    if raw.empty:
        print("      ERROR: No data loaded.")
        return
    data_date_str = raw["DATE1"].max().strftime("%Y-%m-%d")
    print(f"      {total_scanned} stocks | Latest Bhavcopy Date: {data_date_str}")

    print("\n[3/5] Computing full indicator histories & conviction scores...")
    evaluated_frames = []
    latest_prices = {}
    latest_date_map = {}
    latest_sl_map = {}
    signals = []

    for sym, grp in raw.groupby("SYMBOL", sort=False):
        if len(grp) < 25:
            continue
        try:
            sdf = evaluate_symbol_history(grp)
        except Exception as e:
            print(f"      [warn] Skipped {sym}: {e}")
            continue

        evaluated_frames.append(sdf)
        last = sdf.iloc[-1]
        latest_prices[sym] = float(last["CLOSE_PRICE"])
        latest_date_map[sym] = last["DATE1"]
        latest_sl_map[sym] = round(float(last["SL_ATR"]), 2) if pd.notna(last["SL_ATR"]) else None

        gain = float(last["PRICE_GAIN"]) if pd.notna(last["PRICE_GAIN"]) else 0.0
        max_vs = float(last["MAX_VOL_SURGE"]) if pd.notna(last["MAX_VOL_SURGE"]) else 0.0
        if abs(gain) < 1.5 and max_vs < 1.5 and last["SIGNAL"] not in ("INSTITUTIONAL BUY", "INSTITUTIONAL SELL"):
            continue

        signals.append({
            "Date":           last["DATE1"].strftime("%Y-%m-%d"),
            "Symbol":         sym,
            "Sector":         sector_map.get(sym, "—"),
            "Close":          round(float(last["CLOSE_PRICE"]), 2),
            "SL (1.5xATR)":   round(float(last["SL_ATR"]), 2) if pd.notna(last["SL_ATR"]) else np.nan,
            "POC":            round(float(last["POC"]), 2) if pd.notna(last["POC"]) else np.nan,
            "POC Dev%":       round(float(last["POC_DEV"]), 2) if pd.notna(last["POC_DEV"]) else 0.0,
            "200SMA Dev%":    round(float(last["SMA_200_DEV"]), 1) if pd.notna(last["SMA_200_DEV"]) else 0.0,
            "EMA(9-31)":      round(float(last["EMA_DIFF"]), 2) if pd.notna(last["EMA_DIFF"]) else 0.0,
            "Gain%":          round(gain, 2),
            "Turnover Cr":    round(float(last["TURNOVER_CR"]), 2),
            "ATR%":           round(float(last["ATR_PCT"]), 2),
            "ATR Mult":       round(float(last["ATR_MULT"]), 2),
            "Signal":         str(last["SIGNAL"]),
            "Context":        str(last["CONTEXT"]),
            "Score":          float(last["SCORE"]),
            "Buy Side":       bool(last["BUY_SIDE"]),
            "Close Position": round(float(last["CLOSE_POS"]), 2),
            "Vol Surge":      round(max_vs, 1),
            "Vol 5D Srg":     round(float(last["VOL_5D_SURGE"]), 1) if pd.notna(last["VOL_5D_SURGE"]) else 0.0,
            "Vol 20D Srg":    round(float(last["VOL_20D_SURGE"]), 1) if pd.notna(last["VOL_20D_SURGE"]) else 0.0,
            "ATS Surge":      round(float(last["MAX_ATS_SURGE"]), 1) if pd.notna(last["MAX_ATS_SURGE"]) else 0.0,
            "ATS 5D Srg":     round(float(last["ATS_5D_SURGE"]), 1) if pd.notna(last["ATS_5D_SURGE"]) else 0.0,
            "ATS 20D Srg":    round(float(last["ATS_20D_SURGE"]), 1) if pd.notna(last["ATS_20D_SURGE"]) else 0.0,
            "Delivery%":      round(float(last["DELIV_PER"]), 1),
            "Deliv 5D Srg":   round(float(last["DELIV_5D_SRG"]), 2) if pd.notna(last["DELIV_5D_SRG"]) else 0.0,
            "Deliv 20D Srg":  round(float(last["DELIV_20D_SRG"]), 2) if pd.notna(last["DELIV_20D_SRG"]) else 0.0,
            "Persist 5D":     int(last["PERSIST_5D"]),
            "CMF":            round(float(last["CMF_14"]), 3),
            "RSI":            round(float(last["RSI_14"]), 1),
            "ADX":            round(float(last["ADX_14"]), 1),
            "+DI":            round(float(last["PLUS_DI"]), 1),
            "-DI":            round(float(last["MINUS_DI"]), 1),
            "Fisher(31)":     round(float(last["FISHER_31"]), 2),
            "Breakout 20D":   "Yes" if bool(last["BRK_20D"]) else "No",
            "52W Pos%":       round(float(last["POS_52W"]), 1),
        })

    df = pd.DataFrame(signals)
    order = {"INSTITUTIONAL BUY": 0, "ACCUMULATE": 1, "INSTITUTIONAL SELL": 2, "AVOID": 3}
    if not df.empty:
        df["_ord"] = df["Signal"].map(order).fillna(4)
        df = df.sort_values(["_ord", "Score"], ascending=[True, False]).drop(columns=["_ord"])
        os.makedirs(BUY_SELL_DIR, exist_ok=True)
        df.to_csv(OUTPUT_CSV, index=False)

    print("\n[4/5] Updating forward-only ₹50,000 Paper Trading Ledger...")
    ledger_df, ps = update_paper_ledger(evaluated_frames, latest_prices, latest_date_map, latest_sl_map)
    print(
        f"      Ledger: {ps['total_trades']} trades ({ps['open_trades']} Open, {ps['closed_trades']} Closed) "
        f"| Win Rate: {ps['win_rate']}% | Net P&L: ₹{ps['total_pnl']:+,.0f}"
    )

    print("\n[5/5] Generating 2-tab HTML dashboard & Obsidian log...")
    scan_date = datetime.now().strftime("%d %B %Y, %I:%M %p")
    html = build_html(df, ledger_df, ps, scan_date, data_date_str, total_scanned)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(html)

    # ── Obsidian Log (Uses actual Bhavcopy DATE1 to prevent duplicates!) ──
    if not df.empty:
        log_df = df[df["Signal"].isin(["INSTITUTIONAL BUY", "ACCUMULATE"])]
        if not log_df.empty:
            os.makedirs(os.path.dirname(OBSIDIAN_LOG_PATH), exist_ok=True)
            file_exists = os.path.exists(OBSIDIAN_LOG_PATH)
            existing_lines = []
            if file_exists:
                with open(OBSIDIAN_LOG_PATH, "r", encoding="utf-8") as f:
                    existing_lines = f.readlines()
            new_entries = 0
            with open(OBSIDIAN_LOG_PATH, "a", encoding="utf-8") as f:
                if not file_exists:
                    f.write("# Institutional Volume Scanner Records\n\n")
                    f.write("| Date | Symbol | Signal | Close | Score | Vol Surge | ATS Surge | Delivery% | Vol Side | Context |\n")
                    f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
                for _, r in log_df.iterrows():
                    side_str = "Buy-side" if r["Buy Side"] else "Sell-side"
                    row = (
                        f"| {r['Date']} | **{r['Symbol']}** | {r['Signal']} | Rs.{r['Close']:.2f} | "
                        f"{r['Score']:.0f}/100 | {r['Vol Surge']:.1f}x | {r['ATS Surge']:.1f}x | "
                        f"{r['Delivery%']:.1f}% | {side_str} | {r['Context']} |"
                    )
                    key = [p.strip() for p in row.split("|")[:3]]
                    if not any([p.strip() for p in ln.split("|")[:3]] == key for ln in existing_lines):
                        f.write(row + "\n")
                        new_entries += 1
            print(f"      Obsidian: {new_entries} new entries logged (bar date {data_date_str}).")

    if not df.empty:
        print("\n" + "-" * 60)
        print(f"  Institutional Buy  : {int((df['Signal'] == 'INSTITUTIONAL BUY').sum())}")
        print(f"  Accumulate         : {int((df['Signal'] == 'ACCUMULATE').sum())}")
        print(f"  Institutional Sell : {int((df['Signal'] == 'INSTITUTIONAL SELL').sum())}")
        print(f"  Avoid / Noise      : {int((df['Signal'] == 'AVOID').sum())}")
        print("-" * 60)
    else:
        print("  No signals found.")

    print(f"  CSV    -> {OUTPUT_CSV}")
    print(f"  Ledger -> {LEDGER_CSV}")
    print(f"  Report -> {OUTPUT_PATH}")

    if open_browser:
        webbrowser.open(OUTPUT_PATH)


if __name__ == "__main__":
    no_browser = "--no-browser" in sys.argv
    run_institutional_scanner(open_browser=not no_browser)
