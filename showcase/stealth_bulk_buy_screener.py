"""
Stealth Directional Bulk Buy — Daily EOD Screener & Paper Trade Ledger
======================================================================
Strategy Rules (empirically validated on NSE Block/Bulk/Short deals):
  1. Exclude HFT / Algo intraday market makers & round-trip churners (>=70% churn).
  2. Non-HFT Directional Bulk Buy Value >= Rs 5.0 Cr.
  3. Directional Buy Imbalance = (Dir_Buy - Dir_Sell) / (Dir_Buy + Dir_Sell) >= +0.50.
  4. Stealth T0 Filter: Deal-day close-to-close return strictly in [-3.0%, +5.0%].
  5. Liquidity Floor: T0 Close >= Rs 20 and T0 Traded Value >= Rs 1.0 Cr.

Paper Trade Execution Rules:
  - Capital per trade : Rs 50,000 (Shares = floor(50,000 / Entry_Price))
  - Entry             : T+1 Open (SKIP if gap > +4.0% above T0 Close or UC locked)
  - Take Profit (TP)  : +20.0% above Entry_Price
  - Stop Loss (SL)    : -7.0% below Entry_Price (checked conservatively before TP)
  - Max Holding Period: 5 trading days (exit at T+5 Close if neither TP nor SL hit)
  - No Pyramiding     : Skip new signal if symbol already has an OPEN trade or
                        closed a trade within the last 5 calendar days.

Outputs:
  - outputs/buy_sell Signals/Stealth_Bulk_Buy_Signals.csv
  - outputs/buy_sell Signals/Stealth_Bulk_Buy_Paper_Ledger.csv
  - outputs/buy_sell Signals/Stealth_Bulk_Buy_Watchlist_Latest.csv

Usage:
    python src/03_scanners/stealth_bulk_buy_screener.py [--recent-days 14]
"""

import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd
import yfinance as yf

# Strategy Parameters
CAPITAL_PER_TRADE = 50_000.0
MIN_DIR_BUY_CR = 5.0
MIN_DIR_IMBALANCE = 0.50
T0_RET_MIN = -3.0
T0_RET_MAX = 5.0
MIN_PRICE = 20.0
MIN_TURNOVER_CR = 1.0
MAX_ENTRY_GAP_PCT = 4.0
TP_PCT = 20.0
SL_PCT = 7.0
MAX_HOLD_DAYS = 5
ROUND_TRIP_COST_PCT = 0.25  # 0.25% brokerage + STT + slippage on closed trades

DATA_DIR = "nse_data"
OUT_DIR = os.path.join("outputs", "buy_sell Signals")
SIGNALS_CSV = os.path.join(OUT_DIR, "Stealth_Bulk_Buy_Signals.csv")
LEDGER_CSV = os.path.join(OUT_DIR, "Stealth_Bulk_Buy_Paper_Ledger.csv")
WATCHLIST_CSV = os.path.join(OUT_DIR, "Stealth_Bulk_Buy_Watchlist_Latest.csv")

HFT_KEYWORDS = [
    "QE SECURITIES", "HRTI PRIVATE", "MICROCURVES", "JUNOMONETA",
    "ALPHAGREP", "NK SECURITIES", "IRAGE BROKING", "JUMP TRADING",
    "BLITZQUANT", "ALGOCORE", "GRAVITON", "AARDVARK", "MANSI SHARE",
    "SETU SECURITIES", "GKN SECURITIES", "SWASTIKA INVESTMART",
    "L7 HITECH", "ACME CAPITAL", "JAINAM BROKING", "MULTIPLIER SHARE",
    "ELIXIR WEALTH", "MUSIGMA SECURITIES", "NEO APEX", "J4S FINANCIAL",
    "ARIHANT CAPITAL", "BULLPULSE", "XTX MARKETS", "TOWER RESEARCH",
    "OPTIVER", "CITADEL", "IMC TRADING", "MILLENNIUM",
]


def is_hft_client(name: str) -> bool:
    u = str(name).upper()
    return any(k in u for k in HFT_KEYWORDS)


def load_clean_bulk_deals(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """Load and deduplicate NSE bulk deals across daily folders and master CSV."""
    daily_files = sorted(glob.glob(os.path.join(data_dir, "20*", "bulk_deals.csv")))
    frames = []
    for f in daily_files:
        pull_date = os.path.basename(os.path.dirname(f))
        try:
            df = pd.read_csv(f)
            if len(df) == 0:
                continue
            df["pull_date"] = pull_date
            frames.append(df)
        except Exception:
            continue

    daily_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(daily_df) > 0:
        daily_df["deal_dt"] = pd.to_datetime(daily_df["date"], format="%d-%b-%Y", errors="coerce")
        daily_df = daily_df.dropna(subset=["deal_dt", "symbol"])
        first_pull = daily_df.groupby("deal_dt")["pull_date"].transform("min")
        clean = daily_df[daily_df["pull_date"] == first_pull].copy()
    else:
        clean = pd.DataFrame()

    master_path = os.path.join(data_dir, "bulk_deals_master.csv")
    if os.path.exists(master_path):
        m = pd.read_csv(master_path)
        m["deal_dt"] = pd.to_datetime(m["date"], format="%d-%b-%Y", errors="coerce")
        existing_dts = set(clean["deal_dt"].unique()) if len(clean) > 0 else set()
        missing_dts = set(m["deal_dt"].dropna().unique()) - existing_dts
        if missing_dts:
            sub = m[m["deal_dt"].isin(missing_dts)].copy()
            dedup_cols = [c for c in sub.columns if c not in ("pull_date", "deal_dt")]
            sub = sub.drop_duplicates(subset=dedup_cols)
            clean = pd.concat([clean, sub], ignore_index=True)

    clean["symbol"] = clean["symbol"].astype(str).str.strip().str.upper()
    clean["qty"] = pd.to_numeric(clean["qty"], errors="coerce").fillna(0.0)
    clean["watp"] = pd.to_numeric(clean["watp"], errors="coerce").fillna(0.0)
    clean["buySell"] = clean["buySell"].astype(str).str.strip().str.upper().replace({"NAN": "", "NONE": ""})
    clean["clientName"] = clean["clientName"].astype(str).str.strip().replace({"nan": "", "None": ""})
    clean["value_cr"] = (clean["qty"] * clean["watp"]) / 1e7
    clean["deal_date"] = clean["deal_dt"].dt.strftime("%Y-%m-%d")
    return clean


def aggregate_directional_bulk(bulk: pd.DataFrame) -> pd.DataFrame:
    """Separate genuine directional buyers/sellers from HFT and intraday churners."""
    df = bulk.copy()
    df["is_hft"] = df["clientName"].apply(is_hft_client)

    piv = df.pivot_table(
        index=["deal_date", "symbol", "clientName", "is_hft"],
        columns="buySell",
        values=["qty", "value_cr"],
        aggfunc="sum",
        fill_value=0.0,
    )
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    for col in ["qty_BUY", "qty_SELL", "value_cr_BUY", "value_cr_SELL"]:
        if col not in piv.columns:
            piv[col] = 0.0

    piv["churn_qty"] = np.minimum(piv["qty_BUY"], piv["qty_SELL"])
    piv["gross_qty"] = piv["qty_BUY"] + piv["qty_SELL"]
    piv["net_qty"] = piv["qty_BUY"] - piv["qty_SELL"]
    piv["net_val_cr"] = piv["value_cr_BUY"] - piv["value_cr_SELL"]
    piv["is_roundtrip"] = (piv["churn_qty"] > 0) & ((2.0 * piv["churn_qty"]) / (piv["gross_qty"] + 1e-9) >= 0.70)
    piv["is_directional"] = (~piv["is_hft"]) & (~piv["is_roundtrip"]) & (piv["net_qty"].abs() > 0)

    rows = []
    for (dt, sym), g in piv.groupby(["deal_date", "symbol"], sort=True):
        gross_qty = g["gross_qty"].sum()
        churn_ratio = (2.0 * g["churn_qty"].sum() / gross_qty) if gross_qty > 0 else 0.0
        dir_g = g[g["is_directional"]]
        dir_buy_val = dir_g.loc[dir_g["net_val_cr"] > 0, "net_val_cr"].sum()
        dir_sell_val = (-dir_g.loc[dir_g["net_val_cr"] < 0, "net_val_cr"]).sum()
        dir_gross_val = dir_buy_val + dir_sell_val
        dir_imbalance = (dir_buy_val - dir_sell_val) / dir_gross_val if dir_gross_val > 0 else 0.0

        # Pre-filter to directional bulk buy candidates to minimize OHLCV downloads
        if dir_buy_val >= MIN_DIR_BUY_CR and dir_imbalance >= MIN_DIR_IMBALANCE:
            top_buyers = (
                dir_g[dir_g["net_val_cr"] > 0]
                .sort_values("net_val_cr", ascending=False)["clientName"]
                .head(3)
                .tolist()
            )
            rows.append({
                "deal_date": dt,
                "symbol": sym,
                "dir_buy_cr": round(dir_buy_val, 2),
                "dir_sell_cr": round(dir_sell_val, 2),
                "dir_imbalance": round(dir_imbalance, 3),
                "churn_ratio": round(churn_ratio, 3),
                "n_dir_buyers": int((dir_g["net_val_cr"] > 0).sum()),
                "top_buyers": "; ".join(top_buyers),
            })

    return pd.DataFrame(rows)


def fetch_ohlcv_for_candidates(symbols: list[str], start_date: str, end_date: str) -> dict:
    """Download NSE daily OHLCV via yfinance for candidate symbols."""
    sym_data = {}
    if not symbols:
        return sym_data

    batch_size = 80
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        tickers = [f"{s}.NS" for s in batch]
        try:
            data = yf.download(
                tickers,
                start=start_date,
                end=end_date,
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=False,
            )
        except Exception as e:
            print(f"[warn] yfinance batch error: {e}")
            continue

        for s, tk in zip(batch, tickers):
            try:
                if len(tickers) == 1:
                    sub = data.copy()
                    if isinstance(sub.columns, pd.MultiIndex):
                        sub.columns = sub.columns.get_level_values(0)
                elif tk in data.columns.get_level_values(0):
                    sub = data[tk].copy()
                else:
                    continue
                sub = sub.dropna(subset=["Close"])
                if len(sub) == 0:
                    continue
                sub["date"] = pd.to_datetime(sub.index).strftime("%Y-%m-%d")
                sub = sub.reset_index(drop=True).sort_values("date").drop_duplicates(subset=["date"])
                sub["open"] = pd.to_numeric(sub["Open"], errors="coerce")
                sub["high"] = pd.to_numeric(sub["High"], errors="coerce")
                sub["low"] = pd.to_numeric(sub["Low"], errors="coerce")
                sub["close"] = pd.to_numeric(sub["Close"], errors="coerce")
                sub["volume"] = pd.to_numeric(sub["Volume"], errors="coerce").fillna(0.0)
                sub["prev_close"] = sub["close"].shift(1)
                sub["ret_t0"] = (sub["close"] / sub["prev_close"] - 1.0) * 100.0
                sub["turnover_cr"] = (sub["close"] * sub["volume"]) / 1e7
                sym_data[s] = sub.reset_index(drop=True)
            except Exception:
                continue
    return sym_data


def build_signals_and_ledger(cands: pd.DataFrame, sym_data: dict):
    """Apply Stealth T0 + liquidity filters and simulate ₹50K paper trade ledger."""
    cands = cands.sort_values(["deal_date", "dir_buy_cr"], ascending=[True, False]).reset_index(drop=True)

    signal_rows = []
    ledger_rows = []
    active_until = {}  # symbol -> last active/cooldown date (pd.Timestamp)
    trade_counter = 0

    for _, r in cands.iterrows():
        sym = r["symbol"]
        dt = r["deal_date"]
        if sym not in sym_data:
            continue
        gdf = sym_data[sym]
        matches = gdf.index[gdf["date"] == dt].tolist()
        if not matches:
            continue
        i0 = matches[0]
        row0 = gdf.iloc[i0]

        close_t0 = float(row0["close"])
        ret_t0 = float(row0["ret_t0"]) if pd.notna(row0["ret_t0"]) else np.nan
        turnover_cr = float(row0["turnover_cr"]) if pd.notna(row0["turnover_cr"]) else 0.0

        # Apply Stealth T0 & Liquidity filters
        if not np.isfinite(ret_t0) or not (T0_RET_MIN <= ret_t0 <= T0_RET_MAX):
            continue
        if close_t0 < MIN_PRICE or turnover_cr < MIN_TURNOVER_CR:
            continue

        max_entry_cap = round(close_t0 * (1.0 + MAX_ENTRY_GAP_PCT / 100.0), 2)
        dt_ts = pd.Timestamp(dt)

        # Check no-pyramiding cooldown
        if sym in active_until and (dt_ts - active_until[sym]).days <= 5:
            signal_rows.append({
                "Signal_Date": dt,
                "Symbol": sym,
                "T0_Close": round(close_t0, 2),
                "T0_Ret_Pct": round(ret_t0, 2),
                "T0_Turnover_Cr": round(turnover_cr, 2),
                "Dir_Buy_Cr": r["dir_buy_cr"],
                "Dir_Imbalance": r["dir_imbalance"],
                "Max_Entry_Cap": max_entry_cap,
                "Action_Status": "SKIPPED_ACTIVE_COOLDOWN",
                "Top_Buyers": r["top_buyers"],
            })
            continue

        # Check if T+1 trading day exists yet
        if i0 + 1 >= len(gdf):
            # Signal from latest session -> pending entry at next market open
            trade_counter += 1
            tid = f"SBB-{trade_counter:04d}"
            est_shares = int(CAPITAL_PER_TRADE // close_t0)
            signal_rows.append({
                "Signal_Date": dt,
                "Symbol": sym,
                "T0_Close": round(close_t0, 2),
                "T0_Ret_Pct": round(ret_t0, 2),
                "T0_Turnover_Cr": round(turnover_cr, 2),
                "Dir_Buy_Cr": r["dir_buy_cr"],
                "Dir_Imbalance": r["dir_imbalance"],
                "Max_Entry_Cap": max_entry_cap,
                "Action_Status": "PENDING_NEXT_OPEN",
                "Top_Buyers": r["top_buyers"],
            })
            ledger_rows.append({
                "Trade_ID": tid,
                "Symbol": sym,
                "Status": "PENDING_NEXT_OPEN",
                "Signal_Date": dt,
                "Entry_Date": "NEXT_OPEN",
                "Entry_Price": np.nan,
                "Max_Entry_Cap": max_entry_cap,
                "Target_Price_20Pct": round(close_t0 * (1.0 + TP_PCT / 100.0), 2),
                "Stop_Loss_7Pct": round(close_t0 * (1.0 - SL_PCT / 100.0), 2),
                "Shares": est_shares,
                "Capital_Rs": round(est_shares * close_t0, 2),
                "Dir_Buy_Cr": r["dir_buy_cr"],
                "Dir_Imbalance": r["dir_imbalance"],
                "T0_Ret_Pct": round(ret_t0, 2),
                "T1_Gap_Pct": np.nan,
                "Exit_Date": "",
                "Exit_Price": np.nan,
                "Exit_Reason": "",
                "Current_Price": round(close_t0, 2),
                "Current_Value": round(est_shares * close_t0, 2),
                "Holding_Days": 0,
                "PnL_Rs": 0.0,
                "PnL_Pct": 0.0,
                "Top_Buyers": r["top_buyers"],
            })
            active_until[sym] = dt_ts
            continue

        # T+1 exists -> check opening gap & upper-circuit lock
        i1 = i0 + 1
        row1 = gdf.iloc[i1]
        entry_px = float(row1["open"])
        entry_dt = str(row1["date"])
        gap_pct = (entry_px / close_t0 - 1.0) * 100.0
        is_uc_lock = (
            abs(float(row1["open"]) - float(row1["high"])) < 1e-6
            and abs(float(row1["open"]) - float(row1["low"])) < 1e-6
            and gap_pct > 3.5
        )

        if is_uc_lock or gap_pct > MAX_ENTRY_GAP_PCT:
            reason = "SKIPPED_UC_LOCK" if is_uc_lock else f"SKIPPED_GAP_UP (+{gap_pct:.1f}%)"
            signal_rows.append({
                "Signal_Date": dt,
                "Symbol": sym,
                "T0_Close": round(close_t0, 2),
                "T0_Ret_Pct": round(ret_t0, 2),
                "T0_Turnover_Cr": round(turnover_cr, 2),
                "Dir_Buy_Cr": r["dir_buy_cr"],
                "Dir_Imbalance": r["dir_imbalance"],
                "Max_Entry_Cap": max_entry_cap,
                "Action_Status": reason,
                "Top_Buyers": r["top_buyers"],
            })
            continue

        # Valid paper trade entry!
        shares = int(CAPITAL_PER_TRADE // entry_px)
        if shares <= 0:
            continue
        capital = round(shares * entry_px, 2)
        tp_px = round(entry_px * (1.0 + TP_PCT / 100.0), 2)
        sl_px = round(entry_px * (1.0 - SL_PCT / 100.0), 2)

        trade_counter += 1
        tid = f"SBB-{trade_counter:04d}"

        end_i = min(i0 + MAX_HOLD_DAYS, len(gdf) - 1)
        status = "OPEN"
        exit_dt = ""
        exit_px = np.nan
        exit_reason = ""
        hold_days = 0

        for k in range(i1, end_i + 1):
            hold_days = k - i1 + 1
            bar = gdf.iloc[k]
            op_k, hi_k, lo_k, cl_k = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
            dt_k = str(bar["date"])

            # Conservative order: check SL first
            if lo_k <= sl_px:
                exit_px = op_k if (k > i1 and op_k <= sl_px) else sl_px
                exit_dt = dt_k
                exit_reason = f"STOP_LOSS_-{int(SL_PCT)}%"
                status = "CLOSED"
                break
            if hi_k >= tp_px:
                exit_px = op_k if (k > i1 and op_k >= tp_px) else tp_px
                exit_dt = dt_k
                exit_reason = f"TARGET_+{int(TP_PCT)}%"
                status = "CLOSED"
                break
            if hold_days == MAX_HOLD_DAYS:
                exit_px = cl_k
                exit_dt = dt_k
                exit_reason = f"TIME_EXIT_{MAX_HOLD_DAYS}D"
                status = "CLOSED"
                break

        latest_bar = gdf.iloc[end_i]
        cur_px = float(exit_px) if status == "CLOSED" else float(latest_bar["close"])
        cur_val = round(shares * cur_px, 2)

        if status == "CLOSED":
            cost_rs = capital * (ROUND_TRIP_COST_PCT / 100.0)
            pnl_rs = round((exit_px - entry_px) * shares - cost_rs, 2)
            pnl_pct = round((pnl_rs / capital) * 100.0, 2)
            active_until[sym] = pd.Timestamp(exit_dt)
        else:
            pnl_rs = round((cur_px - entry_px) * shares, 2)
            pnl_pct = round((pnl_rs / capital) * 100.0, 2)
            active_until[sym] = pd.Timestamp(str(latest_bar["date"]))

        signal_rows.append({
            "Signal_Date": dt,
            "Symbol": sym,
            "T0_Close": round(close_t0, 2),
            "T0_Ret_Pct": round(ret_t0, 2),
            "T0_Turnover_Cr": round(turnover_cr, 2),
            "Dir_Buy_Cr": r["dir_buy_cr"],
            "Dir_Imbalance": r["dir_imbalance"],
            "Max_Entry_Cap": max_entry_cap,
            "Action_Status": f"{status} ({exit_reason})" if status == "CLOSED" else f"OPEN (Day {hold_days}/5)",
            "Top_Buyers": r["top_buyers"],
        })

        ledger_rows.append({
            "Trade_ID": tid,
            "Symbol": sym,
            "Status": status,
            "Signal_Date": dt,
            "Entry_Date": entry_dt,
            "Entry_Price": round(entry_px, 2),
            "Max_Entry_Cap": max_entry_cap,
            "Target_Price_20Pct": tp_px,
            "Stop_Loss_7Pct": sl_px,
            "Shares": shares,
            "Capital_Rs": capital,
            "Dir_Buy_Cr": r["dir_buy_cr"],
            "Dir_Imbalance": r["dir_imbalance"],
            "T0_Ret_Pct": round(ret_t0, 2),
            "T1_Gap_Pct": round(gap_pct, 2),
            "Exit_Date": exit_dt,
            "Exit_Price": round(exit_px, 2) if pd.notna(exit_px) else np.nan,
            "Exit_Reason": exit_reason,
            "Current_Price": round(cur_px, 2),
            "Current_Value": cur_val,
            "Holding_Days": hold_days,
            "PnL_Rs": pnl_rs,
            "PnL_Pct": pnl_pct,
            "Top_Buyers": r["top_buyers"],
        })

    return pd.DataFrame(signal_rows), pd.DataFrame(ledger_rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Stealth Directional Bulk Buy EOD Screener & Paper Ledger")
    parser.add_argument("--recent-days", type=int, default=14, help="Lookback calendar days for recent watchlist display")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 95)
    print("  STEALTH DIRECTIONAL BULK BUY — DAILY EOD SCREENER & PAPER TRADE LEDGER")
    print(f"  Rules: DirBuy>=Rs {MIN_DIR_BUY_CR:.0f}Cr | Imb>={MIN_DIR_IMBALANCE:.2f} | T0 [{T0_RET_MIN:+.0f}%,{T0_RET_MAX:+.0f}%] | "
          f"Cap Rs {CAPITAL_PER_TRADE:,.0f} | TP +{TP_PCT:.0f}% | SL -{SL_PCT:.0f}% | Max {MAX_HOLD_DAYS}D")
    print("=" * 95)

    bulk = load_clean_bulk_deals(DATA_DIR)
    latest_deal_dt = bulk["deal_date"].max()
    print(f"Loaded {len(bulk):,} clean bulk deals ({bulk['deal_date'].min()} to {latest_deal_dt}, {bulk['deal_date'].nunique()} dates).")

    cands = aggregate_directional_bulk(bulk)
    uniq_syms = sorted(cands["symbol"].unique())
    print(f"Pre-filtered {len(cands)} directional bulk-buy candidates across {len(uniq_syms)} symbols. Fetching OHLCV...")

    start_dt = (pd.to_datetime(cands["deal_date"]).min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end_dt = (pd.Timestamp.today() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    sym_data = fetch_ohlcv_for_candidates(uniq_syms, start_dt, end_dt)
    print(f"Fetched OHLCV for {len(sym_data)}/{len(uniq_syms)} symbols.")

    signals_df, ledger_df = build_signals_and_ledger(cands, sym_data)
    signals_df.to_csv(SIGNALS_CSV, index=False)
    ledger_df.to_csv(LEDGER_CSV, index=False)

    # Recent watchlist (last N calendar days from latest_deal_dt, plus any OPEN/PENDING)
    cutoff_dt = (pd.Timestamp(latest_deal_dt) - pd.Timedelta(days=args.recent_days)).strftime("%Y-%m-%d")
    if len(signals_df) == 0:
        print("No signals generated (check network/OHLCV fetch).")
        return
    recent_signals = signals_df[signals_df["Signal_Date"] >= cutoff_dt].sort_values("Signal_Date", ascending=False)
    recent_ledger = ledger_df[
        (ledger_df["Signal_Date"] >= cutoff_dt) | (ledger_df["Status"].isin(["OPEN", "PENDING_NEXT_OPEN"]))
    ].sort_values("Signal_Date", ascending=False) if len(ledger_df) > 0 else pd.DataFrame()
    recent_ledger.to_csv(WATCHLIST_CSV, index=False)

    # Print Overall Paper Portfolio Summary
    closed = ledger_df[ledger_df["Status"] == "CLOSED"]
    open_tr = ledger_df[ledger_df["Status"] == "OPEN"]
    pend_tr = ledger_df[ledger_df["Status"] == "PENDING_NEXT_OPEN"]

    print("\n--- OVERALL PAPER PORTFOLIO PERFORMANCE (Rs 50,000 / TRADE, NET OF 0.25% COST) ---")
    if len(closed) > 0:
        wins = closed[closed["PnL_Rs"] > 0]
        losses = closed[closed["PnL_Rs"] <= 0]
        pf = wins["PnL_Rs"].sum() / abs(losses["PnL_Rs"].sum()) if len(losses) and losses["PnL_Rs"].sum() < 0 else np.inf
        print(f"Closed Trades : {len(closed)} | Win Rate: {(len(wins)/len(closed)*100):.1f}% | Profit Factor: {pf:.2f}")
        print(f"Realized P&L  : Rs {closed['PnL_Rs'].sum():+,.2f} | Avg P&L/Trade: Rs {closed['PnL_Rs'].mean():+,.2f} ({closed['PnL_Pct'].mean():+.2f}%)")
        print(f"Avg Hold Days : {closed['Holding_Days'].mean():.2f} days | Exits: {closed['Exit_Reason'].value_counts().to_dict()}")
    print(f"Active Trades : {len(open_tr)} OPEN (Unrealized: Rs {open_tr['PnL_Rs'].sum():+,.2f}) | {len(pend_tr)} PENDING_NEXT_OPEN")

    # Print Last 2 Weeks Signals & Paper Trades
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print(f"\n--- LAST {args.recent_days} DAYS SIGNALS (Signal_Date >= {cutoff_dt}) [{len(recent_signals)} signals] ---")
    if len(recent_signals) > 0:
        print(recent_signals[["Signal_Date", "Symbol", "T0_Close", "T0_Ret_Pct", "Dir_Buy_Cr", "Dir_Imbalance", "Max_Entry_Cap", "Action_Status", "Top_Buyers"]].to_string(index=False))
    else:
        print("No qualifying signals in this lookback window.")

    print(f"\n--- PAPER LEDGER: LAST {args.recent_days} DAYS & ALL ACTIVE TRADES [{len(recent_ledger)} trades] ---")
    if len(recent_ledger) > 0:
        cols = [
            "Trade_ID", "Symbol", "Status", "Signal_Date", "Entry_Date", "Entry_Price",
            "Target_Price_20Pct", "Stop_Loss_7Pct", "Shares", "Capital_Rs",
            "Exit_Date", "Exit_Price", "Exit_Reason", "Current_Price", "Holding_Days", "PnL_Rs", "PnL_Pct"
        ]
        print(recent_ledger[cols].to_string(index=False))

    print(f"\nSaved:\n  - {SIGNALS_CSV}\n  - {LEDGER_CSV}\n  - {WATCHLIST_CSV}")


if __name__ == "__main__":
    main()
