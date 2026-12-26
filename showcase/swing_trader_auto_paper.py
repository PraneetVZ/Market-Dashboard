"""
Auto Paper-Trading & 90-Day Walk-Forward Engine for Swing Trade Desk
====================================================================
Defaults:
  - Capital per trade   : Rs 50,000
  - Max concurrent open : 5 positions
  - Re-entry cooldown   : 5 calendar days after exit
  - Entry               : T+1 Open after STRONG LONG + Quality Gate (ROC5 > 0, VolSurge >= 1.0x)
                          Skip if UC locked or T+1 opening gap > +5%
  - Hard Stop Loss      : max(Entry - 2*ATR, Entry * 0.93)  [capped at -7%]
  - Trailing / BE Lock  : Once High >= T1 (Entry + 2*ATR), SL moves to max(SL, Entry, Peak - 1.5*ATR)
  - Full Target (T2)    : Entry + 3*ATR
  - Signal-Flip Exit    : Close exit if verdict drops to AVOID / SHORT
  - Max Holding Period  : 15 trading days (TIME_EXIT_15D)
  - Round-trip Cost     : 0.25% on closed trades

Output:
  - outputs/buy_sell Signals/Swing_Trader_Auto_Paper_Ledger.csv
"""

import os
import numpy as np
import pandas as pd


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _dema(s: pd.Series, n: int) -> pd.Series:
    e1 = _ema(s, n)
    return 2.0 * e1 - _ema(e1, n)


def _tema(s: pd.Series, n: int) -> pd.Series:
    e1 = _ema(s, n)
    e2 = _ema(e1, n)
    return 3.0 * e1 - 3.0 * e2 + _ema(e2, n)


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0)
    l = -d.clip(upper=0)
    ag = g.ewm(com=n - 1, adjust=False).mean()
    al = l.ewm(com=n - 1, adjust=False).mean()
    return 100.0 - 100.0 / (1.0 + ag / al.replace(0, 1e-9))


def _adx(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    rdp = h.diff()
    rdm = -l.diff()
    pdm = rdp.where((rdp > rdm) & (rdp > 0), 0.0)
    ndm = rdm.where((rdm > rdp) & (rdm > 0), 0.0)
    atr = tr.ewm(span=n, adjust=False).mean().replace(0, 1e-9)
    pdi = 100.0 * pdm.ewm(span=n, adjust=False).mean() / atr
    ndi = 100.0 * ndm.ewm(span=n, adjust=False).mean() / atr
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, 1e-9)
    return dx.ewm(span=n, adjust=False).mean()


def _atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean()


def _build_nifty_regime_map(root_dir: str, nifty_df: pd.DataFrame | None = None) -> dict:
    """Return { 'YYYY-MM-DD': market_bonus (+3 / 0 / -3) }."""
    df = None
    if nifty_df is not None and len(nifty_df) >= 50:
        tmp = nifty_df.copy()
        if isinstance(tmp.columns, pd.MultiIndex):
            tmp.columns = tmp.columns.get_level_values(0)
        if "Close" in tmp.columns:
            tmp = tmp[["Close"]].dropna()
            tmp["date"] = pd.to_datetime(tmp.index).strftime("%Y-%m-%d")
            df = tmp.rename(columns={"Close": "close"}).reset_index(drop=True)

    if df is None:
        cache_p = os.path.join(root_dir, "database", "raw_sources", "nifty_cache.csv")
        if os.path.exists(cache_p):
            try:
                tmp = pd.read_csv(cache_p)
                dt_c = next((c for c in tmp.columns if "date" in c.lower()), None)
                cl_c = next((c for c in tmp.columns if "close" in c.lower()), None)
                if dt_c and cl_c:
                    tmp["date"] = pd.to_datetime(tmp[dt_c], errors="coerce").dt.strftime("%Y-%m-%d")
                    tmp["close"] = pd.to_numeric(tmp[cl_c], errors="coerce")
                    df = tmp.dropna(subset=["date", "close"]).sort_values("date")[["date", "close"]].reset_index(drop=True)
            except Exception:
                df = None

    if df is None or len(df) < 50:
        return {}

    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    df["ma50"] = df["close"].rolling(50, min_periods=20).mean()
    df["ma200"] = df["close"].rolling(200, min_periods=50).mean()
    bonus = np.where(df["close"] > df["ma50"], 3, np.where(df["close"] >= df["ma200"], 0, -3))
    return dict(zip(df["date"].values, bonus.tolist()))


def run_auto_paper_engine(
    raw_df: pd.DataFrame,
    portfolio_symbols: list[str],
    root_dir: str,
    live_prices: dict | None = None,
    nifty_df: pd.DataFrame | None = None,
    capital_per_trade: float = 50_000.0,
    max_open_trades: int = 5,
    replay_days: int = 90,
    max_hold_days: int = 15,
    max_sl_pct: float = 7.0,
    max_gap_pct: float = 5.0,
    cooldown_days: int = 5,
    cost_pct: float = 0.25,
) -> tuple[pd.DataFrame, dict, str]:
    """
    Runs a zero-lookahead walk-forward auto paper-trading simulation over the last
    `replay_days` trading sessions of Raw_Master_Data and carries open/pending trades live.
    """
    live_prices = live_prices or {}
    regime_map = _build_nifty_regime_map(root_dir, nifty_df)
    default_bonus = list(regime_map.values())[-1] if regime_map else 0

    port_set = set(portfolio_symbols)
    sub_raw = raw_df[raw_df["SYMBOL"].isin(port_set)].copy()
    sub_raw["date_str"] = pd.to_datetime(sub_raw["DATE1"]).dt.strftime("%Y-%m-%d")
    sub_raw = sub_raw.sort_values(["SYMBOL", "date_str"]).drop_duplicates(subset=["SYMBOL", "date_str"])

    all_dates = sorted(sub_raw["date_str"].unique())
    if len(all_dates) < 10:
        return pd.DataFrame(), {}, ""

    eval_dates = all_dates[-replay_days:] if len(all_dates) > replay_days else all_dates
    eval_start = eval_dates[0]

    # Precompute daily bars + indicator scores per symbol (vectorized, strictly no lookahead)
    bars_by_date: dict[str, dict[str, dict]] = {d: {} for d in eval_dates}
    signals_by_date: dict[str, list[dict]] = {d: [] for d in eval_dates}

    for sym, g in sub_raw.groupby("SYMBOL", sort=False):
        g = g.sort_values("date_str").reset_index(drop=True)
        if len(g) < 65:
            continue

        op = pd.to_numeric(g["OPEN_PRICE"], errors="coerce") if "OPEN_PRICE" in g.columns else pd.to_numeric(g["CLOSE_PRICE"], errors="coerce")
        hi = pd.to_numeric(g["HIGH_PRICE"], errors="coerce")
        lo = pd.to_numeric(g["LOW_PRICE"], errors="coerce")
        cl = pd.to_numeric(g["CLOSE_PRICE"], errors="coerce")
        vo = pd.to_numeric(g["TTL_TRD_QNTY"], errors="coerce").fillna(0.0)
        tr = pd.to_numeric(g["NO_OF_TRADES"], errors="coerce").fillna(1.0) if "NO_OF_TRADES" in g.columns else pd.Series(1.0, index=g.index)

        d7 = _dema(cl, 7)
        t63 = _tema(cl, 63)
        e50 = _ema(cl, 50)
        e200 = _ema(cl, 200)
        rsi = _rsi(cl, 14)
        adx = _adx(hi, lo, cl, 14)
        atr = _atr(hi, lo, cl, 14)
        vsurge = vo / vo.rolling(20, min_periods=1).mean().replace(0, 1.0)
        ats = vo / tr.replace(0, 1.0)
        atss = ats / ats.rolling(20, min_periods=1).mean().replace(0, 1.0)
        h52 = hi.rolling(252, min_periods=50).max()
        r5 = (cl - cl.shift(5)) / cl.shift(5).replace(0, 1e-9) * 100.0
        r10 = (cl - cl.shift(10)) / cl.shift(10).replace(0, 1e-9) * 100.0
        r21 = (cl - cl.shift(21)) / cl.shift(21).replace(0, 1e-9) * 100.0

        crossed_up = (d7.shift(1) < t63.shift(1)) & (d7 >= t63)
        gap_pct = (d7 - t63) / t63.replace(0, 1e-9) * 100.0
        from52w = (cl - h52) / h52.replace(0, 1e-9) * 100.0

        ts = (
            (d7 > t63).astype(int)
            + crossed_up.astype(int)
            + (cl > e50).astype(int)
            + (cl > e200).astype(int)
            + (from52w >= -15.0).astype(int)
            + (gap_pct > 0.5).astype(int)
        )
        ms = (
            (r5 > 1.0).astype(int)
            + (r10 > 2.0).astype(int)
            + (r21 > 4.0).astype(int)
            + (vsurge > 1.5).astype(int)
            + (atss > 1.5).astype(int)
            + ((rsi >= 50.0) & (rsi <= 72.0)).astype(int)
            + (adx > 20.0).astype(int)
        )

        # Bearish trend/momentum for signal-flip exit check
        ts_s = (
            (d7 < t63).astype(int)
            + ((d7.shift(1) > t63.shift(1)) & (d7 <= t63)).astype(int)
            + (cl < e50).astype(int)
            + (cl < e200).astype(int)
            + (from52w <= -30.0).astype(int)
            + (gap_pct < -0.5).astype(int)
        )
        ms_s = (
            (r5 < -1.0).astype(int)
            + (r10 < -2.0).astype(int)
            + (r21 < -4.0).astype(int)
            + (vsurge > 1.5).astype(int)
            + (atss > 1.5).astype(int)
            + ((rsi >= 30.0) & (rsi <= 45.0)).astype(int)
            + (adx > 20.0).astype(int)
        )

        dates_arr = g["date_str"].values
        start_idx = int(np.searchsorted(dates_arr, eval_start))
        for i in range(max(65, start_idx), len(g)):
            d = str(dates_arr[i])
            if d not in bars_by_date:
                continue
            mkt_b = int(regime_map.get(d, default_bonus))
            tot = int(ts.iloc[i] + ms.iloc[i] + mkt_b)
            tot_s = int(ts_s.iloc[i] + ms_s.iloc[i] - mkt_b)
            rsi_i = float(rsi.iloc[i])
            adx_i = float(adx.iloc[i])
            r5_i = float(r5.iloc[i])
            vs_i = float(vsurge.iloc[i])
            atr_i = float(atr.iloc[i])
            cl_i = float(cl.iloc[i])
            op_i = float(op.iloc[i]) if pd.notna(op.iloc[i]) and op.iloc[i] > 0 else cl_i
            hi_i = float(hi.iloc[i]) if pd.notna(hi.iloc[i]) else cl_i
            lo_i = float(lo.iloc[i]) if pd.notna(lo.iloc[i]) else cl_i

            is_strong = (tot >= 12) and (ts.iloc[i] >= 4) and (ms.iloc[i] >= 4) and (55.0 <= rsi_i <= 70.0) and (adx_i > 20.0)
            is_quality = is_strong and (r5_i > 0.0) and (vs_i >= 1.0)
            if is_strong:
                verdict = "STRONG LONG"
            elif tot >= 9:
                verdict = "LONG SETUP"
            elif tot_s >= 10:
                verdict = "STRONG SHORT"
            elif tot_s >= 8:
                verdict = "SHORT SETUP"
            elif tot >= 5 or tot_s >= 5:
                verdict = "WATCH"
            else:
                verdict = "AVOID"

            bars_by_date[d][sym] = {
                "open": op_i, "high": hi_i, "low": lo_i, "close": cl_i,
                "atr": atr_i, "verdict": verdict, "score": tot,
            }
            if is_quality and cl_i >= 20.0:
                signals_by_date[d].append({
                    "symbol": sym, "score": tot, "vol_surge": vs_i, "roc5": r5_i,
                    "close": cl_i, "atr": atr_i, "rsi": rsi_i, "adx": adx_i,
                })

    # ── Walk-Forward Portfolio Simulation (Chronological, Zero Lookahead) ──
    open_positions: dict[str, dict] = {}
    closed_trades: list[dict] = []
    pending_entries: list[dict] = []  # signals queued from yesterday's close -> enter at today's open
    last_exit_dt: dict[str, pd.Timestamp] = {}
    trade_seq = 0
    latest_date = eval_dates[-1]

    for d in eval_dates:
        d_ts = pd.Timestamp(d)
        day_bars = bars_by_date[d]

        # 1. Execute queued entries from previous day's EOD signals at TODAY'S OPEN
        if pending_entries:
            # Rank by Score desc, Vol_Surge desc, ROC5 desc
            pending_entries.sort(key=lambda x: (x["score"], x["vol_surge"], x["roc5"]), reverse=True)
            for sig in pending_entries:
                if len(open_positions) >= max_open_trades:
                    break
                sym = sig["symbol"]
                if sym in open_positions:
                    continue
                if sym in last_exit_dt and (d_ts - last_exit_dt[sym]).days <= cooldown_days:
                    continue
                bar = day_bars.get(sym)
                if not bar:
                    continue
                entry_px = bar["open"]
                c0 = sig["close"]
                gap = (entry_px / c0 - 1.0) * 100.0 if c0 > 0 else 0.0
                is_uc = (abs(bar["open"] - bar["high"]) < 1e-6) and (abs(bar["open"] - bar["low"]) < 1e-6) and (gap > 3.5)
                if is_uc or gap > max_gap_pct or entry_px <= 0:
                    continue
                shares = int(capital_per_trade // entry_px)
                if shares <= 0:
                    continue

                atr_val = sig["atr"] if sig["atr"] > 0 else entry_px * 0.03
                hard_sl = max(entry_px - 2.0 * atr_val, entry_px * (1.0 - max_sl_pct / 100.0))
                t1_px = entry_px + 2.0 * atr_val
                t2_px = entry_px + 3.0 * atr_val

                trade_seq += 1
                open_positions[sym] = {
                    "Trade_ID": f"STD-{trade_seq:04d}",
                    "Symbol": sym,
                    "Status": "OPEN",
                    "Signal_Date": sig["signal_date"],
                    "Signal_Score": sig["score"],
                    "Entry_Date": d,
                    "Entry_Price": round(entry_px, 2),
                    "Initial_SL": round(hard_sl, 2),
                    "Active_SL": round(hard_sl, 2),
                    "Peak_Price": round(entry_px, 2),
                    "T1_Price": round(t1_px, 2),
                    "T2_Price": round(t2_px, 2),
                    "ATR_Entry": round(atr_val, 2),
                    "T1_Hit": False,
                    "Shares": shares,
                    "Capital_Rs": round(shares * entry_px, 2),
                    "Holding_Days": 0,
                    "T1_Gap_Pct": round(gap, 2),
                    "Vol_Surge": round(sig["vol_surge"], 2),
                    "ROC5": round(sig["roc5"], 2),
                }
            pending_entries = []

        # 2. Manage all currently OPEN positions against today's bar
        to_close = []
        for sym, pos in list(open_positions.items()):
            bar = day_bars.get(sym)
            if not bar:
                continue
            pos["Holding_Days"] += 1
            op_k, hi_k, lo_k, cl_k = bar["open"], bar["high"], bar["low"], bar["close"]
            is_entry_day = (pos["Entry_Date"] == d)

            # Conservative stop check first
            if lo_k <= pos["Active_SL"]:
                exit_px = op_k if ((not is_entry_day) and op_k <= pos["Active_SL"]) else pos["Active_SL"]
                reason = "TRAIL_SL_LOCK" if pos["T1_Hit"] else "HARD_SL"
                to_close.append((sym, exit_px, reason))
                continue

            # Update Peak & T1 Breakeven / Trailing Lock
            if hi_k > pos["Peak_Price"]:
                pos["Peak_Price"] = round(hi_k, 2)
            if (not pos["T1_Hit"]) and hi_k >= pos["T1_Price"]:
                pos["T1_Hit"] = True
                new_sl = max(pos["Active_SL"], pos["Entry_Price"], pos["Peak_Price"] - 1.5 * pos["ATR_Entry"])
                pos["Active_SL"] = round(new_sl, 2)
            elif pos["T1_Hit"]:
                new_sl = max(pos["Active_SL"], pos["Entry_Price"], pos["Peak_Price"] - 1.5 * pos["ATR_Entry"])
                pos["Active_SL"] = round(new_sl, 2)

            # Full Target T2
            if hi_k >= pos["T2_Price"]:
                exit_px = op_k if ((not is_entry_day) and op_k >= pos["T2_Price"]) else pos["T2_Price"]
                to_close.append((sym, exit_px, "TARGET_T2"))
                continue

            # Signal-flip exit at close
            if bar["verdict"] in ("AVOID", "SHORT SETUP", "STRONG SHORT"):
                to_close.append((sym, cl_k, f"SIGNAL_FLIP_{bar['verdict'].replace(' ', '_')}"))
                continue

            # Max holding period exit
            if pos["Holding_Days"] >= max_hold_days:
                to_close.append((sym, cl_k, f"TIME_EXIT_{max_hold_days}D"))
                continue

        for sym, exit_px, reason in to_close:
            pos = open_positions.pop(sym)
            cap = pos["Capital_Rs"]
            cost_rs = cap * (cost_pct / 100.0)
            net_pnl = (exit_px - pos["Entry_Price"]) * pos["Shares"] - cost_rs
            net_pct = (net_pnl / cap) * 100.0 if cap > 0 else 0.0
            pos.update({
                "Status": "CLOSED",
                "Exit_Date": d,
                "Exit_Price": round(exit_px, 2),
                "Exit_Reason": reason,
                "Current_Price": round(exit_px, 2),
                "Net_PnL_Rs": round(net_pnl, 2),
                "Net_PnL_Pct": round(net_pct, 2),
            })
            closed_trades.append(pos)
            last_exit_dt[sym] = d_ts

        # 3. Queue today's qualifying EOD signals for NEXT trading day's open
        for sig in signals_by_date[d]:
            s_copy = dict(sig)
            s_copy["signal_date"] = d
            pending_entries.append(s_copy)

    # 4. Mark-to-market remaining OPEN positions using live_prices (fallback latest close)
    open_list = []
    for sym, pos in open_positions.items():
        last_bar = bars_by_date[latest_date].get(sym)
        cur_px = float(live_prices.get(sym, last_bar["close"] if last_bar else pos["Entry_Price"]))
        unr_pnl = (cur_px - pos["Entry_Price"]) * pos["Shares"]
        unr_pct = (unr_pnl / pos["Capital_Rs"]) * 100.0 if pos["Capital_Rs"] > 0 else 0.0
        pos.update({
            "Exit_Date": "",
            "Exit_Price": np.nan,
            "Exit_Reason": "",
            "Current_Price": round(cur_px, 2),
            "Net_PnL_Rs": round(unr_pnl, 2),
            "Net_PnL_Pct": round(unr_pct, 2),
        })
        open_list.append(pos)

    # 5. Any signals queued from latest_date become PENDING_NEXT_OPEN (up to available slots)
    pending_list = []
    slots_free = max(0, max_open_trades - len(open_list))
    if pending_entries and slots_free > 0:
        pending_entries.sort(key=lambda x: (x["score"], x["vol_surge"], x["roc5"]), reverse=True)
        for sig in pending_entries:
            if len(pending_list) >= slots_free:
                break
            sym = sig["symbol"]
            if sym in open_positions:
                continue
            if sym in last_exit_dt and (pd.Timestamp(latest_date) - last_exit_dt[sym]).days <= cooldown_days:
                continue
            c0 = sig["close"]
            atr_val = sig["atr"] if sig["atr"] > 0 else c0 * 0.03
            est_sh = int(capital_per_trade // c0)
            trade_seq += 1
            pending_list.append({
                "Trade_ID": f"STD-{trade_seq:04d}",
                "Symbol": sym,
                "Status": "PENDING_NEXT_OPEN",
                "Signal_Date": sig["signal_date"],
                "Signal_Score": sig["score"],
                "Entry_Date": "NEXT_OPEN",
                "Entry_Price": np.nan,
                "Initial_SL": round(max(c0 - 2.0 * atr_val, c0 * (1.0 - max_sl_pct / 100.0)), 2),
                "Active_SL": round(max(c0 - 2.0 * atr_val, c0 * (1.0 - max_sl_pct / 100.0)), 2),
                "Peak_Price": round(c0, 2),
                "T1_Price": round(c0 + 2.0 * atr_val, 2),
                "T2_Price": round(c0 + 3.0 * atr_val, 2),
                "ATR_Entry": round(atr_val, 2),
                "T1_Hit": False,
                "Shares": est_sh,
                "Capital_Rs": round(est_sh * c0, 2),
                "Holding_Days": 0,
                "T1_Gap_Pct": np.nan,
                "Vol_Surge": round(sig["vol_surge"], 2),
                "ROC5": round(sig["roc5"], 2),
                "Exit_Date": "",
                "Exit_Price": np.nan,
                "Exit_Reason": f"MAX_ENTRY <= Rs {c0 * (1 + max_gap_pct/100):.2f}",
                "Current_Price": round(c0, 2),
                "Net_PnL_Rs": 0.0,
                "Net_PnL_Pct": 0.0,
            })

    ledger_cols = [
        "Trade_ID", "Symbol", "Status", "Signal_Date", "Signal_Score",
        "Entry_Date", "Entry_Price", "Initial_SL", "Active_SL", "Peak_Price",
        "T1_Price", "T2_Price", "Shares", "Capital_Rs",
        "Exit_Date", "Exit_Price", "Exit_Reason", "Current_Price",
        "Holding_Days", "Net_PnL_Rs", "Net_PnL_Pct", "Vol_Surge", "ROC5",
    ]
    all_rows = closed_trades + open_list + pending_list
    ledger_df = pd.DataFrame(all_rows)
    if len(ledger_df) > 0:
        for c in ledger_cols:
            if c not in ledger_df.columns:
                ledger_df[c] = ""
        ledger_df = ledger_df[ledger_cols]
    else:
        ledger_df = pd.DataFrame(columns=ledger_cols)

    out_dir = os.path.join(root_dir, "outputs", "buy_sell Signals")
    os.makedirs(out_dir, exist_ok=True)
    ledger_path = os.path.join(out_dir, "Swing_Trader_Auto_Paper_Ledger.csv")
    ledger_df.to_csv(ledger_path, index=False)

    # Compute Performance Summary
    cdf = ledger_df[ledger_df["Status"] == "CLOSED"]
    odf = ledger_df[ledger_df["Status"] == "OPEN"]
    pdf = ledger_df[ledger_df["Status"] == "PENDING_NEXT_OPEN"]

    wins = cdf[cdf["Net_PnL_Rs"] > 0]
    losses = cdf[cdf["Net_PnL_Rs"] <= 0]
    win_rate = (len(wins) / len(cdf) * 100.0) if len(cdf) > 0 else 0.0
    pf = (wins["Net_PnL_Rs"].sum() / abs(losses["Net_PnL_Rs"].sum())) if (len(losses) > 0 and losses["Net_PnL_Rs"].sum() < 0) else (float("inf") if len(wins) > 0 else 0.0)
    realized_pnl = float(cdf["Net_PnL_Rs"].sum()) if len(cdf) > 0 else 0.0
    unrealized_pnl = float(odf["Net_PnL_Rs"].sum()) if len(odf) > 0 else 0.0
    avg_pnl_pct = float(cdf["Net_PnL_Pct"].mean()) if len(cdf) > 0 else 0.0
    avg_win_pct = float(wins["Net_PnL_Pct"].mean()) if len(wins) > 0 else 0.0
    avg_loss_pct = float(losses["Net_PnL_Pct"].mean()) if len(losses) > 0 else 0.0
    avg_hold = float(cdf["Holding_Days"].mean()) if len(cdf) > 0 else 0.0

    # Max Drawdown on cumulative closed equity curve
    max_dd = 0.0
    if len(cdf) > 0:
        eq = cdf.sort_values("Exit_Date")["Net_PnL_Rs"].cumsum().values
        peak_eq = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
        dd = eq - peak_eq
        max_dd = float(dd.min())

    summary = {
        "replay_window": f"{eval_dates[0]} to {eval_dates[-1]} ({len(eval_dates)} trading days)",
        "capital_per_trade": capital_per_trade,
        "max_open_trades": max_open_trades,
        "closed_trades": len(cdf),
        "open_trades": len(odf),
        "pending_trades": len(pdf),
        "win_rate": round(win_rate, 1),
        "profit_factor": round(pf, 2) if np.isfinite(pf) else 99.9,
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "total_pnl": round(realized_pnl + unrealized_pnl, 2),
        "avg_pnl_pct": round(avg_pnl_pct, 2),
        "avg_win_pct": round(avg_win_pct, 2),
        "avg_loss_pct": round(avg_loss_pct, 2),
        "avg_hold_days": round(avg_hold, 1),
        "max_dd_rs": round(max_dd, 2),
        "exit_breakdown": cdf["Exit_Reason"].value_counts().to_dict() if len(cdf) > 0 else {},
        "ledger_path": ledger_path,
    }

    scorecard_html = _build_scorecard_html(summary, odf, pdf, cdf)
    return ledger_df, summary, scorecard_html


def _build_scorecard_html(summary: dict, odf: pd.DataFrame, pdf: pd.DataFrame, cdf: pd.DataFrame) -> str:
    pnl_cls = "cp" if summary["realized_pnl"] >= 0 else "cn"
    unr_cls = "cp" if summary["unrealized_pnl"] >= 0 else "cn"
    exits_str = " | ".join(f"{k}: <b>{v}</b>" for k, v in summary["exit_breakdown"].items()) or "None yet"

    def _rows(frame: pd.DataFrame, is_closed: bool) -> str:
        if len(frame) == 0:
            return "<tr><td colspan='10' style='text-align:center;color:#8b949e;padding:12px;'>No trades in this bucket.</td></tr>"
        out = ""
        for _, r in frame.iterrows():
            pcls = "cp" if float(r["Net_PnL_Rs"]) >= 0 else "cn"
            ep = f"&#8377;{float(r['Entry_Price']):,.2f}" if pd.notna(r["Entry_Price"]) else "NEXT OPEN"
            xp = f"&#8377;{float(r['Exit_Price']):,.2f}" if (is_closed and pd.notna(r["Exit_Price"])) else f"&#8377;{float(r['Current_Price']):,.2f}"
            dt2 = r["Exit_Date"] if is_closed else r["Exit_Reason"]
            out += (
                f"<tr>"
                f"<td><b>{r['Symbol']}</b></td>"
                f"<td><span class='badge' style='background:rgba(56,189,248,.15);color:#38bdf8;'>{r['Status']}</span></td>"
                f"<td>{r['Entry_Date']}</td>"
                f"<td class='n'>{ep}</td>"
                f"<td class='n'>{xp}</td>"
                f"<td class='n cn'>&#8377;{float(r['Active_SL']):,.2f}</td>"
                f"<td class='n cp'>&#8377;{float(r['T2_Price']):,.2f}</td>"
                f"<td class='n'>{int(r['Holding_Days'])}d</td>"
                f"<td class='n {pcls}'><b>&#8377;{float(r['Net_PnL_Rs']):+,.0f} ({float(r['Net_PnL_Pct']):+.2f}%)</b></td>"
                f"<td style='color:#8b949e;font-size:11px;'>{r['Exit_Reason'] if is_closed else dt2}</td>"
                f"</tr>"
            )
        return out

    active_df = pd.concat([odf, pdf], ignore_index=True)
    recent_closed = cdf.sort_values("Exit_Date", ascending=False).head(10)

    return f"""
<div style="margin:18px 24px;padding:18px 20px;background:#161b22;border:1px solid #30363d;border-radius:10px;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
    <div>
      <h2 style="margin:0;font-size:16px;color:#e6edf3;">&#x1F916; Auto Paper-Trading Performance Scorecard (90-Day Walk-Forward + Live)</h2>
      <div style="font-size:12px;color:#8b949e;margin-top:3px;">
        Window: {summary['replay_window']} &nbsp;|&nbsp; &#8377;{summary['capital_per_trade']:,.0f}/trade &nbsp;|&nbsp; Max {summary['max_open_trades']} Open &nbsp;|&nbsp; STRONG LONG + Quality Gate (ROC5&gt;0, Vol&ge;1x) &nbsp;|&nbsp; SL max(&minus;2&times;ATR,&minus;7%) &nbsp;|&nbsp; T1 BE/Trail &nbsp;|&nbsp; T2 +3&times;ATR &nbsp;|&nbsp; Max 15D
      </div>
    </div>
    <div style="font-size:11px;color:#8b949e;">Exits: {exits_str}</div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin-bottom:16px;">
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:10px 12px;">
      <div style="font-size:11px;color:#8b949e;">Closed Trades</div>
      <div style="font-size:18px;font-weight:700;color:#e6edf3;">{summary['closed_trades']}</div>
    </div>
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:10px 12px;">
      <div style="font-size:11px;color:#8b949e;">Win Rate</div>
      <div style="font-size:18px;font-weight:700;color:#38bdf8;">{summary['win_rate']:.1f}%</div>
    </div>
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:10px 12px;">
      <div style="font-size:11px;color:#8b949e;">Profit Factor</div>
      <div style="font-size:18px;font-weight:700;color:#f59e0b;">{summary['profit_factor']:.2f}</div>
    </div>
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:10px 12px;">
      <div style="font-size:11px;color:#8b949e;">Realized Net P&amp;L</div>
      <div class="{pnl_cls}" style="font-size:18px;font-weight:700;">&#8377;{summary['realized_pnl']:+,.0f}</div>
    </div>
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:10px 12px;">
      <div style="font-size:11px;color:#8b949e;">Open ({summary['open_trades']}) / Pending ({summary['pending_trades']})</div>
      <div class="{unr_cls}" style="font-size:18px;font-weight:700;">&#8377;{summary['unrealized_pnl']:+,.0f}</div>
    </div>
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:10px 12px;">
      <div style="font-size:11px;color:#8b949e;">Avg Win / Loss</div>
      <div style="font-size:15px;font-weight:700;color:#e6edf3;"><span class="cp">+{summary['avg_win_pct']:.1f}%</span> / <span class="cn">{summary['avg_loss_pct']:.1f}%</span></div>
    </div>
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:10px 12px;">
      <div style="font-size:11px;color:#8b949e;">Max Drawdown / Hold</div>
      <div style="font-size:15px;font-weight:700;color:#e6edf3;"><span class="cn">&#8377;{summary['max_dd_rs']:,.0f}</span> / {summary['avg_hold_days']:.1f}d</div>
    </div>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;">
    <div>
      <div style="font-size:12px;font-weight:600;color:#e6edf3;margin-bottom:6px;">Active Open &amp; Pending Next-Open Auto Trades</div>
      <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead><tr style="border-bottom:1px solid #30363d;color:#8b949e;text-align:left;">
          <th>Symbol</th><th>Status</th><th>Entry Dt</th><th class="n">Entry</th><th class="n">Curr</th><th class="n">Active SL</th><th class="n">T2</th><th class="n">Hold</th><th class="n">P&amp;L</th><th>Note</th>
        </tr></thead>
        <tbody>{_rows(active_df, False)}</tbody>
      </table>
    </div>
    <div>
      <div style="font-size:12px;font-weight:600;color:#e6edf3;margin-bottom:6px;">Recent Closed Auto Trades (Last 10)</div>
      <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead><tr style="border-bottom:1px solid #30363d;color:#8b949e;text-align:left;">
          <th>Symbol</th><th>Status</th><th>Entry Dt</th><th class="n">Entry</th><th class="n">Exit</th><th class="n">SL</th><th class="n">T2</th><th class="n">Hold</th><th class="n">Net P&amp;L</th><th>Exit Reason</th>
        </tr></thead>
        <tbody>{_rows(recent_closed, True)}</tbody>
      </table>
    </div>
  </div>
</div>
"""
