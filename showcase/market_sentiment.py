# -*- coding: utf-8 -*-
"""
market_sentiment.py  VERSION 5.0 — Unified Market Command Center
=================================================================
Merges: Market Sentiment v4.0 + Global Macro Regime Dashboard
NEW in v5.0:
  - Removed all manual entry fields (GIFT Nifty, News textarea)
  - Integrated macro regime scoring (8 factors) as new indicator category
  - ~60 total indicators across 10 categories (was 45)
  - Qualitative macro flags: RBI stance, CPI, GST, IIP, PMI (macro_flags.json)
  - Trade Setups: single sortable+filterable table, default sort by Omni Rank
  - Prediction Tracker: next-day predicted coverage vs actual, rolling accuracy %
  - 5-tab layout: Direction / Macro Regime / Sector Rotation / Historical / Trade Setups
  - market_regime_model.py is RETIRED (merged here)
Output: outputs/buy_sell Signals/Market_Sentiment.html
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os, json, math
import pandas as pd
import numpy as np
import yfinance as yf
import webbrowser
from datetime import datetime, timedelta, date

# ── Path setup ────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC  = os.path.abspath(os.path.join(_HERE, ".."))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from config import (
    RAW_DATA_PATH, FII_DII_PATH, FNO_LATEST_PATH, FNO_FUT_PATH,
    SENTIMENT_HTML, BUY_SELL_DIR, DATABASE_DIR,
    SECTOR_CACHE_PATH, SECTOR_HISTORY_PATH,
    OMNI_SCORE_PATH, WATCHLIST_PATH, ACTIONABLE_SIGNALS_CSV,
    PROJECT_ROOT
)

try:
    from core.indicators import calc_rsi, calc_adx
except ImportError:
    def calc_rsi(close, period=14):
        delta = close.diff()
        gain  = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
        loss  = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
        rs    = gain / loss.replace(0, np.nan)
        return 100 - 100 / (1 + rs)
    def calc_adx(high, low, close, period=14):
        tr   = pd.concat([high-low,(high-close.shift()).abs(),(low-close.shift()).abs()],axis=1).max(axis=1)
        pdm  = np.where((high-high.shift()>low.shift()-low)&(high-high.shift()>0),high-high.shift(),0.0)
        mdm  = np.where((low.shift()-low>high-high.shift())&(low.shift()-low>0),low.shift()-low,0.0)
        atr  = tr.ewm(span=period,adjust=False).mean()
        pdi  = 100*pd.Series(pdm,index=close.index).ewm(span=period,adjust=False).mean()/atr.replace(0,np.nan)
        mdi  = 100*pd.Series(mdm,index=close.index).ewm(span=period,adjust=False).mean()/atr.replace(0,np.nan)
        dx   = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan)
        return dx.ewm(span=period,adjust=False).mean()

os.makedirs(os.path.dirname(SENTIMENT_HTML), exist_ok=True)

MACRO_FLAGS_PATH    = os.path.join(PROJECT_ROOT, "inputs", "macro_flags.json")
PREDICTION_LOG_PATH = os.path.join(DATABASE_DIR, "coverage_prediction_log.csv")

# ─── SECTOR MAP ───────────────────────────────────────────────────────────────
SECTOR_MAP = {
    "^CNXFIN":     {"name":"Fin. Services", "full":"Nifty Financial Services","weight":33.2,"emoji":"🏦"},
    "^CNXIT":      {"name":"IT",            "full":"Nifty IT",                "weight":13.1,"emoji":"💻"},
    "^CNXAUTO":    {"name":"Auto",          "full":"Nifty Auto",              "weight": 8.4,"emoji":"🚗"},
    "^CNXFMCG":    {"name":"FMCG",         "full":"Nifty FMCG",             "weight": 8.7,"emoji":"🛒"},
    "^CNXPHARMA":  {"name":"Pharma",       "full":"Nifty Pharma",           "weight": 4.8,"emoji":"💊"},
    "^CNXMETAL":   {"name":"Metal",        "full":"Nifty Metal",            "weight": 3.9,"emoji":"⚙️"},
    "^CNXINFRA":   {"name":"Infra",        "full":"Nifty Infrastructure",   "weight": 4.2,"emoji":"🏗️"},
    "^CNXREALTY":  {"name":"Realty",       "full":"Nifty Realty",           "weight": 1.8,"emoji":"🏢"},
    "^CNXENERGY":  {"name":"Energy",       "full":"Nifty Energy",           "weight":10.8,"emoji":"⚡"},
    "^CNXPSUBANK": {"name":"PSU Bank",     "full":"Nifty PSU Bank",         "weight": 3.1,"emoji":"🏛️"},
    "^CNXMEDIA":   {"name":"Media",        "full":"Nifty Media",            "weight": 0.6,"emoji":"📺"},
    "^CNXMNC":     {"name":"MNC",          "full":"Nifty MNC",              "weight": 2.0,"emoji":"🌐"},
    "^NSEMDCP50":  {"name":"Midcap 50",    "full":"Nifty Midcap 50",        "weight": 0.0,"emoji":"📊"},
    "^CNXSMALLCAP":{"name":"Smallcap",    "full":"Nifty Smallcap 100",     "weight": 0.0,"emoji":"🔬"},
    "^NSEBANK":    {"name":"Bank Nifty",   "full":"Nifty Bank",             "weight": 0.0,"emoji":"🏦"},
}
BENCHMARK    = "^NSEI"
GLOBAL_TICKS = ["ES=F","^GSPC","^DJI","^IXIC","^N225","^HSI","000001.SS",
                 "^INDIAVIX","^VIX","VIXM","USDINR=X","CL=F","BZ=F","GC=F",
                 "^TNX","^IRX","DX-Y.NYB","EEM","^NSEBANK","^NSEI"]

SECTOR_OMNI_MAP = {
    "Fin. Services": ["Banking and Finance"],
    "IT":            ["Software & Services"],
    "Auto":          ["Automobiles & Auto Components"],
    "FMCG":          ["FMCG", "Food, Beverages & Tobacco"],
    "Pharma":        ["Pharmaceuticals & Biotechnology", "Healthcare"],
    "Metal":         ["Metals & Mining"],
    "Infra":         ["Cement and Construction", "General Industrials"],
    "Realty":        ["Cement and Construction"],
    "Energy":        ["Oil & Gas", "Utilities"],
    "PSU Bank":      ["Banking and Finance"],
    "Media":         ["Commercial Services & Supplies"],
    "MNC":           ["Diversified"],
    "Midcap 50":     [],
    "Smallcap":      [],
    "Bank Nifty":    ["Banking and Finance"],
}

def sfloat(v, fb=0.0):
    try:
        f = float(v)
        return fb if (math.isnan(f) or math.isinf(f)) else f
    except: return fb

def safe_ret(s, n):
    try:
        if len(s) > n: return ((s.iloc[-1]/s.iloc[-n])-1)*100
    except: pass
    return 0.0

# ─── CSV LOADERS ──────────────────────────────────────────────────────────────
def _load_csv(path, **kwargs):
    if not os.path.exists(path): return pd.DataFrame()
    try: return pd.read_csv(path, **kwargs)
    except Exception as e:
        print(f"  Warning: Could not load {os.path.basename(path)}: {e}")
        return pd.DataFrame()

def _load_raw_csv(path, chunksize=500_000, **kwargs):
    if not os.path.exists(path): return pd.DataFrame()
    try: return pd.read_csv(path, **kwargs)
    except MemoryError: pass
    except Exception: pass
    try:
        chunks = []
        for chunk in pd.read_csv(path, chunksize=chunksize, **kwargs):
            chunks.append(chunk)
        return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    except Exception as e:
        print(f"  Warning: Could not load {os.path.basename(path)}: {e}")
        return pd.DataFrame()

# ─── SECTOR CACHE ─────────────────────────────────────────────────────────────
def load_or_fetch_sector_cache():
    all_tickers = list(SECTOR_MAP.keys()) + [BENCHMARK]
    cache_df    = pd.DataFrame()
    start_date  = datetime.today() - timedelta(days=400)
    if os.path.exists(SECTOR_CACHE_PATH):
        try:
            cache_df = pd.read_csv(SECTOR_CACHE_PATH, index_col='Date', parse_dates=True)
            latest   = cache_df.index.max()
            days_old = (pd.Timestamp.today().normalize() - latest.normalize()).days
            if days_old <= 1:
                print(f"  Sector cache current ({latest.date()}).")
                return cache_df
            start_date = latest - timedelta(days=5)
        except: cache_df = pd.DataFrame()
    try:
        raw = yf.download(all_tickers, start=start_date.strftime('%Y-%m-%d'),
                          end=(datetime.today()+timedelta(days=1)).strftime('%Y-%m-%d'),
                          auto_adjust=True, progress=False, group_by='ticker', threads=True)
        new_closes = {}
        for t in all_tickers:
            try:
                if hasattr(raw.columns,'levels') and t in raw.columns.get_level_values(0):
                    col = raw[t]['Close']
                elif not hasattr(raw.columns,'levels') and 'Close' in raw.columns:
                    col = raw['Close']
                else: continue
                if not col.dropna().empty: new_closes[t] = col
            except: pass
        if new_closes:
            new_df = pd.DataFrame(new_closes)
            new_df.index = pd.to_datetime(new_df.index)
            new_df.index.name = 'Date'
            new_df = new_df[~new_df.index.duplicated(keep='last')].sort_index()
            if not cache_df.empty:
                cache_df = pd.concat([cache_df, new_df])
                cache_df = cache_df[~cache_df.index.duplicated(keep='last')].sort_index()
            else:
                cache_df = new_df
            cache_df.to_csv(SECTOR_CACHE_PATH)
            print(f"  Sector cache: {len(cache_df)} rows, {len(new_closes)}/{len(all_tickers)} tickers")
    except Exception as e:
        print(f"  Warning: Sector cache error: {e}")
    return cache_df

# ─── PREDICTION TRACKER ───────────────────────────────────────────────────────
def load_prediction_log():
    """Load historical coverage predictions vs actuals."""
    if not os.path.exists(PREDICTION_LOG_PATH):
        return pd.DataFrame(columns=['date','predicted_coverage','actual_coverage','correct'])
    try:
        df = pd.read_csv(PREDICTION_LOG_PATH)
        return df
    except: return pd.DataFrame(columns=['date','predicted_coverage','actual_coverage','correct'])

def save_prediction_entry(log_df, today_str, today_actual_coverage, sectors):
    """
    Save today's actual coverage.
    Yesterday's predicted = today's actual from yesterday's sector data (naive: yesterday's coverage).
    We store today's actual so tomorrow's run can compare.
    """
    try:
        # Get yesterday's entry to see its predicted (= today's prev session coverage)
        yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
        prev_rows = log_df[log_df['date'] == yesterday]
        # Predicted for today = yesterday's actual coverage (persistence model)
        predicted_for_today = float(prev_rows['actual_coverage'].iloc[0]) if not prev_rows.empty else None

        new_row = {
            'date': today_str,
            'actual_coverage': round(today_actual_coverage, 1),
            'predicted_coverage': round(predicted_for_today, 1) if predicted_for_today is not None else None,
            'correct': None
        }
        # Mark correctness: prediction within 10pp of actual = correct
        if predicted_for_today is not None:
            delta = abs(predicted_for_today - today_actual_coverage)
            new_row['correct'] = 1 if delta <= 10 else 0

        # Remove today if already exists
        log_df = log_df[log_df['date'] != today_str]
        new_df = pd.DataFrame([new_row])
        log_df = pd.concat([log_df, new_df], ignore_index=True)
        log_df = log_df.sort_values('date').tail(90)  # keep 90 days
        log_df.to_csv(PREDICTION_LOG_PATH, index=False)
        return log_df
    except Exception as e:
        print(f"  Prediction log error: {e}")
        return log_df

def compute_prediction_accuracy(log_df):
    """Return prediction accuracy stats."""
    if log_df.empty: return 0.0, 0, 0
    valid = log_df[log_df['correct'].notna()]
    if valid.empty: return 0.0, 0, 0
    correct = int(valid['correct'].sum())
    total   = len(valid)
    pct     = correct / total * 100
    return round(pct, 1), correct, total

# ─── MACRO FLAGS (Monthly manual update) ──────────────────────────────────────
def load_macro_flags():
    if not os.path.exists(MACRO_FLAGS_PATH):
        return {}
    try:
        with open(MACRO_FLAGS_PATH, 'r') as f:
            return json.load(f)
    except: return {}

# ─── SECTOR ROTATION ENGINE ───────────────────────────────────────────────────
def compute_sector_rotation(cache_df):
    if cache_df.empty or BENCHMARK not in cache_df.columns: return []
    bench = cache_df[BENCHMARK].dropna()
    if len(bench) < 30: return []
    results = []
    for ticker, meta in SECTOR_MAP.items():
        if ticker not in cache_df.columns: continue
        sec = cache_df[ticker].dropna()
        common = bench.index.intersection(sec.index)
        if len(common) < 30: continue
        b, s = bench[common], sec[common]
        raw_rs  = (s / b) * 100
        rs_sma  = raw_rs.rolling(10, min_periods=5).mean()
        rs_ratio= (raw_rs / rs_sma.replace(0, np.nan)) * 100
        rs_smooth=rs_ratio.rolling(4, min_periods=2).mean()
        rs_mom  = (rs_smooth / rs_smooth.shift(1).replace(0, np.nan)) * 100
        rsr = max(88, min(112, sfloat(rs_ratio.iloc[-1], 100)))
        rsm = max(88, min(112, sfloat(rs_mom.iloc[-1], 100)))
        if rsr >= 100 and rsm >= 100:   phase = "LEADING"
        elif rsr >= 100 and rsm < 100:  phase = "WEAKENING"
        elif rsr < 100 and rsm < 100:   phase = "LAGGING"
        else:                            phase = "IMPROVING"
        r1w = safe_ret(s,5); r1m = safe_ret(s,21); r3m = safe_ret(s,63); r6m = safe_ret(s,126)
        bl1m = safe_ret(b,21); bl3m = safe_ret(b,63)
        rel_1m = round(r1m - bl1m, 2); rel_3m = round(r3m - bl3m, 2)
        gms = (rsr-100)*0.4 + (rsm-100)*0.3 + rel_1m*0.2 + rel_3m*0.1
        gms = round(max(-20, min(20, gms)), 2)
        spark_raw = rs_ratio.iloc[-60:]
        mn, mx = spark_raw.min(), spark_raw.max()
        rng = mx - mn
        spark = [sfloat((v-mn)/rng*100 if rng > 0.01 else 50, 50) for v in spark_raw]
        ph_hist = []
        for w in range(4, 0, -1):
            try:
                idx = max(-(w*5+1), -len(rs_ratio))
                wr = sfloat(rs_ratio.iloc[idx], 100); wm = sfloat(rs_mom.iloc[idx], 100)
                if wr >= 100 and wm >= 100:   ph = "LEADING"
                elif wr >= 100:                ph = "WEAKENING"
                elif wr < 100 and wm < 100:   ph = "LAGGING"
                else:                          ph = "IMPROVING"
                ph_hist.append(ph)
            except: ph_hist.append(phase)
        wrs = []
        for w in range(11, -1, -1):
            try: wrs.append(round(sfloat(rs_ratio.iloc[max(-(w*5+1), -len(rs_ratio))], 100), 2))
            except: wrs.append(100.0)
        results.append({
            'ticker': ticker, 'name': meta['name'], 'full': meta['full'], 'emoji': meta['emoji'],
            'weight': meta['weight'], 'rs_ratio': round(rsr,3), 'rs_momentum': round(rsm,3),
            'phase': phase, 'phase_history': ph_hist, 'growth_momentum_score': gms,
            'ret_1w': round(r1w,2), 'ret_1m': round(r1m,2), 'ret_3m': round(r3m,2), 'ret_6m': round(r6m,2),
            'rel_1m': rel_1m, 'rel_3m': rel_3m,
            'sparkline': spark, 'weekly_rs': wrs, 'close': round(sfloat(s.iloc[-1]),0)
        })
    pord = {"LEADING":0,"IMPROVING":1,"WEAKENING":2,"LAGGING":3}
    results.sort(key=lambda x:(pord.get(x['phase'],4), -x['growth_momentum_score']))
    return results

def detect_alerts(sectors):
    alerts = []
    for s in sectors:
        ph, phh, nm, w = s['phase'], s['phase_history'], s['name'], s['weight']
        if len(phh) >= 2:
            prev = phh[-2]
            if prev == "LAGGING" and ph == "IMPROVING":
                alerts.append({'type':"EARLY ENTRY",'severity':"HIGH" if w>5 else "MEDIUM",'sector':nm,'emoji':s['emoji'],
                    'message':f"{nm} transitioning LAGGING→IMPROVING. Smart money early accumulation.",'weight':w})
            if prev == "IMPROVING" and ph == "LEADING":
                alerts.append({'type':"CONFIRMED ENTRY",'severity':"HIGH",'sector':nm,'emoji':s['emoji'],
                    'message':f"{nm} confirmed IMPROVING→LEADING. Strong institutional conviction.",'weight':w})
            if prev == "LEADING" and ph == "WEAKENING":
                alerts.append({'type':"ROTATION RISK",'severity':"MEDIUM",'sector':nm,'emoji':s['emoji'],
                    'message':f"{nm} momentum fading LEADING→WEAKENING. Consider partial profit booking.",'weight':w})
            if prev == "WEAKENING" and ph == "LAGGING":
                alerts.append({'type':"EXIT SIGNAL",'severity':"HIGH" if w>5 else "MEDIUM",'sector':nm,'emoji':s['emoji'],
                    'message':f"{nm} deteriorating WEAKENING→LAGGING. Smart money exiting.",'weight':w})
        if ph == "LEADING" and w > 8:
            alerts.append({'type':"ACTIVE LEADER",'severity':"INFO",'sector':nm,'emoji':s['emoji'],
                'message':f"{nm} ({w:.1f}% Nifty weight) dominant leader. Overweight recommended.",'weight':w})
        if len(phh) >= 3 and phh[-3]=="LAGGING" and phh[-2]=="IMPROVING" and ph=="LEADING":
            alerts.append({'type':"ACCELERATION",'severity':"HIGH",'sector':nm,'emoji':s['emoji'],
                'message':f"{nm} ACCELERATED: L→I→LEADING in 3 weeks. Rare high-conviction signal!",'weight':w})
    sev = {'HIGH':0,'MEDIUM':1,'INFO':2}
    typ = {"EXIT SIGNAL":0,"EARLY ENTRY":1,"ACCELERATION":1,"CONFIRMED ENTRY":2,"ROTATION RISK":3,"ACTIVE LEADER":4}
    alerts.sort(key=lambda a:(sev.get(a['severity'],9), typ.get(a['type'],9)))
    return alerts[:14]

def save_sector_history(sectors, date_str):
    if not sectors: return 0
    rows = [{'Date':date_str,'Ticker':s['ticker'],'Name':s['name'],'RS_Ratio':s['rs_ratio'],
             'RS_Momentum':s['rs_momentum'],'Phase':s['phase'],'GMS':s.get('growth_momentum_score',0),
             'Ret_1W':s['ret_1w'],'Ret_1M':s['ret_1m'],'Ret_3M':s['ret_3m'],'Weight':s['weight']} for s in sectors]
    ndf = pd.DataFrame(rows)
    if os.path.exists(SECTOR_HISTORY_PATH):
        hst = pd.read_csv(SECTOR_HISTORY_PATH)
        hst = hst[hst['Date'] != date_str]
        ndf = pd.concat([hst, ndf], ignore_index=True)
    ndf.to_csv(SECTOR_HISTORY_PATH, index=False)
    return len(rows)

def compute_historical_analysis():
    if not os.path.exists(SECTOR_HISTORY_PATH): return [], {}
    try:
        hdf = pd.read_csv(SECTOR_HISTORY_PATH)
        hdf['Date'] = pd.to_datetime(hdf['Date'])
        hdf = hdf.sort_values('Date')
        dates = sorted(hdf['Date'].unique())[-12:]
        timeline = {}
        for s in SECTOR_MAP.values():
            name = s['name']
            rows = hdf[hdf['Name']==name].copy()
            if rows.empty: continue
            pts = []
            for d in dates:
                rd = rows[rows['Date']==d]
                if not rd.empty:
                    r = rd.iloc[0]
                    pts.append({'date':str(d.date()),'phase':r['Phase'],
                        'gms':round(sfloat(r.get('GMS',0)),2),'ret_1m':round(sfloat(r.get('Ret_1M',0)),2)})
                else:
                    pts.append({'date':str(d.date()),'phase':'N/A','gms':0,'ret_1m':0})
            timeline[name] = pts
        bullish_wt_history = []
        for d in dates:
            dd = hdf[hdf['Date']==d]
            bwt = 0
            for ticker, meta in SECTOR_MAP.items():
                row = dd[dd['Name']==meta['name']]
                if not row.empty and row.iloc[0]['Phase'] in ('LEADING','IMPROVING'):
                    bwt += meta['weight']
            bullish_wt_history.append({'date':str(d.date()),'bullish_coverage':round(bwt,1)})
        patterns = []
        for name, pts in timeline.items():
            phases_seq = [p['phase'] for p in pts if p['phase'] != 'N/A']
            for i in range(len(phases_seq)-2):
                if phases_seq[i]=='LAGGING' and phases_seq[i+1]=='IMPROVING' and phases_seq[i+2]=='LEADING':
                    patterns.append(f"🚀 {name}: Accelerated LAGGING→IMPROVING→LEADING detected")
                if phases_seq[i]=='LEADING' and phases_seq[i+1]=='WEAKENING' and phases_seq[i+2]=='LAGGING':
                    patterns.append(f"⚠️ {name}: Rapid rollover LEADING→WEAKENING→LAGGING detected")
        phase_returns = {}
        for ph in ['LEADING','IMPROVING','WEAKENING','LAGGING']:
            sub = hdf[hdf['Phase']==ph]['Ret_1M'].dropna()
            if not sub.empty:
                phase_returns[ph] = {'mean':round(sub.mean(),2),'count':len(sub)}
        return bullish_wt_history, {'timeline':timeline,'patterns':patterns[:10],
            'phase_returns':phase_returns,'date_labels':[str(d.date()) for d in dates]}
    except Exception as e:
        print(f"  Historical analysis error: {e}")
        return [], {}

def build_trade_setups(sector_res, omni, signals, watchlist_syms):
    if omni.empty: return {}
    if 'TradingView Symbol' in omni.columns:
        omni = omni.copy()
        omni['_sym'] = omni['TradingView Symbol'].str.replace('NSE:','',regex=False).str.strip()
    else: return {}
    buy_syms = set()
    if not signals.empty and 'SIGNAL_ENTRY' in signals.columns:
        buy_syms = set(signals[signals['SIGNAL_ENTRY']=='BUY']['SYMBOL'].tolist())
    score_col = None
    for c in ['Final Omni Ranking','Momentum Score C','Quality Score A']:
        if c in omni.columns:
            score_col = c; break
    setups = {}
    for sec in sector_res:
        if sec['phase'] not in ('LEADING','IMPROVING'): continue
        sec_name = sec['name']
        omni_sectors = SECTOR_OMNI_MAP.get(sec_name, [])
        if not omni_sectors: continue
        mask = omni['Sector'].isin(omni_sectors)
        sub  = omni[mask].copy()
        if sub.empty: continue
        sub['_is_buy']       = sub['_sym'].isin(buy_syms).astype(int)
        sub['_in_watchlist'] = sub['_sym'].isin(watchlist_syms).astype(int)
        if score_col:
            sub = sub.sort_values(['_is_buy','_in_watchlist',score_col], ascending=[False,False,True])
        else:
            sub = sub.sort_values(['_is_buy','_in_watchlist'], ascending=[False,False])
        picks = []
        for _, row in sub.head(7).iterrows():
            sym  = row.get('_sym','')
            name = str(row.get('Stock Name', sym))[:30]
            sector_lbl = str(row.get('Sector',''))
            omni_rank  = int(row.get('Final Omni Ranking',0)) if score_col=='Final Omni Ranking' and pd.notna(row.get('Final Omni Ranking')) else 0
            mom_score  = round(sfloat(row.get('Momentum Score C',0)),1)
            qual_score = round(sfloat(row.get('Quality Score A',0)),1)
            is_buy     = sym in buy_syms
            in_wl      = sym in watchlist_syms
            buy_score  = 0
            if not signals.empty and 'BUY_SCORE' in signals.columns:
                sr = signals[signals['SYMBOL']==sym]
                if not sr.empty: buy_score = int(sfloat(sr.iloc[0].get('BUY_SCORE',0)))
            picks.append({'sym':sym,'name':name,'sector':sector_lbl,
                'omni_rank':omni_rank,'mom_score':mom_score,'qual_score':qual_score,
                'is_buy':is_buy,'in_watchlist':in_wl,'buy_score':buy_score})
        if picks:
            setups[sec_name] = {
                'phase':sec['phase'],'emoji':sec['emoji'],
                'gms':sec.get('growth_momentum_score',0),'picks':picks
            }
    return setups

# ══════════════════════════════════════════════════════════════════════════════
# MAIN DATA FETCH & INDICATOR ENGINE
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  Market Command Center v5.0 — Unified Dashboard")
print("  Market Direction + Macro Regime + Sector Rotation + Setups")
print("=" * 60)

print("\n[1/8] Fetching global market data...")
try:
    yf_data = yf.download(GLOBAL_TICKS, period="5d", auto_adjust=True,
                          progress=False, group_by='ticker')
except Exception as e:
    print(f"  Warning: {e}")
    yf_data = None

# Fetch 1Y macro data for regime scoring (from market_regime_model.py)
print("[2/8] Fetching 1-year macro data for regime scoring...")
MACRO_SYMBOLS = {
    "Nifty 50":     "^NSEI",
    "Bank Nifty":   "^NSEBANK",
    "India VIX":    "^INDIAVIX",
    "USD/INR":      "USDINR=X",
    "US 10Y Yield": "^TNX",
    "US 2Y Yield":  "^IRX",
    "Dollar Index": "DX-Y.NYB",
    "Crude Oil":    "CL=F",
    "S&P 500":      "^GSPC",
    "MSCI EM":      "EEM",
}
macro_data = {}
macro_end   = datetime.now()
macro_start = macro_end - timedelta(days=400)
for name, ticker in MACRO_SYMBOLS.items():
    try:
        df = yf.download(ticker, start=macro_start, end=macro_end, progress=False, auto_adjust=True)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                macro_data[name] = df['Close'][ticker]
            else:
                macro_data[name] = df['Close']
            print(f"  OK {name}")
        else:
            print(f"  FAIL {name}")
    except Exception as e:
        print(f"  ERR {name}: {e}")

def get_last(series):
    try:
        v = series.iloc[-1]
        return float(v.iloc[0]) if isinstance(v, pd.Series) else float(v)
    except: return 0.0

def get_yf(ticker):
    try:
        if yf_data is None: return None, None
        if hasattr(yf_data.columns,'levels') and ticker in yf_data.columns.get_level_values(0):
            df = yf_data[ticker]['Close'].dropna()
        elif not hasattr(yf_data.columns,'levels') and 'Close' in yf_data.columns:
            df = yf_data['Close'].dropna()
        else: return None, None
        if len(df) < 2: return None, None
        c, p = float(df.iloc[-1]), float(df.iloc[-2])
        return c, (c-p)/p*100
    except: return None, None

print("[3/8] Loading local databases...")
_raw = _load_raw_csv(RAW_DATA_PATH, parse_dates=['DATE1'])
if not _raw.empty and 'SYMBOL' in _raw.columns and 'DATE1' in _raw.columns:
    try:
        _cutoff = _raw['DATE1'].max() - pd.Timedelta(days=365)
        _raw    = _raw[_raw['DATE1'] >= _cutoff]
    except: pass
    raw_df = _raw.sort_values(['SYMBOL','DATE1'])
else:
    raw_df = pd.DataFrame()

fii_df      = _load_csv(FII_DII_PATH)
fno_df      = _load_csv(FNO_LATEST_PATH)
_fno_fut    = _load_raw_csv(FNO_FUT_PATH, parse_dates=['DATE'])
fno_fut_df  = _fno_fut.sort_values(['SYMBOL','DATE']) if not _fno_fut.empty and 'SYMBOL' in _fno_fut.columns else pd.DataFrame()
omni_df     = _load_csv(OMNI_SCORE_PATH)
signals_df  = _load_csv(ACTIONABLE_SIGNALS_CSV)
macro_flags = load_macro_flags()
watchlist   = []
if os.path.exists(WATCHLIST_PATH):
    try:
        with open(WATCHLIST_PATH,'r') as _wf:
            watchlist = [ln.strip().replace('NSE:','').strip() for ln in _wf.read().split() if ln.strip()]
    except: pass

print("[4/8] Loading sector rotation cache...")
sector_cache = load_or_fetch_sector_cache()

print("[5/8] Computing indicators...")

# ─── INDICATOR ENGINE ─────────────────────────────────────────────────────────
indicators = []
def add(cat, name, sig, val, wt=1.0):
    indicators.append({'category':cat,'name':name,'signal':round(float(sig),2),'value_str':str(val),'weight':wt})

# ── Cat 1: Global Cues ────────────────────────────────────────────────────────
cat = "Global Cues 🌍"
v,p = get_yf("ES=F")
add(cat,"S&P 500 Futures", 1 if p and p>0 else(-1 if p and p<0 else 0), f"{p:+.2f}%" if p else "N/A", 2.0)
for nm,tk,wt in [("S&P 500","^GSPC",1.5),("Dow Jones","^DJI",1.0),("Nasdaq","^IXIC",1.5)]:
    v,p = get_yf(tk)
    add(cat,nm, 1 if p and p>0 else(-1 if p and p<-0.5 else 0), f"{p:+.2f}%" if p else "N/A", wt)
# MSCI EM — key for FII flows into India
v,p = get_yf("EEM")
add(cat,"MSCI EM (EEM)", 1 if p and p>0.3 else(-1 if p and p<-0.5 else 0), f"{p:+.2f}%" if p else "N/A", 1.5)
v,p = get_yf("^TNX")
if v: add(cat,"US 10Y Yield", 1 if v<4.3 and p<=0 else(-1 if v>4.8 or (p and p>0.5) else 0), f"{v:.2f}% ({p:+.2f}%)",1.5)
else: add(cat,"US 10Y Yield",0,"N/A",1.5)
# 2Y-10Y Yield Spread (recession indicator)
v10,_ = get_yf("^TNX"); v2,_ = get_yf("^IRX")
if v10 and v2:
    spread = v10 - v2/100*10  # IRX is 13-week, approximate 2Y
    try:
        tnx_s = macro_data.get("US 10Y Yield"); irx_s = macro_data.get("US 2Y Yield")
        if tnx_s is not None and irx_s is not None:
            spread = get_last(tnx_s) - get_last(irx_s)/10
    except: pass
    add(cat,"Yield Curve (10Y-2Y)", 1 if spread>0 else -1, f"{spread:+.2f}% ({'Normal' if spread>0 else 'Inverted'})", 1.5)

# ── Cat 2: Asian Markets ──────────────────────────────────────────────────────
cat = "Asian Markets 🌏"
for nm,tk in [("Nikkei 225","^N225"),("Hang Seng","^HSI"),("Shanghai","000001.SS")]:
    v,p = get_yf(tk)
    add(cat,nm, 1 if p and p>0.3 else(-1 if p and p<-0.3 else 0), f"{p:+.2f}%" if p else "N/A",1.0)

# ── Cat 3: Volatility ─────────────────────────────────────────────────────────
cat = "Volatility 😨"
vv,vp = get_yf("^INDIAVIX")
if vv:
    add(cat,"India VIX Level",  1 if vv<13 else(-1 if vv>20 else 0), f"{vv:.2f}",1.5)
    add(cat,"India VIX Change", 1 if vp<-5 else(-1 if vp>5 else 0),  f"{vp:+.2f}%",1.0)
    add(cat,"VIX Regime",       1 if vv<15 else(-1 if vv>22 else 0),
        "Low Fear" if vv<15 else("High Fear" if vv>22 else "Moderate"),1.0)
else:
    for n,w in [("India VIX Level",1.5),("India VIX Change",1.0),("VIX Regime",1.0)]: add(cat,n,0,"N/A",w)
cv,_ = get_yf("^VIX")
add(cat,"CBOE VIX Level", 1 if cv and cv<18 else(-1 if cv and cv>25 else 0), f"{cv:.2f}" if cv else "N/A",1.0)
# VIX Term Structure (VIX vs VIXM proxy — if VIXM unavailable use 5D VIX trend)
vixm,_ = get_yf("VIXM")
if vv and vixm:
    ts_sig = 1 if vv < vixm else -1  # contango (VIX<VIXM) = calm
    add(cat,"VIX Term Structure", ts_sig, f"VIX {vv:.1f} vs VIXM {vixm:.1f} ({'Contango' if ts_sig>0 else 'Backwardation'})", 1.0)

# ── Cat 4: Domestic Flows ─────────────────────────────────────────────────────
cat = "Domestic Flows 💰"
if not fii_df.empty:
    lr = fii_df.iloc[-1]
    fn = pd.to_numeric(lr.get('FII_Net_Cr',0),errors='coerce')
    dn = pd.to_numeric(lr.get('DII_Net_Cr',0),errors='coerce')
    if pd.notna(fn): add(cat,"FII Net (Prev)", 1 if fn>500 else(-1 if fn<-500 else 0),f"₹{fn:,.0f} Cr",2.0)
    if pd.notna(dn): add(cat,"DII Net (Prev)", 1 if dn>300 else(-1 if dn<-300 else 0),f"₹{dn:,.0f} Cr",1.5)
    if len(fii_df)>=5:
        f5 = pd.to_numeric(fii_df['FII_Net_Cr'].iloc[-5:],errors='coerce').sum()
        add(cat,"FII 5D Trend", 1 if f5>1000 else(-1 if f5<-1000 else 0),f"₹{f5:,.0f} Cr",2.0)
    if len(fii_df)>=10:
        f10= pd.to_numeric(fii_df['FII_Net_Cr'].iloc[-10:],errors='coerce').sum()
        add(cat,"FII 10D Momentum", 1 if f10>2000 else(-1 if f10<-2000 else 0),f"₹{f10:,.0f} Cr",1.5)
    if len(fii_df)>=20:
        f20= pd.to_numeric(fii_df['FII_Net_Cr'].iloc[-20:],errors='coerce').sum()
        add(cat,"FII 20D Cumulative", 1 if f20>5000 else(-1 if f20<-5000 else 0),f"₹{f20:,.0f} Cr",1.0)
    if len(fii_df)>=20:
        d20= pd.to_numeric(fii_df['DII_Net_Cr'].iloc[-20:],errors='coerce').sum()
        add(cat,"DII 20D Cumulative", 1 if d20>3000 else(-1 if d20<-3000 else 0),f"₹{d20:,.0f} Cr",1.0)
else:
    for n,w in [("FII Net (Prev)",2.0),("DII Net (Prev)",1.5),("FII 5D Trend",2.0),
                ("FII 10D Momentum",1.5),("FII 20D Cumulative",1.0),("DII 20D Cumulative",1.0)]:
        add(cat,n,0,"N/A",w)

# ── Cat 5: F&O Analytics ──────────────────────────────────────────────────────
cat = "F&O Analytics 📊"
pcr = None
if not fno_df.empty and 'SYMBOL' in fno_df.columns:
    nopt = fno_df[fno_df['SYMBOL']=='NIFTY']
    if not nopt.empty: pcr = pd.to_numeric(nopt['PCR_OI'].iloc[0],errors='coerce')
if pcr is not None and pd.notna(pcr):
    add(cat,"Nifty PCR (OI)", 1 if pcr>1.2 else(-1 if pcr<0.7 else 0),f"{pcr:.2f}",1.5)
    r = "Contrarian Buy" if pcr>1.5 else("Contrarian Sell" if pcr<0.6 else "Neutral")
    add(cat,"PCR Regime", 1 if pcr>1.5 else(-1 if pcr<0.6 else 0),r,1.0)
else:
    add(cat,"Nifty PCR (OI)",0,"N/A",1.5); add(cat,"PCR Regime",0,"N/A",1.0)
bpcr = None
if not fno_df.empty and 'SYMBOL' in fno_df.columns:
    bn = fno_df[fno_df['SYMBOL']=='BANKNIFTY']
    if not bn.empty: bpcr = pd.to_numeric(bn['PCR_OI'].iloc[0],errors='coerce')
add(cat,"BankNifty PCR", 1 if bpcr and bpcr>1.2 else(-1 if bpcr and bpcr<0.7 else 0),
    f"{bpcr:.2f}" if bpcr else "N/A",1.0)
if not fno_fut_df.empty:
    nf = fno_fut_df[fno_fut_df['SYMBOL']=='NIFTY']
    if len(nf)>=2:
        lat,prv = nf.iloc[-1],nf.iloc[-2]
        sp  = pd.to_numeric(lat.get('UNDERLYING_VALUE',0),errors='coerce')
        cl  = pd.to_numeric(lat.get('CLOSE',0),errors='coerce')
        pcl = pd.to_numeric(prv.get('CLOSE',0),errors='coerce')
        oi  = pd.to_numeric(lat.get('OPEN_INT',0),errors='coerce')
        poi = pd.to_numeric(prv.get('OPEN_INT',0),errors='coerce')
        if pd.notna(sp) and pd.notna(cl) and sp>0:
            pm = cl-sp; add(cat,"Nifty Fut Premium",1 if pm>0 else -1,f"{pm:+.1f} pts",1.0)
        if all(pd.notna(x) for x in [oi,poi,cl,pcl]):
            oic,pxc = oi-poi,cl-pcl
            if oic>0 and pxc>0:   s_v,b="Long Build",1
            elif oic>0 and pxc<0: s_v,b="Short Build",-1
            elif oic<0 and pxc<0: s_v,b="Long Unwind",-0.5
            elif oic<0 and pxc>0: s_v,b="Short Cover",0.5
            else:                  s_v,b="Neutral",0
            add(cat,"Nifty OI Build",b,s_v,1.5)

# ── Cat 6: Nifty Technicals ───────────────────────────────────────────────────
cat = "Nifty Technicals 📈"
try:
    nr = raw_df[raw_df['SYMBOL'].str.contains('NIFTY',case=False,na=False)] if not raw_df.empty else pd.DataFrame()
    if nr.empty:
        ndf = yf.download("^NSEI",period="2y",auto_adjust=True,progress=False)
        if hasattr(ndf.columns,'levels'): ndf=ndf["^NSEI"]
        close,high,low = ndf['Close'].dropna(),ndf['High'].dropna(),ndf['Low'].dropna()
    else:
        ns = nr['SYMBOL'].unique()[0]
        nd = nr[nr['SYMBOL']==ns].reset_index(drop=True)
        close,high,low = nd['CLOSE_PRICE'],nd['HIGH_PRICE'],nd['LOW_PRICE']
    if len(close)>=50:
        px    = close.iloc[-1]
        ema20 = close.ewm(span=20,adjust=False).mean().iloc[-1]
        ema50 = close.ewm(span=50,adjust=False).mean().iloc[-1]
        ema200= close.ewm(span=200,adjust=False).mean().iloc[-1] if len(close)>=200 else None
        rsi   = calc_rsi(close).iloc[-1]
        adx   = calc_adx(high,low,close).iloc[-1] if len(close)>=30 else 20
        r3d   = safe_ret(close,4); r1m=safe_ret(close,21); r3m=safe_ret(close,63)
        h52   = close.iloc[-252:].max() if len(close)>=252 else close.max()
        l52   = close.iloc[-252:].min() if len(close)>=252 else close.min()
        prox52h = (px/h52-1)*100; prox52l = (px/l52-1)*100
        add(cat,"Price vs EMA(20)", 1 if px>ema20 else -1, f"{'Above' if px>ema20 else 'Below'} ₹{ema20:,.0f}",1.0)
        add(cat,"Price vs EMA(50)", 1 if px>ema50 else -1, f"{'Above' if px>ema50 else 'Below'} ₹{ema50:,.0f}",1.5)
        if ema200:
            add(cat,"Price vs EMA(200)",1 if px>ema200 else -1,f"{'Above' if px>ema200 else 'Below'} (LT Trend)",2.0)
            # Golden/Death Cross
            ema50_prev = close.ewm(span=50,adjust=False).mean().iloc[-2]
            ema200_prev= close.ewm(span=200,adjust=False).mean().iloc[-2]
            golden = ema50>ema200 and ema50_prev<=ema200_prev
            death  = ema50<ema200 and ema50_prev>=ema200_prev
            cross_str = "🟡 GOLDEN CROSS" if golden else ("💀 DEATH CROSS" if death else ("EMA50>EMA200" if ema50>ema200 else "EMA50<EMA200"))
            add(cat,"50/200 MA Cross",1 if ema50>ema200 else -1,cross_str,2.5)
        add(cat,"RSI-14",  1 if 50<=rsi<=68 else(-1 if rsi<40 or rsi>75 else 0),f"{rsi:.1f}",1.0)
        add(cat,"ADX-14",  1 if adx>20 else(-1 if adx<15 else 0),f"{adx:.1f} ({'Strong' if adx>25 else 'Moderate' if adx>18 else 'Weak'})",1.0)
        add(cat,"3D Return",1 if r3d>1 else(-1 if r3d<-1 else 0),f"{r3d:+.2f}%",0.8)
        add(cat,"1M Return",1 if r1m>2 else(-1 if r1m<-2 else 0),f"{r1m:+.2f}%",1.0)
        add(cat,"3M Return",1 if r3m>5 else(-1 if r3m<-5 else 0),f"{r3m:+.2f}%",1.0)
        add(cat,"52W High Proximity",1 if prox52h>-3 else(0 if prox52h>-10 else -1),f"{prox52h:+.1f}% from 52W H",1.0)
        if ema200:
            stk = px>ema20>ema50>ema200
            add(cat,"EMA Stack",1 if stk else(-1 if px<ema50<ema200 else 0),"Bullish ✓" if stk else "Misaligned",2.0)
    else: add(cat,"Nifty Technicals",0,"Insufficient Data",1.0)
except Exception as e: add(cat,"Nifty Technicals",0,"Error",1.0)

# ── Cat 7: Market Breadth ─────────────────────────────────────────────────────
cat = "Market Breadth 🔬"
if not raw_df.empty:
    try:
        ld = raw_df['DATE1'].max()
        dd = raw_df[raw_df['DATE1']==ld]
        pd_ = raw_df[raw_df['DATE1']<ld]['DATE1'].max()
        if pd.notna(pd_):
            pvd = raw_df[raw_df['DATE1']==pd_]
            mg  = pd.merge(dd,pvd,on='SYMBOL',suffixes=('','_p'))
            mg['chg']=mg['CLOSE_PRICE']-mg['CLOSE_PRICE_p']
            adv,dec = (mg['chg']>0).sum(),(mg['chg']<0).sum()
            if dec>0:
                adr=adv/dec
                add(cat,"A/D Ratio",1 if adr>1.5 else(-1 if adr<0.7 else 0),f"{adr:.2f} ({adv}A/{dec}D)",1.5)
        above50,above200,tot,nh,nl = 0,0,0,0,0
        ya = ld - timedelta(days=365)
        w52 = raw_df[raw_df['DATE1']>=ya]
        sm  = w52.groupby('SYMBOL')['HIGH_PRICE'].max()
        sc  = dd.set_index('SYMBOL')['CLOSE_PRICE']
        for sym,grp in raw_df.groupby('SYMBOL'):
            gs = grp.reset_index(drop=True)
            if len(gs)>=50:
                e50=gs['CLOSE_PRICE'].ewm(span=50,adjust=False).mean().iloc[-1]
                if gs['CLOSE_PRICE'].iloc[-1]>e50: above50+=1
                tot+=1
            if len(gs)>=200:
                e200=gs['CLOSE_PRICE'].ewm(span=200,adjust=False).mean().iloc[-1]
                if gs['CLOSE_PRICE'].iloc[-1]>e200: above200+=1
            if sym in sc.index and sym in sm.index:
                cp=sc[sym]; h52v=sm[sym]; l52v=w52[w52['SYMBOL']==sym]['LOW_PRICE'].min()
                if cp>=h52v*0.95: nh+=1
                elif cp<=l52v*1.05: nl+=1
        if tot>0:
            pct=above50/tot*100
            add(cat,"% Above EMA-50",1 if pct>60 else(-1 if pct<40 else 0),f"{pct:.1f}% ({above50}/{tot})",2.0)
            if tot>50:
                pct200=above200/tot*100
                add(cat,"% Above EMA-200",1 if pct200>60 else(-1 if pct200<40 else 0),f"{pct200:.1f}%",1.5)
        if nh+nl>0:
            add(cat,"52W H/L Ratio",1 if nh>nl*2 else(-1 if nl>nh*2 else 0),f"{nh} near-high / {nl} near-low",1.5)
            # 52W High Surge
            surge = nh/(nh+nl)*100 if (nh+nl)>0 else 0
            add(cat,"52W High Surge",1 if surge>65 else(-1 if surge<30 else 0),f"{surge:.0f}% at 52W highs",1.0)
    except: add(cat,"Market Breadth",0,"Calc error",1.0)
else: add(cat,"Market Breadth",0,"No local data",1.0)

# ── Cat 8: Commodities & FX ───────────────────────────────────────────────────
cat = "Commodities & FX 🛢️"
v,p = get_yf("USDINR=X")
add(cat,"USD/INR", 1 if p and p<-0.2 else(-1 if p and p>0.3 else 0), f"{v:.2f} ({p:+.2f}%)" if v else "N/A",1.5)
v,p = get_yf("BZ=F")
if v: add(cat,"Brent Crude",1 if p<-0.5 else(-1 if p>1.5 else 0),f"${v:.1f} ({p:+.2f}%)",1.5)
else:
    v,p = get_yf("CL=F")
    add(cat,"WTI Crude",1 if p and p<-0.5 else(-1 if p and p>1.5 else 0),f"${v:.1f} ({p:+.2f}%)" if v else "N/A",1.5)
v,p = get_yf("GC=F")
add(cat,"Gold",-1 if p and p>0.5 else(1 if p and p<-0.3 else 0),f"${v:,.0f} ({p:+.2f}%)" if v else "N/A",0.5)
v,p = get_yf("DX-Y.NYB")
add(cat,"USD Index (DXY)", -1 if p and p>0.3 else(1 if p and p<-0.3 else 0), f"{v:.2f} ({p:+.2f}%)" if v else "N/A",1.0)

# ── Cat 9: Macro Regime (from market_regime_model.py) ────────────────────────
cat = "Macro Regime 🌐"
macro_regime_score = 0
macro_factors = []
def add_macro(name, points, reason, is_bullish):
    global macro_regime_score
    macro_regime_score += points
    status = "Bullish" if is_bullish else ("Bearish" if points<0 else "Neutral")
    sig    = 1 if is_bullish else (-1 if points<0 else 0)
    col    = "#00c875" if status=="Bullish" else ("#ff4757" if status=="Bearish" else "#5c7080")
    macro_factors.append({"name":name,"status":status,"reason":reason,"color":col,"points":points})
    add(cat, name, sig, reason, abs(points)*0.5 if points!=0 else 0.5)

# Nifty 50 trend (from regime script)
if "Nifty 50" in macro_data:
    nifty = macro_data["Nifty 50"]
    n50_c = get_last(nifty)
    n20   = get_last(nifty.rolling(20).mean().dropna())
    n50v  = get_last(nifty.rolling(50).mean().dropna())
    n200  = get_last(nifty.rolling(200).mean().dropna())
    if n50_c>n20 and n20>n50v:
        add_macro("Nifty Trend (MA Stack)",2,f"Price ({n50_c:,.0f}) > 20d > 50d MA. Strong Uptrend.",True)
    elif n50_c>n50v:
        add_macro("Nifty Trend (MA Stack)",1,f"Price ({n50_c:,.0f}) > 50d MA. Mild Uptrend.",True)
    elif n50_c<n200:
        add_macro("Nifty Trend (MA Stack)",-2,f"Price ({n50_c:,.0f}) < 200d MA. Deep Downtrend.",False)
    else:
        add_macro("Nifty Trend (MA Stack)",-1,f"Price ({n50_c:,.0f}) < 50d MA. Correction Phase.",False)

# BankNifty (from regime script)
if "Bank Nifty" in macro_data:
    bnf = macro_data["Bank Nifty"]
    bnf_c = get_last(bnf); bnf_50 = get_last(bnf.rolling(50).mean().dropna())
    if bnf_c>bnf_50:
        add_macro("BankNifty vs 50MA",1,f"Price ({bnf_c:,.0f}) > 50d MA. Financials supporting.",True)
    else:
        add_macro("BankNifty vs 50MA",-1,f"Price ({bnf_c:,.0f}) < 50d MA. Financials dragging.",False)

# India VIX regime
if "India VIX" in macro_data:
    vix = macro_data["India VIX"]; vix_c=get_last(vix); vix_10=get_last(vix.rolling(10).mean().dropna())
    if vix_c<15 and vix_c<vix_10:
        add_macro("India VIX Regime",1,f"VIX low and falling ({vix_c:.2f}). Bullish.",True)
    elif vix_c>18:
        add_macro("India VIX Regime",-2,f"VIX elevated ({vix_c:.2f}). High Market Fear.",False)
    else:
        add_macro("India VIX Regime",0,f"VIX neutral ({vix_c:.2f}).",False)

# S&P 500
if "S&P 500" in macro_data:
    sp500=macro_data["S&P 500"]; sp_c=get_last(sp500); sp_50=get_last(sp500.rolling(50).mean().dropna())
    if sp_c>sp_50:
        add_macro("S&P 500 (Global)",1,f"S&P 500 > 50d MA ({sp_c:,.0f}). Global risk-on.",True)
    else:
        add_macro("S&P 500 (Global)",-1,f"S&P 500 < 50d MA. Global risk-off.",False)

# MSCI EM
if "MSCI EM" in macro_data:
    eem=macro_data["MSCI EM"]; eem_c=get_last(eem); eem_50=get_last(eem.rolling(50).mean().dropna())
    if eem_c>eem_50:
        add_macro("MSCI EM ETF",1,f"EEM > 50d MA ({eem_c:.2f}). EM risk appetite positive.",True)
    else:
        add_macro("MSCI EM ETF",-1,f"EEM < 50d MA. EM outflows risk.",False)

# US 10Y Yield
if "US 10Y Yield" in macro_data:
    tnx=macro_data["US 10Y Yield"]; tnx_c=get_last(tnx); tnx_50=get_last(tnx.rolling(50).mean().dropna())
    if tnx_c>tnx_50 and tnx_c>4.0:
        add_macro("US 10Y Yield",-1,f"Yields rising ({tnx_c:.2f}%). Bearish for EM.",False)
    elif tnx_c<tnx_50:
        add_macro("US 10Y Yield",1,f"Yields falling ({tnx_c:.2f}%). Favorable for equities.",True)
    else:
        add_macro("US 10Y Yield",0,f"Yields sideways ({tnx_c:.2f}%).",False)

# Dollar Index
if "Dollar Index" in macro_data:
    dxy=macro_data["Dollar Index"]; dxy_c=get_last(dxy); dxy_50=get_last(dxy.rolling(50).mean().dropna())
    if dxy_c>dxy_50:
        add_macro("USD Dollar Index",-1,f"Dollar strong ({dxy_c:.2f}). Pressure on Rupee & FII.",False)
    else:
        add_macro("USD Dollar Index",1,f"Dollar weak ({dxy_c:.2f}). Favorable for EM/FII.",True)

# USD/INR
if "USD/INR" in macro_data:
    inr=macro_data["USD/INR"]; inr_c=get_last(inr); inr_50=get_last(inr.rolling(50).mean().dropna())
    if inr_c>inr_50:
        add_macro("USD/INR Trend",-1,f"Rupee depreciating (₹{inr_c:.2f}). FII selling risk.",False)
    else:
        add_macro("USD/INR Trend",1,f"Rupee stable/appreciating (₹{inr_c:.2f}). FII inflow friendly.",True)

# Crude Oil
if "Crude Oil" in macro_data:
    oil=macro_data["Crude Oil"]; oil_c=get_last(oil)
    if oil_c>85:
        add_macro("Crude Oil",-1,f"Oil elevated (${oil_c:.1f}). Inflation risk for India.",False)
    elif oil_c<75:
        add_macro("Crude Oil",1,f"Oil low (${oil_c:.1f}). Positive for Indian macro.",True)
    else:
        add_macro("Crude Oil",0,f"Oil rangebound (${oil_c:.1f}).",False)

# ── Cat 10: Qualitative Macro (from macro_flags.json) ─────────────────────────
cat = "India Macro 🇮🇳"
if macro_flags:
    rbi = macro_flags.get('rbi_stance',{})
    if rbi:
        rbi_val = rbi.get('value','NEUTRAL').upper()
        rbi_sig = rbi.get('signal',0)
        add(cat,"RBI Policy Stance", rbi_sig, f"{rbi_val} — {rbi.get('note','')}", 2.0)

    cpi = macro_flags.get('india_cpi_trend',{})
    if cpi:
        cpi_val = cpi.get('value',4.0); cpi_trend = cpi.get('trend','STABLE').upper()
        cpi_sig = 1 if (cpi_val<6 and cpi_trend=='FALLING') else (-1 if cpi_val>6 else 0)
        add(cat,"India CPI Inflation", cpi_sig, f"{cpi_val}% YoY ({cpi_trend}) — {cpi.get('note','')}", 2.0)

    gst = macro_flags.get('india_gst_trend',{})
    if gst:
        gst_val = gst.get('value',0); gst_trend = gst.get('trend','STABLE').upper()
        gst_sig = 1 if gst_trend=='RISING' else (-1 if gst_trend=='FALLING' else 0)
        gst_cr = f"₹{gst_val/100:.1f}L Cr" if gst_val>10000 else f"₹{gst_val:,} Cr"
        add(cat,"GST Collection", gst_sig, f"{gst_cr} ({gst_trend}) — {gst.get('note','')}", 1.5)

    iip = macro_flags.get('india_iip_trend',{})
    if iip:
        iip_val = iip.get('value',0); iip_trend = iip.get('trend','STABLE').upper()
        iip_sig = 1 if (iip_val>3 and iip_trend=='RISING') else (-1 if iip_val<0 else 0)
        add(cat,"IIP (Ind. Production)", iip_sig, f"{iip_val}% YoY ({iip_trend}) — {iip.get('note','')}", 1.5)

    pmi = macro_flags.get('india_pmi_mfg',{})
    if pmi:
        pmi_val = pmi.get('value',50)
        pmi_sig = 1 if pmi_val>52 else(-1 if pmi_val<48 else 0)
        add(cat,"PMI Manufacturing", pmi_sig, f"{pmi_val} ({'Expansion' if pmi_val>50 else 'Contraction'}) — {pmi.get('note','')}", 1.5)

# ── Sector Breadth ────────────────────────────────────────────────────────────
print("[6/8] Computing sector rotation...")
sector_results = compute_sector_rotation(sector_cache)
rotation_alerts= detect_alerts(sector_results)
today_str      = datetime.now().strftime('%Y-%m-%d')
if sector_results:
    save_sector_history(sector_results, today_str)
    print(f"  Sectors: {len(sector_results)} computed.")

bullish_coverage = 0.0
bullish_sectors_list = []
for s in sector_results:
    if s['phase'] in ('LEADING','IMPROVING') and s['weight']>0:
        bullish_coverage += s['weight']
        bullish_sectors_list.append(s)
bullish_coverage = round(min(bullish_coverage,100),1)
top3_bullish = sorted(bullish_sectors_list, key=lambda x:-x['growth_momentum_score'])[:3]
n_positive   = sum(1 for s in sector_results if s['phase'] in ('LEADING','IMPROVING'))
pct_positive = round(n_positive/len(sector_results)*100,0) if sector_results else 0

if sector_results:
    sec_sig = 1 if pct_positive>60 else(-1 if pct_positive<35 else 0)
    indicators.append({'category':'Sector Breadth 🔄','name':'% Sectors Bullish','signal':sec_sig,
        'value_str':f"{int(pct_positive)}% ({n_positive}/{len(sector_results)})","weight":3.0})
    indicators.append({'category':'Sector Breadth 🔄','name':'Bullish Mkt Cap Coverage','signal':1 if bullish_coverage>60 else(-1 if bullish_coverage<35 else 0),
        'value_str':f"{bullish_coverage:.1f}% of Nifty50 wt","weight":3.0})
    leaders=[s for s in sector_results if s['phase']=='LEADING']
    if leaders:
        top_l=sorted(leaders,key=lambda x:-x['weight'])[0]
        indicators.append({'category':'Sector Breadth 🔄','name':f"Top Leader: {top_l['name']}",
            'signal':1,'value_str':f"GMS: {top_l['growth_momentum_score']:+.1f} | RS: {top_l['rs_ratio']:.2f}","weight":2.0})

# ── Overall Composite Score ───────────────────────────────────────────────────
total_w  = sum(i['weight'] for i in indicators)
total_ws = sum(i['signal']*i['weight'] for i in indicators)
composite_score = round((total_ws/total_w)*100,1) if total_w>0 else 0

if composite_score>60:   regime="STRONGLY BULLISH"; regime_cls="strongly-bullish"; regime_icon="🚀"
elif composite_score>25: regime="BULLISH";           regime_cls="bullish";          regime_icon="📈"
elif composite_score<-60:regime="STRONGLY BEARISH";  regime_cls="strongly-bearish"; regime_icon="💥"
elif composite_score<-25:regime="BEARISH";            regime_cls="bearish";          regime_icon="📉"
else:                    regime="SIDEWAYS";           regime_cls="sideways";         regime_icon="↔️"

# Macro regime classification
if macro_regime_score>=5:    macro_regime="STRONG BULL";  macro_regime_col="#00c875"
elif macro_regime_score>=1:  macro_regime="BULL / SIDEWAYS"; macro_regime_col="#3fb950"
elif macro_regime_score>=-2: macro_regime="SIDEWAYS / CHOPPY"; macro_regime_col="#f5c400"
else:                        macro_regime="BEARISH";      macro_regime_col="#ff4757"

macro_regime_desc = {
    "STRONG BULL": "Aggressive long positions favored. High conviction breakout environments.",
    "BULL / SIDEWAYS": "Stock-specific action. Buy on dips. Overall trend positive but mixed internals.",
    "SIDEWAYS / CHOPPY": "High cash, range-bound strategies. Avoid breakouts, trade mean-reversion.",
    "BEARISH": "Capital preservation mode. Defensive sectors. Cash is king.",
}.get(macro_regime,"")

# ── Intraday Bias ─────────────────────────────────────────────────────────────
premarket_cats = ["Global Cues 🌍","Asian Markets 🌏","Volatility 😨"]
bias_score=0.0; bias_weight=0.0
for ind in indicators:
    if ind['category'] in premarket_cats:
        bias_score  += ind['signal']*ind['weight']
        bias_weight += ind['weight']
intraday_bias_score  = round((bias_score/bias_weight)*100,1) if bias_weight>0 else 0
intraday_bias_label  = 'BUY BIAS' if intraday_bias_score>30 else('SELL BIAS' if intraday_bias_score<-30 else 'NEUTRAL')

# ── FII chart data ────────────────────────────────────────────────────────────
fii_chart_data=[]
if not fii_df.empty and 'DATE' in fii_df.columns:
    try:
        fd=fii_df.copy(); fd['DATE']=pd.to_datetime(fd['DATE'],errors='coerce')
        fd=fd.dropna(subset=['DATE']).sort_values('DATE').tail(30)
        for _,r in fd.iterrows():
            fii_chart_data.append({'date':str(r['DATE'].date()),'fii':round(sfloat(r.get('FII_Net_Cr',0)),1),'dii':round(sfloat(r.get('DII_Net_Cr',0)),1)})
    except: pass
fii_30d_net = sum(d['fii'] for d in fii_chart_data)
dii_30d_net = sum(d['dii'] for d in fii_chart_data)

# ── Trade setups ──────────────────────────────────────────────────────────────
print("[7/8] Building trade setups...")
trade_setups = build_trade_setups(sector_results, omni_df, signals_df, set(watchlist))
# Flatten to unified list for sortable table
all_picks = []
for sec_name, sec_data in trade_setups.items():
    for i,pick in enumerate(sec_data['picks']):
        all_picks.append({
            'rank': i+1,
            'sym': pick['sym'],
            'name': pick['name'],
            'sector': sec_name,
            'sector_phase': sec_data['phase'],
            'sector_gms': sec_data['gms'],
            'omni_rank': pick['omni_rank'],
            'mom_score': pick['mom_score'],
            'qual_score': pick['qual_score'],
            'buy_signal': 1 if pick['is_buy'] else 0,
            'in_watchlist': 1 if pick['in_watchlist'] else 0,
            'buy_score': pick['buy_score'],
        })
# Sort by Omni Rank by default (ascending, 0 = no rank → put last)
all_picks.sort(key=lambda x:(0 if x['omni_rank']>0 else 1, x['omni_rank'], -x['mom_score']))

# ── Historical Analysis ────────────────────────────────────────────────────────
bwt_history, hist_analysis = compute_historical_analysis()

# ── Prediction Tracker ────────────────────────────────────────────────────────
pred_log = load_prediction_log()
pred_log = save_prediction_entry(pred_log, today_str, bullish_coverage, sector_results)
# Build prediction chart data: last 30 days with both predicted and actual
pred_chart_data = []
if not pred_log.empty:
    recent = pred_log.tail(30)
    for _,row in recent.iterrows():
        pred_chart_data.append({
            'date': row['date'],
            'actual': round(float(row['actual_coverage']),1) if pd.notna(row['actual_coverage']) else None,
            'predicted': round(float(row['predicted_coverage']),1) if pd.notna(row.get('predicted_coverage')) else None,
            'correct': int(row['correct']) if pd.notna(row.get('correct')) else None,
        })
pred_accuracy, pred_correct, pred_total = compute_prediction_accuracy(pred_log)

# Next day prediction = today's actual (persistence model)
next_day_predicted = bullish_coverage

print(f"  Prediction accuracy: {pred_accuracy:.1f}% ({pred_correct}/{pred_total})")
print(f"  Composite: {regime} ({composite_score:+.1f}) | Macro: {macro_regime} ({macro_regime_score:+})")
print(f"  Trade picks: {len(all_picks)} stocks | Sectors: {len(trade_setups)}")

# ─── DATA SERIALISATION ────────────────────────────────────────────────────────
print("[8/8] Generating HTML...")
inds_json       = json.dumps(indicators, ensure_ascii=False)
sector_json     = json.dumps(sector_results, ensure_ascii=False)
alerts_json     = json.dumps(rotation_alerts, ensure_ascii=False)
bwt_json        = json.dumps(bwt_history, ensure_ascii=False)
hist_json       = json.dumps(hist_analysis, ensure_ascii=False)
picks_json      = json.dumps(all_picks, ensure_ascii=False)
fii_chart_json  = json.dumps(fii_chart_data, ensure_ascii=False)
macro_factors_json = json.dumps(macro_factors, ensure_ascii=False)
pred_chart_json = json.dumps(pred_chart_data, ensure_ascii=False)
setups_json     = json.dumps(trade_setups, ensure_ascii=False)
scan_date       = datetime.now().strftime('%d %B %Y, %I:%M %p')
week_labels     = [(datetime.today()-timedelta(weeks=w)).strftime("Wk%d-%b") for w in range(11,-1,-1)]
heatmap_json    = json.dumps(week_labels, ensure_ascii=False)
_n_buys         = len(signals_df[signals_df['SIGNAL_ENTRY']=='BUY']) if not signals_df.empty and 'SIGNAL_ENTRY' in signals_df.columns else 0
_n_setups       = len(all_picks)
categories = {}
for ind in indicators:
    c = ind['category']
    if c not in categories: categories[c] = []
    categories[c].append(ind)
cards_html = ""
for cat_name, inds in categories.items():
    cards_html += f'<div class="card"><h3>{cat_name}</h3><table class="ind-table">'
    for ind in inds:
        if ind['signal']>0:   badge='<span class="bdg b-bull">BULLISH</span>'
        elif ind['signal']<0: badge='<span class="bdg b-bear">BEARISH</span>'
        else:                  badge='<span class="bdg b-neut">NEUTRAL</span>'
        cards_html+=f"""<tr data-weight="{ind['weight']}" data-signal="{ind['signal']}">
            <td class="ind-name">{ind['name']}</td><td class="ind-val">{ind['value_str']}</td>
            <td class="ind-sig">{badge}</td></tr>"""
    cards_html += "</table></div>"

top3_html = ""
for s in top3_bullish:
    ph_col = "#3fb950" if s['phase']=="LEADING" else "#58a6ff"
    top3_html += f'<div class="cc-sector"><span class="cc-sec-emoji">{s["emoji"]}</span><div><div class="cc-sec-name">{s["name"]}</div><span class="cc-sec-badge" style="color:{ph_col};border-color:{ph_col}40;">{s["phase"]}</span></div><div class="cc-gms" style="color:{ph_col};">{s["growth_momentum_score"]:+.1f}</div></div>'

top_alerts_html = ""
for a in rotation_alerts[:3]:
    sev_col = {"HIGH":"#f85149","MEDIUM":"#d4a017","INFO":"#58a6ff"}.get(a['severity'],"#7d8590")
    top_alerts_html += f'<div class="cc-alert"><span class="cc-alert-dot" style="background:{sev_col};"></span><span class="cc-alert-txt">{a["emoji"]} {a["message"]}</span></div>'

_bias_pill_cls = 'bias-buy' if 'BUY' in intraday_bias_label else ('bias-sell' if 'SELL' in intraday_bias_label else 'bias-neutral')
_bias_icon     = '🟢' if 'BUY' in intraday_bias_label else ('🔴' if 'SELL' in intraday_bias_label else '⚪')
_fii30_col     = '#00c875' if fii_30d_net>0 else '#ff4757'
_dii30_col     = '#00c875' if dii_30d_net>0 else '#ff4757'
_pred_acc_col  = '#00c875' if pred_accuracy>=65 else ('#f5c400' if pred_accuracy>=45 else '#ff4757')

# ─────────────────────────────────────────────────────────────────────────────
# HTML GENERATION
# ─────────────────────────────────────────────────────────────────────────────
HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Market Command Center — India</title>
<meta name="description" content="Unified India Market Dashboard: Sentiment, Macro Regime, Sector Rotation, Trade Setups. {scan_date}">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{{
  --bg:#060b10;--surface:#0c1117;--card:#111820;--card2:#141c25;--border:#1e2d3d;
  --text:#e4edf5;--muted:#5c7080;--muted2:#8097a8;
  --mono:'JetBrains Mono',monospace;
  --green:#00c875;--gd:rgba(0,200,117,.10);--green2:#00e589;
  --yellow:#f5c400;--yd:rgba(245,196,0,.10);
  --red:#ff4757;--rd:rgba(255,71,87,.10);
  --blue:#4da6ff;--bd:rgba(77,166,255,.10);
  --purple:#a855f7;--pd:rgba(168,85,247,.10);
  --orange:#ff7849;
  --accent-grad:linear-gradient(135deg,#00c875,#4da6ff);
}}
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
html{{scroll-behavior:smooth}}
body{{background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;font-size:13px;line-height:1.5;min-height:100vh}}
.mono{{font-family:var(--mono)}}
::-webkit-scrollbar{{width:6px;height:6px}}
::-webkit-scrollbar-track{{background:var(--bg)}}
::-webkit-scrollbar-thumb{{background:#1e2d3d;border-radius:3px}}

/* ── HERO ── */
.cc-hero{{background:linear-gradient(135deg,#060d14 0%,#0a1520 40%,#060d18 100%);border-bottom:1px solid var(--border);padding:28px 40px;position:relative;overflow:hidden;}}
.cc-hero::before{{content:'';position:absolute;top:-60px;right:-60px;width:320px;height:320px;background:radial-gradient(circle,rgba(0,200,117,.06) 0%,transparent 70%);pointer-events:none;}}
.cc-top{{display:flex;align-items:center;gap:10px;margin-bottom:6px;}}
.cc-logo{{font-size:11px;font-weight:700;letter-spacing:.15em;text-transform:uppercase;color:var(--muted2);background:rgba(255,255,255,.05);border:1px solid var(--border);border-radius:6px;padding:3px 10px;}}
.cc-ts{{font-size:11px;color:var(--muted);margin-left:auto;}}
.cc-main{{display:grid;grid-template-columns:280px 1fr 1fr;gap:28px;align-items:start;}}
@media(max-width:1000px){{.cc-main{{grid-template-columns:1fr 1fr}}}}
@media(max-width:640px){{.cc-main{{grid-template-columns:1fr}}}}
.cc-verdict-label{{font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--muted2);margin-bottom:6px;}}
.cc-verdict-score{{font-size:56px;font-weight:900;line-height:1;font-family:var(--mono);letter-spacing:-2px;}}
.cc-verdict-text{{font-size:20px;font-weight:800;text-transform:uppercase;letter-spacing:.04em;margin-top:6px;}}
.cc-verdict-gauge{{height:4px;border-radius:2px;background:rgba(255,255,255,.08);margin:10px 0;position:relative;overflow:hidden;}}
.cc-verdict-gauge-fill{{height:100%;border-radius:2px;}}
.cc-verdict-sub{{font-size:11px;color:var(--muted2);display:flex;gap:14px;flex-wrap:wrap;}}
.cc-cov-label{{font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--muted2);margin-bottom:10px;}}
.cc-cov-ring-wrap{{display:flex;align-items:center;gap:20px;margin-bottom:12px;}}
.cc-ring-svg{{flex-shrink:0;}}
.cc-cov-pct{{font-size:36px;font-weight:800;font-family:var(--mono);}}
.cc-cov-sub{{font-size:11px;color:var(--muted2);}}
.cc-sector{{display:flex;align-items:center;gap:10px;padding:7px 0;border-bottom:1px solid rgba(255,255,255,.04);}}
.cc-sector:last-child{{border-bottom:none;}}
.cc-sec-emoji{{font-size:16px;width:22px;text-align:center;flex-shrink:0;}}
.cc-sec-name{{font-size:12px;font-weight:600;color:var(--text);}}
.cc-sec-badge{{font-size:9px;font-weight:700;letter-spacing:.08em;border:1px solid;padding:1px 6px;border-radius:10px;margin-top:1px;display:inline-block;}}
.cc-gms{{font-size:14px;font-weight:700;font-family:var(--mono);margin-left:auto;}}
.cc-alert-label{{font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--muted2);margin-bottom:10px;}}
.cc-alert{{display:flex;align-items:flex-start;gap:8px;padding:7px 0;border-bottom:1px solid rgba(255,255,255,.04);}}
.cc-alert:last-child{{border-bottom:none;}}
.cc-alert-dot{{width:6px;height:6px;border-radius:50%;flex-shrink:0;margin-top:4px;}}
.cc-alert-txt{{font-size:11px;color:var(--muted2);line-height:1.5;}}

/* ── BIAS STRIP ── */
.bias-strip{{background:rgba(255,255,255,.025);border-bottom:1px solid var(--border);padding:8px 40px;display:flex;align-items:center;gap:16px;flex-wrap:wrap;font-size:11px;}}
.bias-label{{font-weight:700;color:var(--muted2);letter-spacing:.06em;text-transform:uppercase;}}
.bias-pill{{padding:3px 10px;border-radius:20px;font-weight:800;font-size:10px;letter-spacing:.05em;}}
.bias-buy{{background:rgba(0,200,117,.15);color:#00c875;border:1px solid rgba(0,200,117,.3);}}
.bias-sell{{background:rgba(255,71,87,.15);color:#ff4757;border:1px solid rgba(255,71,87,.3);}}
.bias-neutral{{background:rgba(92,112,128,.15);color:var(--muted2);border:1px solid rgba(92,112,128,.3);}}
.bias-sep{{color:var(--border);}}
.bias-stat{{color:var(--muted2);}}
.bias-stat strong{{font-family:var(--mono);}}

/* ── TABS ── */
.tab-nav{{display:flex;border-bottom:1px solid var(--border);background:var(--surface);position:sticky;top:0;z-index:100;padding:0 40px;gap:4px;overflow-x:auto;}}
.tab-btn{{padding:13px 18px;background:none;border:none;color:var(--muted);font-size:12px;font-weight:600;cursor:pointer;font-family:'Inter',sans-serif;border-bottom:2px solid transparent;margin-bottom:-1px;transition:all .15s;letter-spacing:.02em;white-space:nowrap;}}
.tab-btn:hover{{color:var(--text)}}.tab-btn.active{{color:var(--text);border-bottom-color:var(--green)}}
.tab-content{{display:none}}.tab-content.active{{display:block}}

/* ── LAYOUT ── */
.container{{max-width:1440px;margin:0 auto;padding:28px 40px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}}
.grid-3{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;transition:border-color .2s;}}
.card:hover{{border-color:#2a3f52}}
.card h3{{font-size:13px;font-weight:700;color:var(--text);border-bottom:1px solid var(--border);padding-bottom:10px;margin-bottom:14px;display:flex;align-items:center;gap:6px;}}
.card-accent-green{{border-left:3px solid var(--green);}}
.card-accent-blue{{border-left:3px solid var(--blue);}}
.card-accent-yellow{{border-left:3px solid var(--yellow);}}
.card-accent-red{{border-left:3px solid var(--red);}}

/* ── INDICATOR TABLE ── */
.ind-table{{width:100%;border-collapse:collapse}}
.ind-table td{{padding:7px 0;border-bottom:1px solid rgba(30,45,61,.6);font-size:12px}}
.ind-table tr:last-child td{{border-bottom:none}}
.ind-name{{font-weight:500;color:var(--muted2)}}.ind-val{{font-family:var(--mono);font-size:11px;font-weight:600;text-align:right;padding-right:12px!important}}.ind-sig{{text-align:right;width:82px}}
.bdg{{padding:3px 8px;border-radius:5px;font-size:9px;font-weight:800;letter-spacing:.5px}}
.b-bull{{background:var(--gd);color:var(--green)}}.b-bear{{background:var(--rd);color:var(--red)}}.b-neut{{background:rgba(92,112,128,.12);color:var(--muted2)}}

/* ── SCORE ── */
.score-display{{font-size:52px;font-weight:900;line-height:1;font-family:var(--mono);letter-spacing:-2px}}
.verdict{{font-size:20px;font-weight:800;text-transform:uppercase;letter-spacing:.06em}}
.gauge-wrap{{width:65%;max-width:480px;height:8px;background:rgba(255,255,255,.06);border-radius:10px;margin:16px auto;position:relative;overflow:hidden}}
.gauge-fill{{height:100%;width:50%;border-radius:10px;transition:all .6s cubic-bezier(.4,0,.2,1)}}
.gauge-center{{position:absolute;left:50%;top:0;bottom:0;width:1px;background:rgba(255,255,255,.25);z-index:2}}
.score-meta{{font-size:11px;color:var(--muted);margin-top:6px}}
.c-strongly-bullish{{color:#f5c400}}.bg-strongly-bullish{{background:linear-gradient(90deg,#f5c400,#ffd700)}}
.c-bullish{{color:var(--green)}}.bg-bullish{{background:linear-gradient(90deg,#00c875,#00e589)}}
.c-sideways{{color:var(--muted2)}}.bg-sideways{{background:var(--muted)}}
.c-bearish{{color:var(--red)}}.bg-bearish{{background:linear-gradient(90deg,#ff4757,#ff6b78)}}
.c-strongly-bearish{{color:#c0392b}}.bg-strongly-bearish{{background:linear-gradient(90deg,#c0392b,#e74c3c)}}
.header-panel{{background:linear-gradient(135deg,#080f17,var(--surface));border-bottom:1px solid var(--border);padding:32px 40px;text-align:center;}}
.header-panel h1{{font-size:24px;font-weight:800;letter-spacing:-.02em;margin-bottom:4px}}
.header-panel>p{{color:var(--muted2);font-size:12px;margin-bottom:24px}}

/* ── MACRO REGIME ── */
.macro-banner{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:30px;text-align:center;margin-bottom:20px;position:relative;overflow:hidden;}}
.macro-banner::before{{content:'';position:absolute;top:0;left:0;width:100%;height:5px;background:{macro_regime_col};}}
.macro-regime-title{{font-size:10px;font-weight:700;letter-spacing:.15em;text-transform:uppercase;color:var(--muted2);margin-bottom:8px;}}
.macro-regime-val{{font-size:40px;font-weight:900;font-family:var(--mono);letter-spacing:-1px;color:{macro_regime_col};margin-bottom:10px;}}
.macro-regime-desc{{font-size:13px;color:var(--muted2);max-width:500px;margin:0 auto;}}
.macro-score-badge{{display:inline-block;padding:4px 14px;border-radius:20px;background:rgba(255,255,255,.05);border:1px solid var(--border);font-size:12px;font-weight:700;margin-top:16px;}}
.factor-table{{width:100%;border-collapse:collapse;font-size:12px;}}
.factor-table th{{background:var(--surface);color:var(--muted2);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;padding:9px 10px;border-bottom:1px solid var(--border);text-align:left;}}
.factor-table td{{padding:10px;border-bottom:1px solid rgba(30,45,61,.5);vertical-align:middle;}}
.factor-table tbody tr:hover{{background:rgba(255,255,255,.02)}}
.factor-status{{font-weight:800;font-size:11px;}}

/* ── SECTOR ROTATION ── */
.sr-header{{background:linear-gradient(135deg,#060c14,#0a1520,#060c18);border-bottom:1px solid var(--border);padding:24px 40px}}
.sr-header h2{{font-size:20px;font-weight:800;margin-bottom:4px}}
.sr-header>p{{font-size:12px;color:var(--muted2)}}
.sr-layout{{display:grid;grid-template-columns:1fr 1fr;gap:20px;padding:24px 40px}}
@media(max-width:960px){{.sr-layout{{grid-template-columns:1fr}}}}
.rrg-card{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px}}
.rrg-card h3{{font-size:13px;font-weight:700;margin-bottom:4px}}
.rrg-subtitle{{font-size:11px;color:var(--muted2);margin-bottom:12px}}
#rrgCanvas{{width:100%;border-radius:8px;cursor:crosshair}}
.rrg-legend{{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px}}
.rrg-leg-item{{display:flex;align-items:center;gap:5px;font-size:11px;color:var(--muted2)}}
.rrg-dot{{width:9px;height:9px;border-radius:50%;display:inline-block}}
.rotation-table{{width:100%;border-collapse:collapse;font-size:12px}}
.rotation-table th{{background:var(--surface);color:var(--muted2);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;padding:9px 10px;border-bottom:1px solid var(--border);text-align:left;position:sticky;top:0;z-index:5;white-space:nowrap;cursor:pointer;user-select:none;}}
.rotation-table th:hover{{color:var(--text);}}
.rotation-table th.sort-asc::after{{content:' ▲'}}
.rotation-table th.sort-desc::after{{content:' ▼'}}
.rotation-table td{{padding:9px 10px;border-bottom:1px solid rgba(30,45,61,.5);vertical-align:middle}}
.rotation-table tbody tr:hover{{background:rgba(255,255,255,.02)}}
.phase-badge{{display:inline-flex;align-items:center;gap:4px;padding:3px 9px;border-radius:12px;font-size:10px;font-weight:800;white-space:nowrap;letter-spacing:.03em}}
.ph-LEADING{{background:rgba(0,200,117,.12);color:#00c875;border:1px solid rgba(0,200,117,.25)}}
.ph-IMPROVING{{background:rgba(77,166,255,.12);color:#4da6ff;border:1px solid rgba(77,166,255,.25)}}
.ph-WEAKENING{{background:rgba(245,196,0,.12);color:#f5c400;border:1px solid rgba(245,196,0,.25)}}
.ph-LAGGING{{background:rgba(255,71,87,.12);color:#ff4757;border:1px solid rgba(255,71,87,.25)}}
.alert-card{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px}}
.alert-card h3{{font-size:13px;font-weight:700;margin-bottom:14px;border-bottom:1px solid var(--border);padding-bottom:10px}}
.alert-item{{display:flex;gap:12px;padding:10px 0;border-bottom:1px solid rgba(30,45,61,.4)}}
.alert-item:last-child{{border-bottom:none}}
.alert-badge{{padding:3px 9px;border-radius:6px;font-size:9px;font-weight:800;flex-shrink:0;height:fit-content;margin-top:2px;white-space:nowrap;letter-spacing:.05em}}
.ab-HIGH{{background:rgba(255,71,87,.18);color:#ff4757;border:1px solid rgba(255,71,87,.3)}}
.ab-MEDIUM{{background:rgba(245,196,0,.18);color:#f5c400;border:1px solid rgba(245,196,0,.3)}}
.ab-INFO{{background:rgba(77,166,255,.18);color:#4da6ff;border:1px solid rgba(77,166,255,.3)}}
.alert-text{{font-size:11px;line-height:1.5;color:var(--muted2)}}
.alert-type{{font-size:11px;font-weight:700;color:var(--text);margin-bottom:2px}}
.heatmap-wrap{{overflow-x:auto;padding-bottom:8px}}
.hm-cell{{padding:5px 3px;border-radius:4px;text-align:center;font-family:var(--mono);font-size:9px;font-weight:600;min-width:40px;cursor:default;transition:transform .1s}}
.hm-cell:hover{{transform:scale(1.12);z-index:2;position:relative}}
.sparkline{{display:inline-block}}.ret{{display:inline-block;font-family:var(--mono);font-size:11px;font-weight:700}}
.ret-pos{{color:var(--green)}}.ret-neg{{color:var(--red)}}.ret-neu{{color:var(--muted2)}}
.tbl-wrap{{overflow-x:auto;max-height:500px;overflow-y:auto}}
.gms-chip{{font-family:var(--mono);font-size:11px;font-weight:700;padding:2px 6px;border-radius:5px;}}
.gms-pos{{background:rgba(0,200,117,.12);color:var(--green);}}.gms-neg{{background:rgba(255,71,87,.12);color:var(--red);}}.gms-neu{{background:rgba(92,112,128,.12);color:var(--muted2);}}
.bullish-panel{{background:linear-gradient(135deg,rgba(0,200,117,.04),rgba(77,166,255,.04));border:1px solid rgba(0,200,117,.15);border-radius:14px;padding:20px;margin-bottom:20px;}}
.bullish-panel h3{{font-size:13px;font-weight:700;color:var(--green);margin-bottom:14px;}}
.bp-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;}}
.bp-sector{{background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:10px;padding:12px;transition:border-color .2s;cursor:default;}}
.bp-sector:hover{{border-color:rgba(0,200,117,.3);}}
.bp-sector-top{{display:flex;align-items:center;gap:8px;margin-bottom:6px;}}
.bp-emoji{{font-size:18px;}}.bp-name{{font-size:12px;font-weight:700;color:var(--text);}}.bp-phase{{font-size:9px;font-weight:800;letter-spacing:.06em;}}
.bp-stats{{display:grid;grid-template-columns:1fr 1fr;gap:4px;}}.bp-stat{{font-size:10px;color:var(--muted2);}}.bp-val{{font-family:var(--mono);font-size:11px;font-weight:700;}}

/* ── HISTORICAL ── */
.hist-header{{background:linear-gradient(135deg,#060c14,#0a1520);border-bottom:1px solid var(--border);padding:24px 40px}}
.hist-header h2{{font-size:20px;font-weight:800;margin-bottom:4px}}
.hist-header>p{{font-size:12px;color:var(--muted2)}}
.timeline-wrap{{overflow-x:auto;padding-bottom:8px;}}
.timeline-grid{{display:grid;gap:3px;min-width:600px;}}
.tl-label{{font-size:10px;font-weight:600;color:var(--muted2);padding:4px 8px;white-space:nowrap;display:flex;align-items:center;gap:4px;}}
.tl-cell{{padding:4px 2px;border-radius:4px;text-align:center;font-size:9px;font-weight:700;cursor:default;transition:transform .1s;}}
.tl-cell:hover{{transform:scale(1.08);z-index:2;position:relative;}}
.tl-LEADING{{background:rgba(0,200,117,.2);color:#00c875;}}.tl-IMPROVING{{background:rgba(77,166,255,.2);color:#4da6ff;}}
.tl-WEAKENING{{background:rgba(245,196,0,.2);color:#f5c400;}}.tl-LAGGING{{background:rgba(255,71,87,.2);color:#ff4757;}}.tl-NA{{background:rgba(92,112,128,.1);color:var(--muted);}}
.pattern-card{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;margin-bottom:16px;}}
.pattern-card h3{{font-size:13px;font-weight:700;margin-bottom:12px;border-bottom:1px solid var(--border);padding-bottom:10px;}}
.pattern-item{{display:flex;gap:10px;padding:9px 0;border-bottom:1px solid rgba(30,45,61,.4);font-size:12px;color:var(--muted2);}}
.pattern-item:last-child{{border-bottom:none;}}
.ph-return-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-top:10px;}}
.ph-ret-card{{background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:10px;padding:14px;text-align:center;}}
.ph-ret-phase{{font-size:10px;font-weight:800;letter-spacing:.06em;margin-bottom:6px;}}.ph-ret-val{{font-size:22px;font-weight:800;font-family:var(--mono);}}.ph-ret-count{{font-size:10px;color:var(--muted2);margin-top:4px;}}

/* ── PREDICTION TRACKER ── */
.pred-tracker-card{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;margin-bottom:20px;}}
.pred-tracker-card h3{{font-size:13px;font-weight:700;border-bottom:1px solid var(--border);padding-bottom:10px;margin-bottom:14px;}}
.pred-stats-row{{display:flex;gap:20px;flex-wrap:wrap;margin-bottom:16px;}}
.pred-stat-chip{{background:rgba(255,255,255,.04);border:1px solid var(--border);border-radius:10px;padding:10px 16px;text-align:center;}}
.pred-stat-label{{font-size:10px;color:var(--muted2);margin-bottom:4px;}}
.pred-stat-val{{font-size:22px;font-weight:800;font-family:var(--mono);}}
.pred-legend{{display:flex;gap:16px;flex-wrap:wrap;font-size:10px;color:var(--muted2);margin-top:10px;}}
.pred-dot{{width:10px;height:3px;border-radius:2px;display:inline-block;margin-right:4px;vertical-align:middle;}}

/* ── TRADE SETUPS TABLE ── */
.setups-header{{background:linear-gradient(135deg,#060c14,#0a1520);border-bottom:1px solid var(--border);padding:24px 40px}}
.setups-header h2{{font-size:20px;font-weight:800;margin-bottom:4px}}
.setups-header>p{{font-size:12px;color:var(--muted2)}}
.setups-filters{{display:flex;gap:12px;flex-wrap:wrap;padding:16px 40px;border-bottom:1px solid var(--border);background:var(--surface);align-items:center;}}
.filter-group{{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted2);}}
.filter-group label{{font-weight:600;}}
.filter-btn{{padding:4px 12px;border-radius:20px;border:1px solid var(--border);background:var(--card);color:var(--muted2);font-size:10px;font-weight:700;cursor:pointer;font-family:'Inter',sans-serif;transition:all .15s;}}
.filter-btn:hover,.filter-btn.active{{background:rgba(77,166,255,.15);color:var(--blue);border-color:rgba(77,166,255,.4);}}
.filter-btn.active-green{{background:rgba(0,200,117,.15);color:var(--green);border-color:rgba(0,200,117,.4);}}
.setups-tbl-wrap{{padding:20px 40px;overflow-x:auto;}}
.setups-table{{width:100%;border-collapse:collapse;font-size:12px;}}
.setups-table th{{background:var(--surface);color:var(--muted2);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;padding:10px 12px;border-bottom:1px solid var(--border);text-align:left;position:sticky;top:0;z-index:5;white-space:nowrap;cursor:pointer;user-select:none;}}
.setups-table th:hover{{color:var(--text);}}
.setups-table th.sort-asc::after{{content:' ▲'}}.setups-table th.sort-desc::after{{content:' ▼'}}
.setups-table td{{padding:10px 12px;border-bottom:1px solid rgba(30,45,61,.5);vertical-align:middle;}}
.setups-table tbody tr:hover{{background:rgba(255,255,255,.02);cursor:pointer;}}
.sym-cell{{font-weight:800;color:var(--text);font-size:13px;}}
.name-cell{{font-size:11px;color:var(--muted2);}}
.sc-buy-badge{{display:inline-flex;align-items:center;gap:3px;padding:2px 7px;border-radius:10px;font-size:9px;font-weight:800;background:rgba(0,200,117,.15);color:var(--green);border:1px solid rgba(0,200,117,.3);white-space:nowrap;}}
.sc-wl-badge{{display:inline-flex;align-items:center;gap:3px;padding:2px 7px;border-radius:10px;font-size:9px;font-weight:700;background:rgba(168,85,247,.12);color:#a855f7;border:1px solid rgba(168,85,247,.25);white-space:nowrap;}}
.omni-rank{{font-family:var(--mono);font-weight:800;font-size:13px;}}
.setups-count-bar{{display:flex;gap:16px;flex-wrap:wrap;padding:8px 40px 0;font-size:11px;color:var(--muted2);}}
.setups-count-bar strong{{font-family:var(--mono);}}

/* ── FII CHART ── */
.fiidii-chart-wrap{{position:relative;height:160px;}}
.fiidii-legend{{display:flex;gap:12px;align-items:center;margin-top:8px;font-size:10px;color:var(--muted2);flex-wrap:wrap;}}
.fiidii-leg-dot{{width:10px;height:3px;border-radius:2px;display:inline-block;margin-right:3px;vertical-align:middle;}}

/* ── MISC ── */
footer{{text-align:center;padding:20px;color:var(--muted);font-size:10px;border-top:1px solid var(--border);margin-top:40px;}}
.section-divider{{padding:0 40px 24px;}}
.tag-green{{color:var(--green);font-weight:700;}}.tag-red{{color:var(--red);font-weight:700;}}.tag-blue{{color:var(--blue);font-weight:700;}}.tag-yellow{{color:var(--yellow);font-weight:700;}}
.fade-in{{animation:fadeIn .4s ease;}}
@keyframes fadeIn{{from{{opacity:0;transform:translateY(8px);}}to{{opacity:1;transform:translateY(0);}}}}
.stat-chip{{display:inline-flex;align-items:center;gap:5px;background:rgba(255,255,255,.04);border:1px solid var(--border);border-radius:8px;padding:5px 12px;font-size:11px;}}
.stat-chip strong{{font-family:var(--mono);font-weight:700;}}
.stat-chips-row{{display:flex;gap:10px;flex-wrap:wrap;margin:16px 0;}}
.coverage-chart{{height:80px;display:flex;align-items:flex-end;gap:3px;padding:0 4px;}}
.cov-bar{{flex:1;border-radius:3px 3px 0 0;min-height:4px;transition:height .3s;cursor:default;position:relative;}}
</style>
</head>
<body>

<!-- ══ COMMAND CENTER HERO ══ -->
<div class="cc-hero">
  <div class="cc-top">
    <span class="cc-logo">⚡ India Market Command Center v5.0</span>
    <span class="cc-ts">📅 {scan_date}</span>
  </div>
  <div class="cc-main">
    <div class="cc-verdict-block">
      <div class="cc-verdict-label">Market Direction</div>
      <div id="cc-score" class="cc-verdict-score" style="color:var(--green);">{composite_score:+.0f}</div>
      <div id="cc-verdict" class="cc-verdict-text" style="color:var(--green);">{regime_icon} {regime}</div>
      <div class="cc-verdict-gauge"><div id="cc-gauge-fill" class="cc-verdict-gauge-fill"
        style="width:{min(100,max(0,(composite_score+100)/2)):.0f}%;background:var(--green);"></div></div>
      <div class="cc-verdict-sub">
        <span>📊 <strong>{len(indicators)}</strong> Indicators</span>
        <span>🌐 Macro: <strong style="color:{macro_regime_col};">{macro_regime}</strong></span>
        <span>🏭 {len(sector_results)} Sectors</span>
        <span>🎯 {_n_setups} Setups</span>
      </div>
    </div>
    <div class="cc-coverage-block">
      <div class="cc-cov-label">Bullish Nifty50 Coverage</div>
      <div class="cc-cov-ring-wrap">
        <svg class="cc-ring-svg" width="70" height="70" viewBox="0 0 70 70">
          <circle cx="35" cy="35" r="28" fill="none" stroke="rgba(255,255,255,.06)" stroke-width="8"/>
          <circle cx="35" cy="35" r="28" fill="none" stroke="#00c875" stroke-width="8"
            stroke-dasharray="{min(100,bullish_coverage)*1.759:.1f} 175.9"
            stroke-dashoffset="43.97" stroke-linecap="round"/>
        </svg>
        <div>
          <div class="cc-cov-pct" style="color:{'#00c875' if bullish_coverage>60 else '#f5c400' if bullish_coverage>35 else '#ff4757'};">{bullish_coverage:.1f}%</div>
          <div class="cc-cov-sub">Nifty wt in<br>LEADING+IMPROVING</div>
        </div>
      </div>
      <div class="cc-cov-label" style="margin-top:2px;">Top Bullish Sectors by Growth</div>
      <div class="cc-top-sectors">{top3_html if top3_html else '<p style="color:var(--muted);font-size:11px;padding:8px 0;">No bullish sectors detected.</p>'}</div>
    </div>
    <div class="cc-alerts-block">
      <div class="cc-alert-label">⚡ Critical Rotation Signals</div>
      {top_alerts_html if top_alerts_html else '<p style="color:var(--muted);font-size:11px;padding:8px 0;">No critical signals. Market in equilibrium.</p>'}
    </div>
  </div>
</div>

<!-- ══ BIAS STRIP ══ -->
<div class="bias-strip">
  <span class="bias-label">Intraday Bias</span>
  <span class="bias-pill {_bias_pill_cls}">{_bias_icon} {intraday_bias_label} ({intraday_bias_score:+.0f})</span>
  <span class="bias-sep">|</span>
  <span class="bias-stat">FII 30D: <strong style="color:{_fii30_col};">₹{fii_30d_net:+,.0f} Cr</strong></span>
  <span class="bias-sep">|</span>
  <span class="bias-stat">DII 30D: <strong style="color:{_dii30_col};">₹{dii_30d_net:+,.0f} Cr</strong></span>
  <span class="bias-sep">|</span>
  <span class="bias-stat">🎯 BUY Signals: <strong style="color:var(--green);">{_n_buys}</strong></span>
  <span class="bias-sep">|</span>
  <span class="bias-stat">📋 Trade Picks: <strong style="color:var(--blue);">{_n_setups} stocks</strong></span>
  <span class="bias-sep">|</span>
  <span class="bias-stat">🔮 Pred Accuracy: <strong style="color:{_pred_acc_col};">{pred_accuracy:.1f}%</strong> ({pred_correct}/{pred_total})</span>
</div>

<!-- ══ TAB NAV ══ -->
<nav class="tab-nav">
  <button class="tab-btn active" id="tab-btn-sentiment" onclick="showTab('sentiment')">📊 Market Direction ({len(indicators)} Indicators)</button>
  <button class="tab-btn" id="tab-btn-macro" onclick="showTab('macro')">🌐 Macro Regime</button>
  <button class="tab-btn" id="tab-btn-rotation" onclick="showTab('rotation')">🔄 Sector Rotation ({len(sector_results)} Sectors)</button>
  <button class="tab-btn" id="tab-btn-history" onclick="showTab('history')">📜 Historical + Predictions</button>
  <button class="tab-btn" id="tab-btn-setups" onclick="showTab('setups')">🎯 Trade Setups ({_n_setups} Stocks)</button>
</nav>

<!-- ══ TAB 1: MARKET DIRECTION ══ -->
<div id="tab-sentiment" class="tab-content active">
  <div class="header-panel">
    <h1>📊 Market Direction Engine</h1>
    <p>Generated: {scan_date} &nbsp;·&nbsp; {len(indicators)} weighted indicators across {len(categories)} categories</p>
    <div id="scoreDisplay" class="score-display">0</div>
    <div id="verdictDisplay" class="verdict">CALCULATING...</div>
    <div class="gauge-wrap"><div class="gauge-center"></div><div id="gaugeFill" class="gauge-fill"></div></div>
    <div class="score-meta">Weighted composite based on <span id="indCount">0</span> active indicators</div>
  </div>
  <div class="container">
    <div class="grid" style="margin-top:24px;">
      {cards_html}
    </div>
    <div class="card fade-in" style="margin-top:16px;">
      <h3>💰 FII vs DII Daily Net Flow — Last 30 Trading Days</h3>
      <div class="fiidii-chart-wrap">
        <canvas id="fiidiiCanvas" height="140" style="width:100%;display:block;"></canvas>
      </div>
      <div class="fiidii-legend">
        <span><span class="fiidii-leg-dot" style="background:#4da6ff;"></span>FII Net (₹ Cr)</span>
        <span><span class="fiidii-leg-dot" style="background:#00c875;"></span>DII Net (₹ Cr)</span>
        <span style="margin-left:auto;font-family:var(--mono);">FII 30D: <strong style="color:{'#00c875' if fii_30d_net>0 else '#ff4757'};">₹{fii_30d_net:+,.0f} Cr</strong> &nbsp;|&nbsp; DII 30D: <strong style="color:{'#00c875' if dii_30d_net>0 else '#ff4757'};">₹{dii_30d_net:+,.0f} Cr</strong></span>
      </div>
    </div>
  </div>
</div>

<!-- ══ TAB 2: MACRO REGIME ══ -->
<div id="tab-macro" class="tab-content">
  <div class="header-panel">
    <h1>🌐 Global & Domestic Macro Regime</h1>
    <p>Integrated from market_regime_model · 10 macro factors · Updated: {scan_date}</p>
  </div>
  <div class="container">
    <div class="macro-banner fade-in">
      <div class="macro-regime-title">Current Macro Regime</div>
      <div class="macro-regime-val">{macro_regime}</div>
      <div class="macro-regime-desc">{macro_regime_desc}</div>
      <div class="macro-score-badge">Net Regime Score: {macro_regime_score:+}</div>
    </div>
    <div class="card fade-in">
      <h3>📋 Macro Factor Breakdown</h3>
      <div class="tbl-wrap">
        <table class="factor-table">
          <thead><tr>
            <th>Factor</th><th>Status</th><th>Score</th><th>Reasoning</th>
          </tr></thead>
          <tbody id="macroFactorBody"></tbody>
        </table>
      </div>
    </div>
    <div class="grid" style="margin-top:16px;">
      <div class="card fade-in card-accent-blue">
        <h3>🇮🇳 India Macro Flags <span style="font-size:9px;color:var(--muted2);font-weight:400;">(Monthly update: inputs/macro_flags.json)</span></h3>
        <div id="indiaFlagsContainer"></div>
      </div>
      <div class="card fade-in card-accent-yellow">
        <h3>📐 Macro Strategy Playbook</h3>
        <div id="macroPlaybook"></div>
      </div>
    </div>
  </div>
</div>

<!-- ══ TAB 3: SECTOR ROTATION ══ -->
<div id="tab-rotation" class="tab-content">
  <div class="sr-header">
    <h2>🔄 Smart Money Sector Rotation Tracker</h2>
    <p>Relative Rotation Graph (RRG) + Growth Momentum Scoring — {len(sector_results)} NSE Sector Indices vs Nifty 50 &nbsp;·&nbsp; {scan_date}</p>
  </div>
  <div class="section-divider" style="padding-top:24px;">
    <div class="bullish-panel fade-in">
      <h3>🟢 Currently Bullish Sectors (LEADING + IMPROVING) — Ranked by Growth Momentum Score</h3>
      <div class="bp-grid" id="bullishSectorsGrid"></div>
    </div>
  </div>
  <div class="sr-layout">
    <div class="rrg-card">
      <h3>📍 Relative Rotation Graph (RRG)</h3>
      <p class="rrg-subtitle">Dot size = Nifty50 weight. Hover for details. GMS = Growth Momentum Score.</p>
      <canvas id="rrgCanvas" width="480" height="480"></canvas>
      <div class="rrg-legend">
        <span class="rrg-leg-item"><span class="rrg-dot" style="background:#00c875"></span>Leading</span>
        <span class="rrg-leg-item"><span class="rrg-dot" style="background:#4da6ff"></span>Improving</span>
        <span class="rrg-leg-item"><span class="rrg-dot" style="background:#f5c400"></span>Weakening</span>
        <span class="rrg-leg-item"><span class="rrg-dot" style="background:#ff4757"></span>Lagging</span>
      </div>
      <div id="rrg-tooltip" style="display:none;position:fixed;background:#111820;border:1px solid #1e2d3d;border-radius:12px;padding:14px 18px;font-size:12px;pointer-events:none;z-index:999;min-width:220px;box-shadow:0 12px 40px rgba(0,0,0,.7);"></div>
    </div>
    <div class="alert-card">
      <h3>⚡ Smart Money Rotation Signals</h3>
      <div id="alertsContainer"></div>
    </div>
  </div>
  <div class="section-divider">
    <div class="card">
      <h3>📊 Sector Rotation Leaderboard — Click column headers to sort</h3>
      <div class="tbl-wrap">
        <table class="rotation-table" id="rotTbl">
          <thead><tr>
            <th onclick="sortRotTable(0)">Sector</th>
            <th onclick="sortRotTable(1)">Phase</th>
            <th onclick="sortRotTable(2)">GMS</th>
            <th onclick="sortRotTable(3)">RS-Ratio</th>
            <th onclick="sortRotTable(4)">RS-Mom</th>
            <th onclick="sortRotTable(5)">1W</th>
            <th onclick="sortRotTable(6)">1M</th>
            <th onclick="sortRotTable(7)">3M</th>
            <th onclick="sortRotTable(8)">vs Nifty 1M</th>
            <th onclick="sortRotTable(9)">Nifty Wt</th>
            <th>RS Trend (12W)</th>
            <th>Phase Trail →</th>
          </tr></thead>
          <tbody id="rotationTableBody"></tbody>
        </table>
      </div>
    </div>
  </div>
  <div class="section-divider">
    <div class="card">
      <h3>🌡️ 12-Week Sector RS Heatmap — Relative Strength vs Nifty 50</h3>
      <div class="heatmap-wrap"><div id="heatmapGrid"></div></div>
    </div>
  </div>
</div>

<!-- ══ TAB 4: HISTORICAL + PREDICTIONS ══ -->
<div id="tab-history" class="tab-content">
  <div class="hist-header">
    <h2>📜 Historical Rotation + Prediction Accuracy Tracker</h2>
    <p>12-Week sector phase timelines · Bullish coverage history · Daily prediction vs actual · {scan_date}</p>
  </div>
  <div class="container">
    <!-- Prediction Tracker -->
    <div class="pred-tracker-card fade-in">
      <h3>🔮 Coverage Prediction Tracker — Predicted vs Actual (Persistence Model)</h3>
      <div class="pred-stats-row">
        <div class="pred-stat-chip">
          <div class="pred-stat-label">Prediction Accuracy</div>
          <div class="pred-stat-val" style="color:{_pred_acc_col};">{pred_accuracy:.1f}%</div>
        </div>
        <div class="pred-stat-chip">
          <div class="pred-stat-label">Correct Predictions</div>
          <div class="pred-stat-val" style="color:var(--green);">{pred_correct}</div>
        </div>
        <div class="pred-stat-chip">
          <div class="pred-stat-label">Total Tracked Days</div>
          <div class="pred-stat-val">{pred_total}</div>
        </div>
        <div class="pred-stat-chip">
          <div class="pred-stat-label">Today's Actual Coverage</div>
          <div class="pred-stat-val" style="color:{'#00c875' if bullish_coverage>60 else '#f5c400' if bullish_coverage>35 else '#ff4757'};">{bullish_coverage:.1f}%</div>
        </div>
        <div class="pred-stat-chip">
          <div class="pred-stat-label">Tomorrow's Prediction</div>
          <div class="pred-stat-val" style="color:var(--blue);">{next_day_predicted:.1f}%</div>
        </div>
      </div>
      <canvas id="predCanvas" height="120" style="width:100%;display:block;border-radius:8px;"></canvas>
      <div class="pred-legend">
        <span><span class="pred-dot" style="background:#00c875;"></span>Actual Coverage</span>
        <span><span class="pred-dot" style="background:#4da6ff;border:1px dashed #4da6ff;"></span>Predicted (prev-day)</span>
        <span style="margin-left:auto;font-size:10px;color:var(--muted2);">Correct = within 10pp of actual. Tomorrow predicted = {next_day_predicted:.1f}%</span>
      </div>
    </div>
    <!-- Coverage History -->
    <div class="card fade-in" style="margin-bottom:20px;">
      <h3>📈 Bullish Coverage History — % of Nifty50 Weight in LEADING+IMPROVING (12 Weeks)</h3>
      <div id="coverageChartWrap">
        <p style="color:var(--muted2);font-size:12px;padding:20px 0;">Loading coverage history...</p>
      </div>
    </div>
    <!-- Phase Timeline -->
    <div class="card fade-in" style="margin-bottom:20px;">
      <h3>🗓️ 12-Week Sector Phase Timeline — Smart Money Rotation Map</h3>
      <div class="timeline-wrap"><div id="timelineGrid" class="timeline-grid"></div></div>
      <div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:12px;font-size:10px;color:var(--muted2);">
        <span style="display:flex;align-items:center;gap:4px;"><span style="width:14px;height:14px;background:rgba(0,200,117,.2);border-radius:3px;display:inline-block;"></span>LEADING</span>
        <span style="display:flex;align-items:center;gap:4px;"><span style="width:14px;height:14px;background:rgba(77,166,255,.2);border-radius:3px;display:inline-block;"></span>IMPROVING</span>
        <span style="display:flex;align-items:center;gap:4px;"><span style="width:14px;height:14px;background:rgba(245,196,0,.2);border-radius:3px;display:inline-block;"></span>WEAKENING</span>
        <span style="display:flex;align-items:center;gap:4px;"><span style="width:14px;height:14px;background:rgba(255,71,87,.2);border-radius:3px;display:inline-block;"></span>LAGGING</span>
      </div>
    </div>
    <!-- Patterns -->
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:20px;" class="fade-in">
      <div class="pattern-card">
        <h3>🔍 Detected Rotation Patterns (Last 12 Weeks)</h3>
        <div id="patternsContainer"><p style="color:var(--muted2);font-size:12px;padding:10px 0;">Loading patterns...</p></div>
      </div>
      <div class="pattern-card">
        <h3>📊 Historical Returns by RRG Phase</h3>
        <p style="font-size:11px;color:var(--muted2);margin-bottom:10px;">Average 1M return when sector was in each phase:</p>
        <div class="ph-return-grid" id="phaseReturnsGrid"></div>
      </div>
    </div>
    <div class="pattern-card fade-in">
      <h3>🔗 Market Direction Linkage — Sector Rotation Insights</h3>
      <div id="linkageInsights"></div>
    </div>
  </div>
</div>

<!-- ══ TAB 5: TRADE SETUPS ══ -->
<div id="tab-setups" class="tab-content">
  <div class="setups-header">
    <h2>🎯 Trade Setups — Top Stocks in LEADING & IMPROVING Sectors</h2>
    <p>Ranked by Omni Rank · Sortable by any column · BUY signals & watchlist highlighted · {scan_date}</p>
  </div>
  <div class="setups-filters">
    <div class="filter-group">
      <label>Phase:</label>
      <button class="filter-btn active" id="fPhaseAll" onclick="filterSetups('phase','ALL')">ALL</button>
      <button class="filter-btn" id="fPhaseLead" onclick="filterSetups('phase','LEADING')">LEADING</button>
      <button class="filter-btn" id="fPhaseImpr" onclick="filterSetups('phase','IMPROVING')">IMPROVING</button>
    </div>
    <div class="filter-group">
      <label>Signal:</label>
      <button class="filter-btn active-green" id="fSigAll" onclick="filterSetups('signal','ALL')">ALL</button>
      <button class="filter-btn" id="fSigBuy" onclick="filterSetups('signal','BUY')">🟢 BUY Only</button>
      <button class="filter-btn" id="fSigWL" onclick="filterSetups('signal','WL')">📋 Watchlist</button>
    </div>
    <div class="filter-group" style="margin-left:auto;">
      <label>Search:</label>
      <input id="setupSearch" type="text" placeholder="Symbol or name..." oninput="filterSetups('search',this.value)"
        style="background:var(--card);border:1px solid var(--border);color:var(--text);padding:5px 10px;border-radius:8px;font-size:11px;outline:none;width:150px;">
    </div>
  </div>
  <div class="setups-count-bar" id="setupsCountBar"></div>
  <div class="setups-tbl-wrap">
    <table class="setups-table" id="setupsTbl">
      <thead><tr>
        <th onclick="sortSetups(0)">#</th>
        <th onclick="sortSetups(1)">Symbol</th>
        <th onclick="sortSetups(2)">Stock Name</th>
        <th onclick="sortSetups(3)">Sector</th>
        <th onclick="sortSetups(4)">Phase</th>
        <th onclick="sortSetups(5)">Omni Rank</th>
        <th onclick="sortSetups(6)">Momentum</th>
        <th onclick="sortSetups(7)">Quality</th>
        <th onclick="sortSetups(8)">Buy Score</th>
        <th onclick="sortSetups(9)">Signal</th>
        <th>Watchlist</th>
        <th>Action</th>
      </tr></thead>
      <tbody id="setupsTableBody"></tbody>
    </table>
  </div>
</div>

<footer>India Market Command Center v5.0 &nbsp;|&nbsp; {len(indicators)} Indicators &nbsp;|&nbsp; Macro Regime &nbsp;|&nbsp; RRG Sector Rotation &nbsp;|&nbsp; Sortable Trade Setups &nbsp;|&nbsp; Prediction Tracker &nbsp;|&nbsp; Not financial advice. Educational use only.</footer>

<script>
const INDICATORS      = {inds_json};
const SECTOR_DATA     = {sector_json};
const ROTATION_ALERTS = {alerts_json};
const HEATMAP_WEEKS   = {heatmap_json};
const BWH_DATA        = {bwt_json};
const HIST_DATA       = {hist_json};
const COMPOSITE_SCORE = {composite_score};
const BULLISH_COVERAGE = {bullish_coverage};
const ALL_PICKS       = {picks_json};
const FII_CHART_DATA  = {fii_chart_json};
const MACRO_FACTORS   = {macro_factors_json};
const PRED_DATA       = {pred_chart_json};
const NEXT_PRED       = {next_day_predicted};
</script>
"""

# ─── JAVASCRIPT ───────────────────────────────────────────────────────────────
HTML_JS = r"""
<script>
// ── TAB SYSTEM ──────────────────────────────────────────────────────────────
function showTab(tab) {
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.getElementById('tab-' + tab).classList.add('active');
    document.getElementById('tab-btn-' + tab).classList.add('active');
    if (tab === 'rotation') renderRotationTab();
    if (tab === 'history')  renderHistoryTab();
    if (tab === 'setups')   renderSetupsTab();
    if (tab === 'macro')    renderMacroTab();
}

// ── SCORING ENGINE ───────────────────────────────────────────────────────────
function calculateScore() {
    let tw=0,ws=0,ac=0;
    document.querySelectorAll('tr[data-weight]').forEach(r => {
        const w=parseFloat(r.getAttribute('data-weight')),s=parseFloat(r.getAttribute('data-signal'));
        if(!isNaN(w)&&!isNaN(s)){tw+=w; ws+=s*w; ac++;}
    });
    const n=tw>0?Math.round((ws/tw)*100):0;
    const sd=document.getElementById('scoreDisplay'),vd=document.getElementById('verdictDisplay'),gf=document.getElementById('gaugeFill');
    if(document.getElementById('indCount')) document.getElementById('indCount').innerText=ac;
    let cls='sideways',vt='SIDEWAYS ↔';
    if(n>60){cls='strongly-bullish';vt='STRONGLY BULLISH 🚀';}
    else if(n>25){cls='bullish';vt='BULLISH 📈';}
    else if(n<-60){cls='strongly-bearish';vt='STRONGLY BEARISH 💥';}
    else if(n<-25){cls='bearish';vt='BEARISH 📉';}
    sd.innerText=(n>0?'+':'')+n; sd.className='score-display c-'+cls;
    vd.innerText=vt; vd.className='verdict c-'+cls;
    gf.style.width=((n+100)/200*100)+'%'; gf.className='gauge-fill bg-'+cls;
}

// ── MACRO REGIME TAB ─────────────────────────────────────────────────────────
let macroRendered=false;
function renderMacroTab() {
    if(macroRendered) return;
    macroRendered=true;
    // Factor table
    const tb=document.getElementById('macroFactorBody');
    if(tb && MACRO_FACTORS && MACRO_FACTORS.length) {
        tb.innerHTML=MACRO_FACTORS.map(f=>`<tr>
          <td style="font-weight:600;color:var(--text);">${f.name}</td>
          <td><span class="factor-status" style="color:${f.color};">${f.status}</span></td>
          <td><span class="mono" style="font-weight:800;color:${f.color};">${f.points>=0?'+':''}${f.points}</span></td>
          <td style="color:var(--muted2);font-size:11px;">${f.reason}</td>
        </tr>`).join('');
    }
    // India flags
    const ifEl=document.getElementById('indiaFlagsContainer');
    if(ifEl) {
        const indInds=INDICATORS.filter(i=>i.category==='India Macro 🇮🇳');
        if(indInds.length) {
            ifEl.innerHTML=`<table class="ind-table">`+indInds.map(i=>{
                const badge=i.signal>0?'<span class="bdg b-bull">BULLISH</span>':i.signal<0?'<span class="bdg b-bear">BEARISH</span>':'<span class="bdg b-neut">NEUTRAL</span>';
                return `<tr data-weight="${i.weight}" data-signal="${i.signal}">
                  <td class="ind-name">${i.name}</td>
                  <td class="ind-val" style="font-size:10px;max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${i.value_str}">${i.value_str}</td>
                  <td class="ind-sig">${badge}</td>
                </tr>`;
            }).join('')+'</table>';
        } else {
            ifEl.innerHTML='<p style="color:var(--muted2);font-size:11px;padding:10px 0;">No macro flags loaded. Update inputs/macro_flags.json</p>';
        }
    }
    // Playbook
    const pb=document.getElementById('macroPlaybook');
    if(pb && MACRO_FACTORS) {
        const score=MACRO_FACTORS.reduce((s,f)=>s+f.points,0);
        let regime, desc, strat, col;
        if(score>=5){regime="STRONG BULL";col="#00c875";strat="Aggressive long positions. Buy breakouts. Overweight high-beta sectors.";}
        else if(score>=1){regime="BULL / SIDEWAYS";col="#3fb950";strat="Stock-specific action. Buy on dips. Overall trend positive.";}
        else if(score>=-2){regime="SIDEWAYS / CHOPPY";col="#f5c400";strat="High cash. Mean-reversion trades. Avoid breakout buys.";}
        else{regime="BEARISH";col="#ff4757";strat="Capital preservation. Defensive sectors only. Cash is king.";}
        const bullish=MACRO_FACTORS.filter(f=>f.status==='Bullish').length;
        const bearish=MACRO_FACTORS.filter(f=>f.status==='Bearish').length;
        pb.innerHTML=`
          <div style="margin-bottom:14px;">
            <div style="font-size:10px;color:var(--muted2);margin-bottom:4px;">Macro Score</div>
            <div style="font-size:28px;font-weight:800;font-family:var(--mono);color:${col};">${score>=0?'+':''}${score}</div>
            <div style="font-size:14px;font-weight:700;color:${col};">${regime}</div>
          </div>
          <div style="display:flex;gap:12px;margin-bottom:14px;">
            <div style="background:rgba(0,200,117,.08);border:1px solid rgba(0,200,117,.2);border-radius:8px;padding:8px 14px;text-align:center;">
              <div style="font-size:10px;color:var(--muted2);">Bullish Factors</div>
              <div style="font-size:20px;font-weight:800;color:#00c875;">${bullish}</div>
            </div>
            <div style="background:rgba(255,71,87,.08);border:1px solid rgba(255,71,87,.2);border-radius:8px;padding:8px 14px;text-align:center;">
              <div style="font-size:10px;color:var(--muted2);">Bearish Factors</div>
              <div style="font-size:20px;font-weight:800;color:#ff4757;">${bearish}</div>
            </div>
          </div>
          <div style="background:rgba(255,255,255,.04);border:1px solid var(--border);border-radius:10px;padding:12px;">
            <div style="font-size:10px;font-weight:700;color:var(--muted2);margin-bottom:6px;text-transform:uppercase;letter-spacing:.06em;">Strategy Playbook</div>
            <div style="font-size:12px;color:var(--text);line-height:1.6;">${strat}</div>
          </div>`;
    }
}

// ── ROTATION TAB ─────────────────────────────────────────────────────────────
let rotationRendered=false;
function renderRotationTab() {
    if(rotationRendered) return;
    rotationRendered=true;
    renderBullishPanel(); renderAlerts(); renderRotationTable(); renderHeatmap();
    setTimeout(drawRRG,100);
}

function renderBullishPanel() {
    const el=document.getElementById('bullishSectorsGrid');
    if(!el||!SECTOR_DATA||!SECTOR_DATA.length){return;}
    const phcol={LEADING:'#00c875',IMPROVING:'#4da6ff',WEAKENING:'#f5c400',LAGGING:'#ff4757'};
    const bullish=SECTOR_DATA.filter(s=>s.phase==='LEADING'||s.phase==='IMPROVING')
        .sort((a,b)=>b.growth_momentum_score-a.growth_momentum_score);
    if(!bullish.length){
        el.innerHTML='<p style="color:var(--muted2);font-size:12px;grid-column:1/-1;">No bullish sectors detected.</p>';
        return;
    }
    el.innerHTML=bullish.map(s=>{
        const c=phcol[s.phase]||'#7d8590';
        const gmsCls=s.growth_momentum_score>0?'ret-pos':'ret-neg';
        return `<div class="bp-sector">
          <div class="bp-sector-top">
            <span class="bp-emoji">${s.emoji}</span>
            <div><div class="bp-name">${s.name}</div>
              <span class="bp-phase" style="color:${c};">${s.phase}</span></div>
            <div style="margin-left:auto;"><span class="ret ${gmsCls}" style="font-size:13px;">${s.growth_momentum_score>=0?'+':''}${s.growth_momentum_score.toFixed(1)}</span>
            <div style="font-size:9px;color:var(--muted2);">GMS</div></div>
          </div>
          <div class="bp-stats">
            <div><div class="bp-stat">1M Return</div><div class="bp-val ${s.ret_1m>=0?'ret-pos':'ret-neg'}">${s.ret_1m>=0?'+':''}${s.ret_1m.toFixed(1)}%</div></div>
            <div><div class="bp-stat">vs Nifty</div><div class="bp-val ${s.rel_1m>=0?'ret-pos':'ret-neg'}">${s.rel_1m>=0?'+':''}${s.rel_1m.toFixed(1)}%</div></div>
            <div><div class="bp-stat">RS-Ratio</div><div class="bp-val" style="color:${c};">${s.rs_ratio.toFixed(2)}</div></div>
            <div><div class="bp-stat">Nifty Wt</div><div class="bp-val" style="color:var(--muted2);">${s.weight>0?s.weight.toFixed(1)+'%':'ref'}</div></div>
          </div>
        </div>`;
    }).join('');
}

function renderAlerts() {
    const c=document.getElementById('alertsContainer');
    if(!ROTATION_ALERTS||ROTATION_ALERTS.length===0){
        c.innerHTML='<p style="color:var(--muted2);font-size:12px;padding:20px 0;">No significant rotation signals. Market in equilibrium.</p>';
        return;
    }
    const tc={'EXIT SIGNAL':'color:#ff4757','EARLY ENTRY':'color:#4da6ff',
              'CONFIRMED ENTRY':'color:#00c875','ROTATION RISK':'color:#f5c400',
              'ACTIVE LEADER':'color:#a855f7','ACCELERATION':'color:#ff7849'};
    c.innerHTML=ROTATION_ALERTS.map(a=>`<div class="alert-item">
      <span class="alert-badge ab-${a.severity}">${a.severity}</span>
      <div><div class="alert-type" style="${tc[a.type]||''}">${a.emoji} ${a.type} — ${a.sector}</div>
      <div class="alert-text">${a.message}</div></div></div>`).join('');
}

function retStr(v) {
    const c=v>0.5?'ret-pos':v<-0.5?'ret-neg':'ret-neu';
    return `<span class="ret ${c}">${v>=0?'+':''}${v.toFixed(1)}%</span>`;
}

function sparkSVG(data) {
    if(!data||data.length<2) return '';
    const w=80,h=24,n=data.length,step=w/(n-1);
    const pts=data.map((v,i)=>`${(i*step).toFixed(1)},${(h-(v/100)*h).toFixed(1)}`).join(' ');
    const lv=data[data.length-1];
    const col=lv>55?'#00c875':lv<45?'#ff4757':'#4da6ff';
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
      <polyline points="${pts}" fill="none" stroke="${col}" stroke-width="1.5" stroke-linejoin="round"/>
      <circle cx="${((n-1)*step).toFixed(1)}" cy="${(h-(lv/100)*h).toFixed(1)}" r="2.5" fill="${col}"/></svg>`;
}

function phArrow(hist) {
    if(!hist||hist.length<2) return '';
    const cols={LEADING:'#00c875',IMPROVING:'#4da6ff',WEAKENING:'#f5c400',LAGGING:'#ff4757'};
    const icons={LEADING:'▲',IMPROVING:'↗',WEAKENING:'↘',LAGGING:'▼'};
    return hist.map((ph,i)=>{
        const op=0.35+(i/hist.length)*0.65;
        return `<span style="color:${cols[ph]};opacity:${op};font-size:13px;font-weight:800;">${icons[ph]||'─'}</span>`;
    }).join(' ');
}

let rotSortCol=-1, rotSortDir=1;
function sortRotTable(col) {
    const tbl=document.getElementById('rotTbl');
    const ths=tbl.querySelectorAll('th');
    ths.forEach((th,i)=>{th.classList.remove('sort-asc','sort-desc');});
    if(rotSortCol===col){rotSortDir=-rotSortDir;}else{rotSortCol=col;rotSortDir=1;}
    ths[col].classList.add(rotSortDir===1?'sort-asc':'sort-desc');
    const data=[...SECTOR_DATA];
    const keys=['name','phase','growth_momentum_score','rs_ratio','rs_momentum','ret_1w','ret_1m','ret_3m','rel_1m','weight'];
    data.sort((a,b)=>{
        const va=keys[col]?a[keys[col]]:a.name;
        const vb=keys[col]?b[keys[col]]:b.name;
        if(typeof va==='string') return rotSortDir*va.localeCompare(vb);
        return rotSortDir*(va-vb);
    });
    renderRotationTableData(data);
}

function renderRotationTable() { renderRotationTableData(SECTOR_DATA); }

function renderRotationTableData(data) {
    const tb=document.getElementById('rotationTableBody');
    if(!data||!data.length){
        tb.innerHTML='<tr><td colspan="12" style="text-align:center;padding:30px;color:var(--muted2);">Sector data unavailable.</td></tr>';
        return;
    }
    const pi={LEADING:'🟢',IMPROVING:'🔵',WEAKENING:'🟡',LAGGING:'🔴'};
    const pc={LEADING:'#00c875',IMPROVING:'#4da6ff',WEAKENING:'#f5c400',LAGGING:'#ff4757'};
    tb.innerHTML=data.map(s=>{
        const rc=pc[s.phase]||'#5c7080';
        const rmc=s.rs_momentum>=100?'#00c875':'#ff4757';
        const wt=s.weight>0?`${s.weight.toFixed(1)}%`:'<span style="color:var(--muted2)">ref</span>';
        const gmsClass=s.growth_momentum_score>0?'gms-pos':s.growth_momentum_score<0?'gms-neg':'gms-neu';
        return `<tr>
          <td><b style="font-size:13px;">${s.emoji} ${s.name}</b><br><span style="font-size:10px;color:var(--muted2);">₹${s.close.toLocaleString('en-IN')}</span></td>
          <td><span class="phase-badge ph-${s.phase}">${pi[s.phase]||'⚪'} ${s.phase}</span></td>
          <td><span class="gms-chip ${gmsClass}">${s.growth_momentum_score>=0?'+':''}${s.growth_momentum_score.toFixed(1)}</span></td>
          <td class="mono" style="color:${rc};font-weight:700;">${s.rs_ratio.toFixed(2)}</td>
          <td class="mono" style="color:${rmc};font-weight:700;">${s.rs_momentum.toFixed(2)}</td>
          <td>${retStr(s.ret_1w)}</td><td>${retStr(s.ret_1m)}</td><td>${retStr(s.ret_3m)}</td>
          <td>${retStr(s.rel_1m)}</td>
          <td class="mono" style="color:var(--muted2);font-size:11px;">${wt}</td>
          <td>${sparkSVG(s.sparkline)}</td>
          <td style="white-space:nowrap;">${phArrow(s.phase_history)}</td>
        </tr>`;
    }).join('');
}

function rsColor(rs) {
    const d=rs-100;
    if(d>3)   return 'rgba(0,200,117,0.85)';
    if(d>1.5) return 'rgba(0,200,117,0.55)';
    if(d>0.5) return 'rgba(0,200,117,0.25)';
    if(d>-0.5)return 'rgba(92,112,128,0.2)';
    if(d>-1.5)return 'rgba(255,71,87,0.25)';
    if(d>-3)  return 'rgba(255,71,87,0.55)';
    return 'rgba(255,71,87,0.85)';
}
function rsTxtColor(rs){const d=rs-100;if(Math.abs(d)<0.5)return'var(--muted2)';return d>0?'#00c875':'#ff4757';}

function renderHeatmap() {
    const con=document.getElementById('heatmapGrid');
    if(!SECTOR_DATA||!SECTOR_DATA.length){con.innerHTML='<p style="color:var(--muted2);padding:20px;">No data.</p>';return;}
    const weeks=HEATMAP_WEEKS;
    const grid=document.createElement('div');
    grid.style.cssText=`display:grid;grid-template-columns:110px repeat(${weeks.length},1fr);gap:2px;min-width:${110+weeks.length*44}px;`;
    const corner=document.createElement('div');
    corner.style.cssText='padding:4px;font-size:9px;color:var(--muted2);text-align:right;';
    corner.innerText='Sector ↓ / Week →'; grid.appendChild(corner);
    weeks.forEach(w=>{
        const c=document.createElement('div');
        c.style.cssText='padding:3px 2px;font-size:9px;color:var(--muted2);text-align:center;font-weight:600;';
        c.innerText=w; grid.appendChild(c);
    });
    SECTOR_DATA.forEach(s=>{
        const lc=document.createElement('div');
        lc.style.cssText='padding:4px 6px;font-size:10px;font-weight:600;color:var(--text);text-align:right;display:flex;align-items:center;justify-content:flex-end;gap:4px;';
        lc.innerHTML=`<span>${s.emoji}</span><span>${s.name}</span>`; grid.appendChild(lc);
        (s.weekly_rs||[]).forEach(rs=>{
            const c=document.createElement('div');
            c.className='hm-cell'; c.style.background=rsColor(rs); c.style.color=rsTxtColor(rs);
            c.innerText=rs.toFixed(1); c.title=`RS-Ratio: ${rs.toFixed(3)}`; grid.appendChild(c);
        });
    });
    con.appendChild(grid);
}

function drawRRG() {
    const canvas=document.getElementById('rrgCanvas');
    if(!canvas) return;
    const tooltip=document.getElementById('rrg-tooltip');
    const rect=canvas.parentElement.getBoundingClientRect();
    const sz=Math.min(Math.floor(rect.width-40),540);
    canvas.width=sz; canvas.height=sz;
    const ctx=canvas.getContext('2d'),W=sz,H=sz,cx=W/2,cy=H/2,RANGE=8;
    ctx.fillStyle='#060b10'; ctx.fillRect(0,0,W,H);
    const quads=[
        {x:cx,y:0,w:cx,h:cy,col:'rgba(0,200,117,0.06)',lbl:'LEADING',lx:cx+14,ly:24,c:'#00c875'},
        {x:0,y:0,w:cx,h:cy,col:'rgba(77,166,255,0.06)',lbl:'IMPROVING',lx:10,ly:24,c:'#4da6ff'},
        {x:0,y:cy,w:cx,h:cy,col:'rgba(255,71,87,0.06)',lbl:'LAGGING',lx:10,ly:H-12,c:'#ff4757'},
        {x:cx,y:cy,w:cx,h:cy,col:'rgba(245,196,0,0.06)',lbl:'WEAKENING',lx:cx+14,ly:H-12,c:'#f5c400'},
    ];
    quads.forEach(q=>{
        ctx.fillStyle=q.col; ctx.fillRect(q.x,q.y,q.w,q.h);
        ctx.font='bold 10px Inter'; ctx.fillStyle=q.c+'80'; ctx.textAlign='left';
        ctx.fillText(q.lbl,q.lx,q.ly);
    });
    ctx.strokeStyle='rgba(255,255,255,0.12)'; ctx.lineWidth=1; ctx.setLineDash([4,6]);
    ctx.beginPath(); ctx.moveTo(cx,6); ctx.lineTo(cx,H-6); ctx.moveTo(6,cy); ctx.lineTo(W-6,cy); ctx.stroke();
    ctx.setLineDash([]);
    ctx.font='10px JetBrains Mono'; ctx.fillStyle='rgba(140,157,170,0.7)';
    ctx.textAlign='center';
    ctx.fillText('RS-Ratio →',W-58,cy-8);
    ctx.save(); ctx.translate(14,cy); ctx.rotate(-Math.PI/2); ctx.fillText('RS-Momentum →',0,0); ctx.restore();
    if(!SECTOR_DATA||!SECTOR_DATA.length){
        ctx.fillStyle='#5c7080'; ctx.font='13px Inter'; ctx.textAlign='center';
        ctx.fillText('No sector data available.',cx,cy); return;
    }
    const phcol={LEADING:'#00c875',IMPROVING:'#4da6ff',WEAKENING:'#f5c400',LAGGING:'#ff4757'};
    canvas._dots=[];
    SECTOR_DATA.forEach(s=>{
        const x=cx+((s.rs_ratio-100)/RANGE)*cx;
        const y=cy-((s.rs_momentum-100)/RANGE)*cy;
        const px=Math.max(20,Math.min(W-20,x)),py=Math.max(20,Math.min(H-20,y));
        const r=s.weight>0?Math.max(7,Math.min(22,6+s.weight*0.45)):6;
        const col=phcol[s.phase]||'#5c7080';
        if(s.weight>8){
            const grd=ctx.createRadialGradient(px,py,r*0.3,px,py,r*2.8);
            grd.addColorStop(0,col+'45'); grd.addColorStop(1,col+'00');
            ctx.fillStyle=grd; ctx.beginPath(); ctx.arc(px,py,r*2.8,0,Math.PI*2); ctx.fill();
        }
        ctx.fillStyle=col+'cc'; ctx.strokeStyle=col; ctx.lineWidth=1.5;
        ctx.beginPath(); ctx.arc(px,py,r,0,Math.PI*2); ctx.fill(); ctx.stroke();
        ctx.fillStyle='#e4edf5'; ctx.font='bold 9px Inter'; ctx.textAlign='center';
        ctx.fillText(s.name.split(' ')[0],px,py-r-4);
        canvas._dots.push({...s,px,py,r});
    });
    canvas.onmousemove=e=>{
        const cr=canvas.getBoundingClientRect();
        const sx=canvas.width/cr.width,sy=canvas.height/cr.height;
        const mx=(e.clientX-cr.left)*sx,my=(e.clientY-cr.top)*sy;
        let hit=null;
        for(const d of(canvas._dots||[])){if(Math.sqrt((mx-d.px)**2+(my-d.py)**2)<=d.r+10){hit=d;break;}}
        if(hit){
            const c=phcol[hit.phase]||'#5c7080';
            tooltip.style.display='block';
            tooltip.style.left=(e.clientX+18)+'px'; tooltip.style.top=(e.clientY-10)+'px';
            tooltip.innerHTML=`<div style="font-weight:800;font-size:13px;margin-bottom:6px;">${hit.emoji} ${hit.full}</div>
              <div style="color:${c};font-weight:800;margin-bottom:10px;font-size:12px;">${hit.phase}</div>
              <div style="display:grid;grid-template-columns:auto auto;gap:4px 16px;font-size:11px;">
                <span style="color:var(--muted2)">GMS</span><span style="font-family:monospace;font-weight:800;color:${hit.growth_momentum_score>=0?'#00c875':'#ff4757'};">${hit.growth_momentum_score>=0?'+':''}${hit.growth_momentum_score.toFixed(2)}</span>
                <span style="color:var(--muted2)">RS-Ratio</span><span style="font-family:monospace;">${hit.rs_ratio.toFixed(3)}</span>
                <span style="color:var(--muted2)">1M Return</span><span style="color:${hit.ret_1m>=0?'#00c875':'#ff4757'}">${hit.ret_1m>=0?'+':''}${hit.ret_1m.toFixed(2)}%</span>
              </div>`;
        } else { tooltip.style.display='none'; }
    };
    canvas.onmouseleave=()=>{ tooltip.style.display='none'; };
}

// ── HISTORICAL TAB ───────────────────────────────────────────────────────────
let historyRendered=false;
function renderHistoryTab() {
    if(historyRendered) return;
    historyRendered=true;
    renderPredictionChart();
    renderCoverageChart();
    renderPhaseTimeline();
    renderPatterns();
    renderPhaseReturns();
    renderLinkageInsights();
}

function renderPredictionChart() {
    const canvas=document.getElementById('predCanvas');
    if(!canvas||!PRED_DATA||!PRED_DATA.length) return;
    const W=canvas.offsetWidth||800, H=130;
    canvas.width=W; canvas.height=H;
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='#0a1017'; ctx.fillRect(0,0,W,H);
    const valid=PRED_DATA.filter(d=>d.actual!==null);
    if(!valid.length) return;
    const padL=30,padR=10,padT=10,padB=24;
    const maxV=100, minV=0;
    const toX=i=>(i/(valid.length-1||1))*(W-padL-padR)+padL;
    const toY=v=>padT+(1-(v-minV)/(maxV-minV))*(H-padT-padB);
    // Grid lines at 35, 60
    ctx.strokeStyle='rgba(255,255,255,0.05)'; ctx.lineWidth=1;
    [35,60].forEach(v=>{
        const y=toY(v);
        ctx.beginPath(); ctx.moveTo(padL,y); ctx.lineTo(W-padR,y); ctx.stroke();
        ctx.fillStyle='rgba(255,255,255,0.25)'; ctx.font='9px JetBrains Mono'; ctx.textAlign='right';
        ctx.fillText(v+'%',padL-2,y+3);
    });
    // Actual line
    ctx.beginPath(); ctx.strokeStyle='#00c875'; ctx.lineWidth=2;
    valid.forEach((d,i)=>{ if(i===0) ctx.moveTo(toX(i),toY(d.actual)); else ctx.lineTo(toX(i),toY(d.actual)); });
    ctx.stroke();
    // Predicted line (dashed)
    const hasPred=valid.some(d=>d.predicted!==null);
    if(hasPred) {
        ctx.beginPath(); ctx.strokeStyle='#4da6ff'; ctx.lineWidth=1.5; ctx.setLineDash([4,4]);
        let started=false;
        valid.forEach((d,i)=>{ if(d.predicted!==null){if(!started){ctx.moveTo(toX(i),toY(d.predicted));started=true;}else ctx.lineTo(toX(i),toY(d.predicted));}});
        ctx.stroke(); ctx.setLineDash([]);
    }
    // Correct/incorrect dots
    valid.forEach((d,i)=>{
        if(d.correct!==null) {
            ctx.beginPath();
            ctx.arc(toX(i),toY(d.actual),3,0,Math.PI*2);
            ctx.fillStyle=d.correct===1?'#00c875':'#ff4757';
            ctx.fill();
        }
    });
    // Date labels
    ctx.fillStyle='rgba(140,157,170,0.5)'; ctx.font='8px Inter'; ctx.textAlign='center';
    const step=Math.max(1,Math.floor(valid.length/6));
    valid.forEach((d,i)=>{
        if(i%step===0) ctx.fillText(d.date?d.date.substring(5):'',toX(i),H-6);
    });
}

function renderCoverageChart() {
    const el=document.getElementById('coverageChartWrap');
    if(!BWH_DATA||!BWH_DATA.length){
        el.innerHTML='<p style="color:var(--muted2);font-size:12px;padding:20px 0;">No historical coverage data yet. Run the dashboard daily to build history.</p>';
        return;
    }
    const maxCov=100, barH=70;
    let html=`<div style="display:flex;gap:2px;align-items:flex-end;height:${barH+28}px;padding:0 4px;">`;
    BWH_DATA.forEach(d=>{
        const h=Math.max(4,(d.bullish_coverage/maxCov)*barH);
        const col=d.bullish_coverage>60?'rgba(0,200,117,0.7)':d.bullish_coverage>35?'rgba(245,196,0,0.7)':'rgba(255,71,87,0.7)';
        const lbl=d.date?d.date.substring(5):'';
        html+=`<div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:3px;">
          <div title="${d.date}: ${d.bullish_coverage}% bullish coverage"
            style="width:100%;height:${h}px;background:${col};border-radius:3px 3px 0 0;min-height:4px;cursor:default;transition:opacity .2s;"
            onmouseover="this.style.opacity='.7'" onmouseout="this.style.opacity='1'"></div>
          <div style="font-size:8px;color:var(--muted2);transform:rotate(-40deg);white-space:nowrap;transform-origin:top left;margin-top:4px;">${lbl}</div>
        </div>`;
    });
    html+='</div>';
    const latest=BWH_DATA[BWH_DATA.length-1];
    if(latest){
        const col=latest.bullish_coverage>60?'#00c875':latest.bullish_coverage>35?'#f5c400':'#ff4757';
        html+=`<div style="margin-top:12px;font-size:12px;color:var(--muted2);">
          Latest: <strong style="color:${col};font-family:monospace;">${latest.bullish_coverage}%</strong> of Nifty50 market cap in bullish phases.
        </div>`;
    }
    el.innerHTML=html;
}

function renderPhaseTimeline() {
    const el=document.getElementById('timelineGrid');
    if(!HIST_DATA||!HIST_DATA.timeline||!Object.keys(HIST_DATA.timeline).length){
        el.innerHTML='<p style="color:var(--muted2);font-size:12px;padding:20px 0;">No timeline data yet. Builds up as you run the dashboard each day.</p>';
        if(SECTOR_DATA&&SECTOR_DATA.length) renderCurrentStateTimeline(el);
        return;
    }
    const dates=HIST_DATA.date_labels||[];
    el.style.gridTemplateColumns=`110px repeat(${dates.length},1fr)`;
    const hdr=document.createElement('div');
    hdr.style.cssText='padding:4px 6px;font-size:9px;color:var(--muted2);font-weight:600;';
    hdr.innerText='Sector'; el.appendChild(hdr);
    dates.forEach(d=>{
        const dc=document.createElement('div');
        dc.style.cssText='padding:4px 2px;font-size:8px;color:var(--muted2);text-align:center;font-weight:600;';
        dc.innerText=d.substring(5); el.appendChild(dc);
    });
    for(const [name,pts] of Object.entries(HIST_DATA.timeline)){
        const lc=document.createElement('div');
        lc.className='tl-label';
        lc.innerHTML=`<span>${name}</span>`;
        el.appendChild(lc);
        pts.forEach(pt=>{
            const c=document.createElement('div');
            const phClass='tl-'+(pt.phase||'NA').replace('/','');
            c.className='tl-cell '+phClass;
            const shortPh={LEADING:'L',IMPROVING:'I',WEAKENING:'W',LAGGING:'Lg','N/A':'—'}[pt.phase]||'?';
            c.innerText=shortPh;
            c.title=`${pt.date}: ${pt.phase} | GMS: ${pt.gms>=0?'+':''}${pt.gms} | 1M: ${pt.ret_1m>=0?'+':''}${pt.ret_1m}%`;
            el.appendChild(c);
        });
    }
}

function renderCurrentStateTimeline(el){
    const phcol={LEADING:'#00c875',IMPROVING:'#4da6ff',WEAKENING:'#f5c400',LAGGING:'#ff4757'};
    const wrap=document.createElement('div');
    wrap.style.cssText='display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;';
    SECTOR_DATA.forEach(s=>{
        const c=phcol[s.phase]||'#5c7080';
        wrap.innerHTML+=`<div style="background:rgba(255,255,255,.03);border:1px solid ${c}30;border-radius:8px;padding:8px 12px;font-size:11px;">
          <span>${s.emoji} ${s.name}</span>
          <span class="phase-badge ph-${s.phase}" style="margin-left:6px;">${s.phase}</span>
        </div>`;
    });
    el.appendChild(wrap);
}

function renderPatterns() {
    const el=document.getElementById('patternsContainer');
    if(!HIST_DATA||!HIST_DATA.patterns||!HIST_DATA.patterns.length){
        el.innerHTML=`<p style="color:var(--muted2);font-size:12px;padding:10px 0;">No clear patterns detected yet. Builds up over multiple weeks of daily runs.</p>`;
        return;
    }
    el.innerHTML=HIST_DATA.patterns.map(p=>`<div class="pattern-item">${p}</div>`).join('');
}

function renderPhaseReturns() {
    const el=document.getElementById('phaseReturnsGrid');
    const phcol={LEADING:'#00c875',IMPROVING:'#4da6ff',WEAKENING:'#f5c400',LAGGING:'#ff4757'};
    if(!HIST_DATA||!HIST_DATA.phase_returns||!Object.keys(HIST_DATA.phase_returns).length){
        const desc={LEADING:'Outperforming, high conviction',IMPROVING:'Recovering, accumulation',WEAKENING:'Fading, partial exit',LAGGING:'Underperforming, avoid'};
        el.innerHTML=['LEADING','IMPROVING','WEAKENING','LAGGING'].map(ph=>`
          <div class="ph-ret-card">
            <div class="ph-ret-phase" style="color:${phcol[ph]};">${ph}</div>
            <div class="ph-ret-val" style="color:var(--muted2);">—</div>
            <div class="ph-ret-count">${desc[ph]}</div>
          </div>`).join('');
        return;
    }
    el.innerHTML=['LEADING','IMPROVING','WEAKENING','LAGGING'].map(ph=>{
        const d=HIST_DATA.phase_returns[ph];
        if(!d) return '';
        const c=phcol[ph]; const vc=d.mean>=0?'#00c875':'#ff4757';
        return `<div class="ph-ret-card">
          <div class="ph-ret-phase" style="color:${c};">${ph}</div>
          <div class="ph-ret-val" style="color:${vc};">${d.mean>=0?'+':''}${d.mean.toFixed(1)}%</div>
          <div class="ph-ret-count">${d.count} observations</div>
        </div>`;
    }).join('');
}

function renderLinkageInsights() {
    const el=document.getElementById('linkageInsights');
    const bCov=BULLISH_COVERAGE;
    const leaders=SECTOR_DATA?SECTOR_DATA.filter(s=>s.phase==='LEADING'):[];
    const improvers=SECTOR_DATA?SECTOR_DATA.filter(s=>s.phase==='IMPROVING'):[];
    const laggers=SECTOR_DATA?SECTOR_DATA.filter(s=>s.phase==='LAGGING'):[];
    const heavyLeaders=leaders.filter(s=>s.weight>8);
    const finIT=SECTOR_DATA?SECTOR_DATA.filter(s=>(s.name==='Fin. Services'||s.name==='IT')&&s.phase==='LEADING').length:0;
    let insights=[];
    if(bCov>70) insights.push({icon:'🚀',text:`<strong style="color:#00c875">High Conviction Bull:</strong> ${bCov.toFixed(1)}% of Nifty50 market cap in LEADING/IMPROVING. Sustained uptrend historically correlated. All-in swing longs supported.`,type:'green'});
    else if(bCov>50) insights.push({icon:'📈',text:`<strong style="color:#00c875">Moderate Bull:</strong> ${bCov.toFixed(1)}% bullish coverage. Selective stock picking in leading sectors optimal.`,type:'green'});
    else if(bCov>35) insights.push({icon:'↔️',text:`<strong style="color:var(--muted2)">Sideways/Mixed:</strong> ${bCov.toFixed(1)}% coverage. Sector rotation without clear directional bias. Mean-reversion trades preferred.`,type:'neutral'});
    else insights.push({icon:'⚠️',text:`<strong style="color:#ff4757">Broad Weakness:</strong> Only ${bCov.toFixed(1)}% bullish. Defensive positioning. Reduce swing longs, increase cash.`,type:'red'});
    if(finIT===2) insights.push({icon:'🏦',text:`<strong style="color:#00c875">Fin + IT Both LEADING:</strong> These sectors = ~46% of Nifty50. Historically signals strong directional momentum. High-conviction bullish signal.`,type:'green'});
    if(heavyLeaders.length>0){
        const names=heavyLeaders.map(s=>`${s.emoji} ${s.name} (${s.weight.toFixed(1)}%)`).join(', ');
        insights.push({icon:'⚡',text:`<strong style="color:#00c875">High-Weight Leaders:</strong> ${names} — Driving index. Institutional money actively deployed.`,type:'green'});
    }
    if(improvers.length>=3){
        const names=improvers.slice(0,3).map(s=>`${s.emoji}${s.name}`).join(', ');
        insights.push({icon:'🔵',text:`<strong style="color:#4da6ff">Smart Money Accumulation:</strong> ${improvers.length} sectors IMPROVING (${names}...). Early institutional buying. Best swing setup: IMPROVING→LEADING transition.`,type:'blue'});
    }
    if(laggers.length>=5) insights.push({icon:'🔴',text:`<strong style="color:#ff4757">Broad Distribution:</strong> ${laggers.length} sectors LAGGING. Breadth deterioration often precedes index corrections. Tighten stops.`,type:'red'});
    const strategy=leaders.length>=3&&bCov>55?'BUY BREAKOUTS in LEADING sectors. Add on EMA20 pullbacks. Trail stops via sector RS.':
        improvers.length>=3?'ACCUMULATE in IMPROVING sectors. Wait for LEADING confirmation. R/R favorable.':
        laggers.length>=5?'CASH IS KING. No new longs. Short-duration mean-reversion only.':
        'SELECTIVE STOCK PICKING. Avoid index bets. Stick to LEADING sector stocks with strong RS.';
    insights.push({icon:'📋',text:`<strong style="color:#f5c400">Swing Trader Recommendation:</strong> ${strategy}`,type:'yellow'});
    const typeCol={green:'rgba(0,200,117,.06)',blue:'rgba(77,166,255,.06)',red:'rgba(255,71,87,.06)',neutral:'rgba(92,112,128,.06)',yellow:'rgba(245,196,0,.06)'};
    const borderCol={green:'rgba(0,200,117,.2)',blue:'rgba(77,166,255,.2)',red:'rgba(255,71,87,.2)',neutral:'rgba(92,112,128,.2)',yellow:'rgba(245,196,0,.2)'};
    el.innerHTML=insights.map(i=>`
      <div style="display:flex;gap:12px;padding:14px;margin-bottom:10px;border-radius:10px;background:${typeCol[i.type]||typeCol.neutral};border:1px solid ${borderCol[i.type]||borderCol.neutral};">
        <span style="font-size:18px;flex-shrink:0;">${i.icon}</span>
        <div style="font-size:12px;line-height:1.7;color:var(--muted2);">${i.text}</div>
      </div>`).join('');
}

// ── FII/DII CHART ─────────────────────────────────────────────────────────────
function renderFIIDIIChart() {
    const canvas=document.getElementById('fiidiiCanvas');
    if(!canvas||!FII_CHART_DATA||!FII_CHART_DATA.length) return;
    const W=canvas.offsetWidth||900,H=150;
    canvas.width=W; canvas.height=H;
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='#0a1017'; ctx.fillRect(0,0,W,H);
    const vals=[...FII_CHART_DATA.map(d=>d.fii),...FII_CHART_DATA.map(d=>d.dii)];
    const maxV=Math.max(1,...vals.map(Math.abs));
    const padL=50,padR=10,padT=10,padB=20;
    const n=FII_CHART_DATA.length;
    const toX=i=>(i/(n-1||1))*(W-padL-padR)+padL;
    const toY=v=>padT+(0.5-(v/(maxV*2)))*(H-padT-padB);
    const zero=toY(0);
    ctx.strokeStyle='rgba(255,255,255,0.08)'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(padL,zero); ctx.lineTo(W-padR,zero); ctx.stroke();
    const barW=Math.max(2,Math.floor((W-padL-padR)/n)-1);
    FII_CHART_DATA.forEach((d,i)=>{
        const x=toX(i);
        // FII bars
        const fy=toY(d.fii); const fh=Math.abs(fy-zero);
        ctx.fillStyle=d.fii>=0?'rgba(77,166,255,0.7)':'rgba(255,71,87,0.7)';
        ctx.fillRect(x-barW/2,Math.min(fy,zero),barW/2,Math.max(1,fh));
        // DII bars
        const dy=toY(d.dii); const dh=Math.abs(dy-zero);
        ctx.fillStyle=d.dii>=0?'rgba(0,200,117,0.7)':'rgba(255,71,87,0.5)';
        ctx.fillRect(x,Math.min(dy,zero),barW/2,Math.max(1,dh));
    });
    // Y-axis labels
    ctx.fillStyle='rgba(140,157,170,0.6)'; ctx.font='9px JetBrains Mono'; ctx.textAlign='right';
    [maxV,-maxV,0].forEach(v=>{
        ctx.fillText((v>=0?'+':'')+Math.round(v),padL-2,toY(v)+3);
    });
}

// ── TRADE SETUPS TAB (Sortable Table) ─────────────────────────────────────────
let setupsRendered=false;
let filteredPicks=[...ALL_PICKS];
let setupSortCol=4, setupSortDir=1; // default: Omni Rank asc
let activePhaseFilter='ALL', activeSignalFilter='ALL', searchQuery='';

function renderSetupsTab() {
    if(setupsRendered) return;
    setupsRendered=true;
    applySetupsFilters();
}

function filterSetups(type, val) {
    if(type==='phase'){
        activePhaseFilter=val;
        ['fPhaseAll','fPhaseLead','fPhaseImpr'].forEach(id=>document.getElementById(id).classList.remove('active'));
        const map={ALL:'fPhaseAll',LEADING:'fPhaseLead',IMPROVING:'fPhaseImpr'};
        if(map[val]) document.getElementById(map[val]).classList.add('active');
    } else if(type==='signal'){
        activeSignalFilter=val;
        ['fSigAll','fSigBuy','fSigWL'].forEach(id=>document.getElementById(id).classList.remove('active','active-green'));
        const map={ALL:'fSigAll',BUY:'fSigBuy',WL:'fSigWL'};
        if(map[val]){
            const el=document.getElementById(map[val]);
            el.classList.add(val==='ALL'?'active-green':'active');
        }
    } else if(type==='search'){
        searchQuery=val.toLowerCase();
    }
    applySetupsFilters();
}

function applySetupsFilters() {
    filteredPicks=ALL_PICKS.filter(p=>{
        if(activePhaseFilter!=='ALL' && p.sector_phase!==activePhaseFilter) return false;
        if(activeSignalFilter==='BUY' && !p.buy_signal) return false;
        if(activeSignalFilter==='WL' && !p.in_watchlist) return false;
        if(searchQuery && !p.sym.toLowerCase().includes(searchQuery) && !p.name.toLowerCase().includes(searchQuery)) return false;
        return true;
    });
    renderSetupsTable();
}

function sortSetups(col) {
    const tbl=document.getElementById('setupsTbl');
    const ths=tbl.querySelectorAll('th');
    ths.forEach(th=>th.classList.remove('sort-asc','sort-desc'));
    if(setupSortCol===col){setupSortDir=-setupSortDir;}else{setupSortCol=col;setupSortDir=1;}
    ths[col].classList.add(setupSortDir===1?'sort-asc':'sort-desc');
    renderSetupsTable();
}

function renderSetupsTable() {
    const tb=document.getElementById('setupsTableBody');
    const countBar=document.getElementById('setupsCountBar');
    if(!filteredPicks||!filteredPicks.length){
        tb.innerHTML='<tr><td colspan="12" style="text-align:center;padding:40px;color:var(--muted2);">No stocks match current filters.</td></tr>';
        if(countBar) countBar.innerHTML='';
        return;
    }
    const cols=['rank','sym','name','sector','sector_phase','omni_rank','mom_score','qual_score','buy_score','buy_signal','in_watchlist'];
    const sorted=[...filteredPicks].sort((a,b)=>{
        let va=cols[setupSortCol]?a[cols[setupSortCol]]:a.rank;
        let vb=cols[setupSortCol]?b[cols[setupSortCol]]:b.rank;
        // For Omni Rank: 0 means no rank, push to end
        if(setupSortCol===5){
            if(va===0&&vb===0) return 0;
            if(va===0) return 1;
            if(vb===0) return -1;
        }
        if(typeof va==='string') return setupSortDir*va.localeCompare(vb);
        return setupSortDir*(va-vb);
    });
    const phcol={LEADING:'#00c875',IMPROVING:'#4da6ff'};
    tb.innerHTML=sorted.map((p,i)=>{
        const pc=phcol[p.sector_phase]||'#7d8590';
        const omniDisplay=p.omni_rank>0?`<span class="omni-rank" style="color:${p.omni_rank<=50?'#00c875':p.omni_rank<=150?'#f5c400':'var(--muted2)'};">#${p.omni_rank}</span>`:'<span style="color:var(--muted2);">—</span>';
        const momCol=p.mom_score>=6?'#00c875':p.mom_score>=4?'#f5c400':'#ff4757';
        const qualCol=p.qual_score>=7?'#00c875':p.qual_score>=5?'#f5c400':'#ff4757';
        const buyCol=p.buy_score>=8?'#00c875':p.buy_score>=6?'#f5c400':'var(--muted2)';
        const tlLink=`https://trendlyne.com/equity/${p.sym}/${p.sym}/`;
        return `<tr onclick="window.open('${tlLink}','_blank')" title="Click to open Trendlyne">
          <td class="mono" style="color:var(--muted2);">${i+1}</td>
          <td><div class="sym-cell">${p.sym}</div></td>
          <td><div class="name-cell">${p.name}</div></td>
          <td style="font-size:11px;color:var(--muted2);">${p.sector}</td>
          <td><span class="phase-badge ph-${p.sector_phase}">${p.sector_phase}</span></td>
          <td>${omniDisplay}</td>
          <td class="mono" style="font-weight:700;color:${momCol};">${p.mom_score.toFixed(1)}</td>
          <td class="mono" style="font-weight:700;color:${qualCol};">${p.qual_score.toFixed(1)}</td>
          <td class="mono" style="font-weight:700;color:${buyCol};">${p.buy_score>0?p.buy_score+'/10':'—'}</td>
          <td>${p.buy_signal?'<span class="sc-buy-badge">🟢 BUY</span>':'<span style="color:var(--muted2);font-size:11px;">—</span>'}</td>
          <td>${p.in_watchlist?'<span class="sc-wl-badge">📋 WL</span>':'<span style="color:var(--muted2);font-size:11px;">—</span>'}</td>
          <td><span style="font-size:10px;color:var(--blue);">↗ TL</span></td>
        </tr>`;
    }).join('');
    if(countBar){
        const buys=filteredPicks.filter(p=>p.buy_signal).length;
        const wls=filteredPicks.filter(p=>p.in_watchlist).length;
        countBar.innerHTML=`<span>Showing <strong>${sorted.length}</strong> stocks</span>
          <span>· <strong style="color:#00c875;">${buys}</strong> BUY signals</span>
          <span>· <strong style="color:#a855f7;">${wls}</strong> Watchlist</span>
          <span style="margin-left:auto;font-size:10px;color:var(--muted2);">Click column headers to sort · Click row to open Trendlyne</span>`;
    }
}

// ── INIT ──────────────────────────────────────────────────────────────────────
calculateScore();
renderFIIDIIChart();
window.addEventListener('resize',()=>{
    if(document.getElementById('tab-rotation').classList.contains('active')){
        rotationRendered=false; renderRotationTab();
    }
    renderFIIDIIChart();
    if(document.getElementById('tab-history').classList.contains('active')){
        renderPredictionChart();
    }
});
</script></body></html>
"""

# ─── FINAL WRITE ──────────────────────────────────────────────────────────────
html_output = HTML + HTML_JS
os.makedirs(os.path.dirname(SENTIMENT_HTML), exist_ok=True)
with open(SENTIMENT_HTML, 'w', encoding='utf-8') as f:
    f.write(html_output)

print("\n" + "="*60)
print(f"  ✅ Market Command Center v5.0 generated!")
print(f"  Composite      : {regime} ({composite_score:+.1f})")
print(f"  Macro Regime   : {macro_regime} ({macro_regime_score:+})")
print(f"  Intraday Bias  : {intraday_bias_label} ({intraday_bias_score:+.1f})")
print(f"  Indicators     : {len(indicators)} across {len(categories)} categories")
print(f"  Sectors        : {len(sector_results)} NSE sector indices")
print(f"  Bullish Cover  : {bullish_coverage:.1f}% of Nifty50 in positive phase")
print(f"  Trade Setups   : {len(all_picks)} stocks in sortable table")
print(f"  BUY Signals    : {_n_buys}")
print(f"  FII 30D        : ₹{fii_30d_net:+,.0f} Cr | DII: ₹{dii_30d_net:+,.0f} Cr")
print(f"  Pred Accuracy  : {pred_accuracy:.1f}% ({pred_correct}/{pred_total} days)")
print(f"  Next Day Pred  : {next_day_predicted:.1f}% bullish coverage")
print(f"  Output         : {SENTIMENT_HTML}")
print("="*60)
webbrowser.open(SENTIMENT_HTML)
