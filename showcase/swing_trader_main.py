"""
Swing Trade Desk — Professional Swing Trading Framework
=======================================================
Strictly LONG ONLY | 1% Trailing Stop Loss | Rs.10 Lakh Capital Base
Indicators: DEMA(7)/TEMA(63), EMA(50/200), RSI, ADX, ATR%,
            Volume Surge, ATS Surge, ROC(5/10/21), 52W High, 200d Median
"""

import os, sys
import pandas as pd
import numpy as np
from datetime import datetime
import webbrowser
import socket
import subprocess

def is_server_running(port=5000):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

def ensure_server_running():
    if not is_server_running():
        print("  Starting local paper trading server in background...")
        server_script = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'paper_server.py'))
        
        # Determine the correct python executable to use (from virtual environment if active)
        python_exe = sys.executable
        if python_exe.lower().endswith('pythonw.exe'):
            python_exe = python_exe.replace('pythonw.exe', 'python.exe')
            
        CREATE_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)
        DETACHED_PROCESS = 0x00000008
        
        log_path = os.path.join(os.path.dirname(__file__), '..', 'server_log.txt')
        log_file = open(log_path, 'a')
        
        subprocess.Popen(
            [python_exe, server_script],
            creationflags=CREATE_NO_WINDOW | DETACHED_PROCESS,
            stdout=log_file,
            stderr=log_file,
            stdin=subprocess.DEVNULL,
            close_fds=True,
            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
        )
        
        import time
        time.sleep(2.0)

ensure_server_running()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT_DIR)

# ─── Config ──────────────────────────────────────────────────────────────────
CAPITAL           = 1_000_000   # Rs.10 Lakhs
MAX_RISK_TRADE    = CAPITAL * 0.01   # Rs.10,000 (1%)
MAX_CAPITAL_TRADE = CAPITAL * 0.20   # Rs.2,00,000 (20%)
TSL_PCT           = 0.01             # 1% Trailing Stop Loss

OUTPUT_PATH  = os.path.join(ROOT_DIR, 'outputs', 'reports', 'Swing_Trade_Desk.html')
TRACKER_PATH = os.path.join(ROOT_DIR, 'inputs', 'PPVP Stock Trackers.csv')
RAW_PATH     = os.path.join(ROOT_DIR, 'database', 'raw_sources', 'Raw_Master_Data.csv')

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# ─── Inline Indicators ───────────────────────────────────────────────────────
def _ema(s, n):   return s.ewm(span=n, adjust=False).mean()
def i_dema(s, n): e1 = _ema(s,n); return 2*e1 - _ema(e1,n)
def i_tema(s, n): e1=_ema(s,n);e2=_ema(e1,n); return 3*e1-3*e2+_ema(e2,n)

def i_rsi(s, n=14):
    d=s.diff(); g=d.clip(lower=0); l=-d.clip(upper=0)
    ag=g.ewm(com=n-1,adjust=False).mean()
    al=l.ewm(com=n-1,adjust=False).mean()
    return 100 - 100/(1+ag/al.replace(0,1e-9))

def i_adx(h,l,c,n=14):
    tr=pd.concat([(h-l),(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    rdp=h.diff(); rdm=-l.diff()
    pdm=rdp.where((rdp>rdm)&(rdp>0),0.0)
    ndm=rdm.where((rdm>rdp)&(rdm>0),0.0)
    atr=tr.ewm(span=n,adjust=False).mean()
    pdi=100*pdm.ewm(span=n,adjust=False).mean()/atr
    ndi=100*ndm.ewm(span=n,adjust=False).mean()/atr
    dx=100*(pdi-ndi).abs()/(pdi+ndi).replace(0,1e-9)
    return dx.ewm(span=n,adjust=False).mean()

def i_atr_pct(h,l,c,n=14):
    tr=pd.concat([(h-l),(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    return tr.ewm(span=n,adjust=False).mean()/c*100

def i_vol_surge(v,n=20): return v/v.rolling(n,min_periods=1).mean().replace(0,1)
def i_roc(s,n): return (s-s.shift(n))/s.shift(n).replace(0,1e-9)*100

# Try loading project indicator library
try:
    from core.indicators import calc_dema,calc_tema,calc_rsi,calc_adx,calc_atr_pct,calc_vol_surge
    i_dema=calc_dema; i_tema=calc_tema; i_rsi=calc_rsi
    i_adx=calc_adx;   i_atr_pct=calc_atr_pct; i_vol_surge=calc_vol_surge
    print("  Loaded project indicator library.")
except ImportError:
    print("  Using built-in indicator library.")

# ─── Load Portfolio ───────────────────────────────────────────────────────────
print("Loading PPVP Stock Tracker...")
try:
    tracker = pd.read_csv(TRACKER_PATH, encoding='utf-8-sig')
except Exception:
    tracker = pd.read_csv(TRACKER_PATH)

# Normalize column names from various sheet formats
if 'Stock Code' not in tracker.columns and 'Symbol' in tracker.columns:
    tracker['Stock Code'] = tracker['Symbol']
if 'Account Info' not in tracker.columns and 'AC Info' in tracker.columns:
    tracker['Account Info'] = tracker['AC Info']
if 'Current Qty' not in tracker.columns and 'Quantity' in tracker.columns:
    tracker['Current Qty'] = tracker['Quantity']
if 'Buy Price' not in tracker.columns and 'Average Cost Price' in tracker.columns:
    tracker['Buy Price'] = tracker['Average Cost Price']
if 'Recom Price' not in tracker.columns and 'Average Cost Price' in tracker.columns:
    tracker['Recom Price'] = tracker['Average Cost Price']
if 'Invested Amount' not in tracker.columns and 'Current Investment' in tracker.columns:
    tracker['Invested Amount'] = tracker['Current Investment']
if 'Asset Class' not in tracker.columns:
    if 'Unnamed: 5' in tracker.columns:
        tracker['Asset Class'] = tracker['Unnamed: 5']
    elif len(tracker.columns) > 5 and 'Unnamed' in tracker.columns[5]:
        tracker['Asset Class'] = tracker.iloc[:, 5]
    else:
        tracker['Asset Class'] = 'Equity'

num_cols = ['Recom Price','Planned Qty','Current Qty','Balance Qty','Buy Price',
            'Current Price','% Change','Planned Amount','Invested Amount',
            'Realized Profit/Loss','Unrealized Profit/Loss','Balance Amount']
for c in num_cols:
    if c not in tracker.columns:
        tracker[c] = 0.0
    tracker[c] = pd.to_numeric(tracker[c], errors='coerce').fillna(0)

if 'Status' not in tracker.columns:
    tracker['Status'] = ''

# Normalise sector column name — Google Sheets exports as 'SECTOR' (uppercase)
if 'SECTOR' in tracker.columns and 'Sector' not in tracker.columns:
    tracker = tracker.rename(columns={'SECTOR': 'Sector'})
if 'Sector' not in tracker.columns:
    tracker['Sector'] = 'Unknown'

tracker['NSE_Symbol'] = tracker['Stock Code'].astype(str).str.split(':').str[-1].str.strip()
tracker = tracker[tracker['NSE_Symbol'].notna() & (tracker['NSE_Symbol'] != '') & (tracker['NSE_Symbol'] != 'nan')]
# ── Filter: Remove all BSE/Numeric Symbols ───────────────────────────────────
# tracker = tracker[~tracker['NSE_Symbol'].str.match(r'^\\d+$')]  # Allow BSE symbols
# ── Filter: Equity asset class ONLY ──────────────────────────────────────────
tracker = tracker[tracker['Asset Class'].astype(str).str.strip().str.lower() == 'equity']
print(f"  Equity-only filter: {len(tracker)} rows retained.")

portfolio = tracker.groupby('NSE_Symbol', as_index=False).agg(
    Stock_Name  = ('Stock Name',       'first'),
    Sector      = ('Sector',           'first'),
    Asset_Class = ('Asset Class',      'first'),

    Accounts    = ('Account Info',     lambda x: '/'.join(sorted(x.dropna().unique()))),
    Advisory    = ('Advisdory',        lambda x: '/'.join(sorted(x.dropna().unique()))),
    Recom_Price = ('Recom Price',      lambda x: round(x[x>0].mean(),2) if (x>0).any() else 0),
    Current_Qty = ('Current Qty',      'sum'),
    Planned_Qty = ('Planned Qty',      'sum'),
    Planned_Amt = ('Planned Amount',   'sum'),
    Invested_Amt= ('Invested Amount',  'sum'),
    Status      = ('Status',           lambda x: '/'.join(sorted(x.dropna().unique())))
)
portfolio['Balance_Qty'] = portfolio['Planned_Qty'] - portfolio['Current_Qty']
portfolio['Balance_Amt'] = portfolio['Planned_Amt'] - portfolio['Invested_Amt']
print(f"  {len(portfolio)} unique symbols in portfolio.")

# ─── Load Historical Price Data ───────────────────────────────────────────────
print("Loading Raw_Master_Data...")
raw = pd.read_csv(RAW_PATH, parse_dates=['DATE1'])
raw = raw.sort_values(['SYMBOL','DATE1'])
available_syms = set(raw['SYMBOL'].unique())
print(f"  {len(available_syms)} symbols in raw data.")

# ─── Load F&O Data ────────────────────────────────────────────────────────────
FNO_PATH = os.path.join(ROOT_DIR, 'database', 'raw_sources', 'FnO_Latest.csv')
fno_data = {}
try:
    fno_df = pd.read_csv(FNO_PATH)
    for _, r in fno_df.iterrows():
        try:
            pcr = float(r['FnO PCR OI Put to call open interest ratio'])
            oi_chg = float(r['FnO Total Open Interest change %'])
            fno_data[str(r['SYMBOL']).strip()] = {'pcr': pcr, 'oi_chg': oi_chg}
        except: pass
    print(f"  Loaded F&O data for {len(fno_data)} symbols.")
except Exception as e:
    print(f"  Error loading F&O data: {e}")

# ─── Advisory Weights → Per-Trade Capital Caps ───────────────────────────────
ADVISORY_WEIGHTS = {
    'Avek PMS':    0.45,
    'Avek Equity': 0.13,
    'Quant':       0.13,
    'Stockify':    0.13,
    'Unipro':      0.13,
    'Personal':    0.13,
}
def get_advisory_cap(advisory_str):
    """Max capital per trade based on advisory allocation weight."""
    max_w = 0.13
    for adv, wt in ADVISORY_WEIGHTS.items():
        if adv in str(advisory_str):
            max_w = max(max_w, wt)
    # Avek PMS (45%) → Rs.2L cap (overall 20% ceiling)
    # Others (13%)   → Rs.1.3L cap
    return min(CAPITAL * max_w, MAX_CAPITAL_TRADE)

# ─── Fetch Live Prices via yfinance ──────────────────────────────────────────
live_prices = {}
print("Fetching live prices from Yahoo Finance...")
try:
    import yfinance as yf
    batch_syms = [f"{s}.BO" if str(s).isdigit() else f"{s}.NS" for s in portfolio['NSE_Symbol'].tolist()]
    raw_yf = yf.download(batch_syms, period='5d', progress=False, auto_adjust=True)
    if not raw_yf.empty:
        close_df = raw_yf['Close'] if 'Close' in raw_yf.columns else raw_yf
        if isinstance(close_df, pd.Series):
            sym = batch_syms[0].replace('.NS','').replace('.BO','')
            val = close_df.dropna()
            if not val.empty: live_prices[sym] = float(val.iloc[-1])
        else:
            for col in close_df.columns:
                sym = str(col).replace('.NS','').replace('.BO','')
                val = close_df[col].dropna()
                if not val.empty: live_prices[sym] = float(val.iloc[-1])
    print(f"  Live prices for {len(live_prices)} stocks.")
except Exception as e:
    print(f"  yfinance error: {e}. Using local data only.")

# ─── Market Regime Bonus (live Nifty 50) ─────────────────────────────────────
market_bonus = 0
market_regime_label = 'UNKNOWN (0 pts)'
nifty_df = None
try:
    import yfinance as _yf
    nifty_df = _yf.download('^NSEI', period='120d', progress=False, auto_adjust=True)
    if len(nifty_df) >= 50:
        nc = nifty_df['Close'].squeeze().dropna()
        if len(nc) > 0:
            curr_n  = float(nc.iloc[-1])
            ma50_n  = float(nc.rolling(50).mean().iloc[-1])
            ma200_n = float(nc.rolling(200, min_periods=50).mean().iloc[-1])
            if curr_n > ma50_n:
                market_bonus = 3;  market_regime_label = 'BULLISH (+3 pts)'
            elif curr_n >= ma200_n:
                market_bonus = 0;  market_regime_label = 'SIDEWAYS (0 pts)'
            else:
                market_bonus = -3; market_regime_label = 'BEARISH (-3 pts)'
except Exception as _e:
    pass
print(f"  Market Regime: {market_regime_label}")

# ─── Load Paper Portfolio ─────────────────────────────────────────────────────
import os
paper_positions = {}
pp_path = os.path.join(ROOT_DIR, 'database', 'user_ledgers', 'paper_portfolio.csv')
if os.path.exists(pp_path):
    try:
        import pandas as pd
        pp_df = pd.read_csv(pp_path)
        for _, r in pp_df.iterrows():
            sym = r['Symbol']
            act = r['Action']
            try: px_trade = float(r['Price'])
            except: px_trade = 0.0
            try: qty_trade = float(r['Quantity'])
            except: qty_trade = 0.0
            
            if sym not in paper_positions:
                paper_positions[sym] = {'qty': 0.0, 'cost': 0.0, 'realized': 0.0}
            
            pos = paper_positions[sym]
            if act == 'Buy':
                if pos['qty'] >= 0:
                    pos['cost'] += px_trade * qty_trade
                    pos['qty'] += qty_trade
                else:
                    avg_cost = pos['cost'] / abs(pos['qty']) if pos['qty'] != 0 else 0
                    pos['realized'] += (avg_cost - px_trade) * qty_trade
                    pos['qty'] += qty_trade
                    pos['cost'] = abs(pos['qty']) * avg_cost if pos['qty'] < 0 else 0
            elif act == 'Sell':
                if pos['qty'] > 0:
                    avg_cost = pos['cost'] / pos['qty'] if pos['qty'] != 0 else 0
                    pos['realized'] += (px_trade - avg_cost) * qty_trade
                    pos['qty'] -= qty_trade
                    pos['cost'] = pos['qty'] * avg_cost if pos['qty'] > 0 else 0
                else:
                    pos['cost'] += px_trade * qty_trade
                    pos['qty'] -= qty_trade
    except Exception as e:
        print(f"Error loading paper portfolio: {e}")

# ─── Compute Indicators & Score Each Stock ────────────────────────────────────
print("Scoring stocks...")
results = []

def safe_float(x, default=0.0):
    try: return float(x)
    except: return default

for _, row in portfolio.iterrows():
    sym = row['NSE_Symbol']
    recom_price = safe_float(row['Recom_Price'])

    base = dict(
        Symbol=sym, Stock_Name=str(row['Stock_Name'])[:28],
        Account=row['Accounts'], Advisory=row['Advisory'],
        Sector=str(row['Sector']), Status=row['Status'],
        Recom_P=recom_price,
        Balance_Qty=int(row['Balance_Qty']),
        Balance_Amt=round(row['Balance_Amt']),
        Total_Score=-99, VERDICT='NO DATA',
    )

    if sym not in available_syms:
        px = live_prices.get(sym, 0)
        base.update(Current_P=round(px,2),
                    Vs_Recom=round((px/recom_price-1)*100,1) if recom_price>0 and px>0 else 0)
        results.append(base); continue

    grp = raw[raw['SYMBOL'] == sym].reset_index(drop=True)
    if len(grp) < 65:
        results.append(base); continue

    close  = grp['CLOSE_PRICE']
    high   = grp['HIGH_PRICE']
    low    = grp['LOW_PRICE']
    vol    = grp['TTL_TRD_QNTY']
    trades = grp['NO_OF_TRADES'] if 'NO_OF_TRADES' in grp.columns else pd.Series([1]*len(grp))

    # ── Compute Indicators ────────────────────────────────────────────────
    dema7   = i_dema(close, 7)
    tema63  = i_tema(close, 63)
    ema50   = _ema(close, 50)
    ema200  = _ema(close, 200)
    rsi_s   = i_rsi(close)
    adx_s   = i_adx(high, low, close)
    atrp_s  = i_atr_pct(high, low, close)
    vsurge  = i_vol_surge(vol)
    ats     = vol / trades.replace(0,1)
    atsurge = ats / ats.rolling(20,min_periods=1).mean().replace(0,1)
    high52w = high.rolling(252, min_periods=50).max()
    med200  = close.rolling(200, min_periods=50).median()
    roc5    = i_roc(close, 5)
    roc10   = i_roc(close, 10)
    roc21   = i_roc(close, 21)

    # ── Latest-bar values ─────────────────────────────────────────────────
    px     = live_prices.get(sym, safe_float(close.iloc[-1]))
    d7     = safe_float(dema7.iloc[-1])
    t63    = safe_float(tema63.iloc[-1])
    e50    = safe_float(ema50.iloc[-1])
    e200   = safe_float(ema200.iloc[-1])
    rs     = safe_float(rsi_s.iloc[-1])
    ax     = safe_float(adx_s.iloc[-1])
    atrp   = safe_float(atrp_s.iloc[-1])
    vs     = safe_float(vsurge.iloc[-1])
    atss   = safe_float(atsurge.iloc[-1])
    h52    = safe_float(high52w.iloc[-1]) if not pd.isna(high52w.iloc[-1]) else px
    md200  = safe_float(med200.iloc[-1])  if not pd.isna(med200.iloc[-1])  else px
    r5     = safe_float(roc5.iloc[-1])
    r10    = safe_float(roc10.iloc[-1])
    r21    = safe_float(roc21.iloc[-1])

    prev_px = safe_float(close.iloc[-2]) if len(close) > 1 else px

    prev_d7  = safe_float(dema7.iloc[-2])  if len(dema7)  > 1 else d7
    prev_t63 = safe_float(tema63.iloc[-2]) if len(tema63) > 1 else t63
    crossed_up = (prev_d7 < prev_t63) and (d7 >= t63)
    gap_pct    = (d7 - t63) / t63 * 100 if t63 != 0 else 0
    from52w    = (px - h52) / h52 * 100  if h52 > 0 else 0

    # ── Scoring ───────────────────────────────────────────────────────────
    # TREND (max 6)
    ts = 0
    if d7 > t63:         ts += 1   # DEMA above TEMA
    if crossed_up:       ts += 1   # Fresh crossover bonus
    if px > e50:         ts += 1   # Above 50-EMA
    if px > e200:        ts += 1   # Above 200-EMA
    if from52w >= -15:   ts += 1   # Within 15% of 52W high
    if gap_pct > 0.5:    ts += 1   # DEMA well above TEMA

    # MOMENTUM (max 7)
    ms = 0
    if r5  > 1:          ms += 1   # Short-term acceleration
    if r10 > 2:          ms += 1   # 2-week momentum
    if r21 > 4:          ms += 1   # Monthly trend
    if vs  > 1.5:        ms += 1   # Volume surge
    if atss > 1.5:       ms += 1   # Smart money (ATS)
    if 50 <= rs <= 72:   ms += 1   # RSI buy zone
    if ax  > 20:         ms += 1   # ADX trending

    # ── F&O Bonus ─────────────────────────────────────────────────────────
    fno_bonus_long = 0
    fno = fno_data.get(sym)
    fno_pcr = fno['pcr'] if fno else 0
    fno_oi_chg = fno['oi_chg'] if fno else 0
    if fno and fno_pcr > 0.8 and fno_oi_chg > 2.0 and px >= prev_px:
        fno_bonus_long = 1

    # Market bonus applies positively to longs, inversely to shorts
    total = ts + ms + market_bonus + fno_bonus_long
    
    # BEARISH TREND (max 6)
    ts_short = 0
    if d7 < t63:         ts_short += 1
    crossed_down = (prev_d7 > prev_t63) and (d7 <= t63)
    if crossed_down:     ts_short += 1
    if px < e50:         ts_short += 1
    if px < e200:        ts_short += 1
    if from52w <= -30:   ts_short += 1
    if gap_pct < -0.5:   ts_short += 1

    # BEARISH MOMENTUM (max 7)
    ms_short = 0
    if r5  < -1:         ms_short += 1
    if r10 < -2:         ms_short += 1
    if r21 < -4:         ms_short += 1
    if vs  > 1.5:        ms_short += 1
    if atss > 1.5:       ms_short += 1
    if 30 <= rs <= 45:   ms_short += 1
    if ax  > 20:         ms_short += 1

    fno_bonus_short = 0
    if fno and fno_pcr < 0.6 and fno_oi_chg > 2.0 and px <= prev_px:
        fno_bonus_short = 1

    short_total = ts_short + ms_short - market_bonus + fno_bonus_short

    # ── Verdict (thresholds include market bonus so naturally shift) ──────
    # STRONG LONG: high-conviction only — total ≥ 12 + component minimums
    _strong_long = (
        total >= 12
        and ts >= 4          # at least 4/6 trend points
        and ms >= 4          # at least 4/7 momentum points
        and 55 <= rs <= 70   # RSI in sweet-spot
        and ax > 20          # ADX confirms trend strength
    )
    if _strong_long:             verdict = 'STRONG LONG'
    elif total >= 9:             verdict = 'LONG SETUP'
    elif short_total >= 10:      verdict = 'STRONG SHORT'
    elif short_total >= 8:       verdict = 'SHORT SETUP'
    elif total >= 5 or short_total >= 5: verdict = 'WATCH'
    else:                        verdict = 'AVOID'

    # Dynamic Capital Allocation
    cap_multiplier = 1.0
    if verdict in ['LONG SETUP', 'SHORT SETUP']:
        cap_multiplier = 0.5

    # ── Position Sizing (1% TSL + Advisory Weight Cap) ────────────────────
    adv_cap    = get_advisory_cap(row['Advisory']) * cap_multiplier
    atr_abs    = (atrp / 100) * px
    adj_max_risk = MAX_RISK_TRADE * cap_multiplier

    is_short = verdict in ['STRONG SHORT', 'SHORT SETUP']
    
    if is_short:
        tsl_price  = round(px * (1 + TSL_PCT), 2)
        risk_share = tsl_price - px
    else:
        tsl_price  = round(px * (1 - TSL_PCT), 2)
        risk_share = px - tsl_price

    if risk_share > 0 and px > 0:
        sh_by_risk = int(adj_max_risk / risk_share)
        sh_by_cap  = int(adv_cap / px)
        shares     = min(sh_by_risk, sh_by_cap)
        cap_reqd   = round(shares * px)
        max_risk   = round(shares * risk_share)
        if is_short:
            sl_price = round(px + 2 * atr_abs, 2)
            t1       = round(px - 2 * atr_abs, 2)
            t2       = round(px - 3 * atr_abs, 2)
            rr       = round((px - t1) / risk_share, 2) if risk_share > 0 else 0
        else:
            sl_price = round(px - 2 * atr_abs, 2)
            t1       = round(px + 2 * atr_abs, 2)
            t2       = round(px + 3 * atr_abs, 2)
            rr       = round((t1 - px) / risk_share, 2) if risk_share > 0 else 0
    else:
        shares = cap_reqd = max_risk = 0
        sl_price = t1 = t2 = rr = 0

    vs_recom  = round((px/recom_price  - 1)*100, 1) if recom_price > 0 and px > 0 else 0
    vs_median = round((px/md200 - 1)*100, 1)         if md200 > 0 and px > 0 else 0

    if is_short:
        eff_total = -short_total
        eff_ts = -ts_short
        eff_ms = -ms_short
    else:
        eff_total = total
        eff_ts = ts
        eff_ms = ms

    p_pos = paper_positions.get(sym)
    if p_pos:
        p_qty = p_pos['qty']
        p_avg = p_pos['cost'] / abs(p_qty) if p_qty != 0 else 0
        p_realized = p_pos['realized']
        if p_qty > 0:
            p_pnl = (px - p_avg) * p_qty
            fixed_sl = p_avg - 2 * atr_abs
            p_status = 'SL HIT' if px <= fixed_sl else 'BOUGHT'
        elif p_qty < 0:
            p_pnl = (p_avg - px) * abs(p_qty)
            fixed_sl = p_avg + 2 * atr_abs
            p_status = 'SL HIT' if px >= fixed_sl else 'SOLD'
        else:
            p_pnl = 0
            p_status = 'CLOSED'
    else:
        p_qty, p_avg, p_realized, p_pnl, p_status = 0.0, 0.0, 0.0, 0.0, ''

    base.update(
        Current_P=round(px,2), Vs_Recom=vs_recom,
        Vs_Median=vs_median,
        Trend_Score=eff_ts, Mom_Score=eff_ms, Mkt_Bonus=market_bonus, Total_Score=eff_total,
        ROC5=round(r5,2), ROC10=round(r10,2), ROC21=round(r21,2),
        RSI=round(rs,1), ADX=round(ax,1), ATR_pct=round(atrp,2),
        Vol_Surge=round(vs,2), ATS_Surge=round(atss,2),
        Gap_pct=round(gap_pct,2), From52W=round(from52w,1),
        VERDICT=verdict,
        Entry=round(px,2), TSL=tsl_price, SL=sl_price, T1=t1, T2=t2,
        Shares=shares, Cap_Reqd=cap_reqd, Max_Risk=max_risk, RR=rr,
        P_Qty=p_qty, P_Avg=p_avg, P_PnL=p_pnl, P_Realized=p_realized, P_Status=p_status,
        FNO_PCR=round(fno_pcr, 2) if fno else None,
        FNO_OI_Chg=round(fno_oi_chg, 2) if fno else None,
        FNO_Bonus=fno_bonus_long if not is_short else fno_bonus_short,
    )
    results.append(base)

df = pd.DataFrame(results)
df = df.sort_values(['Total_Score', 'RR'], ascending=[False, False]).reset_index(drop=True)

# ─── Summary Stats ────────────────────────────────────────────────────────────────────────────────
strong_long  = (df['VERDICT'] == 'STRONG LONG').sum()
long_setup   = (df['VERDICT'] == 'LONG SETUP').sum()
strong_short = (df['VERDICT'] == 'STRONG SHORT').sum()
short_setup  = (df['VERDICT'] == 'SHORT SETUP').sum()
watch_count  = (df['VERDICT'] == 'WATCH').sum()
avoid_count  = (df['VERDICT'] == 'AVOID').sum()
scan_date    = datetime.now().strftime('%d %B %Y, %I:%M %p')

# ─── Build HTML Rows ───────────────────────────────────────────────────────────────────────────────────
VERDICT_CLASS = {
    'STRONG LONG': 'vs-strong', 'LONG SETUP': 'vs-long',
    'STRONG SHORT': 'vs-short-strong', 'SHORT SETUP': 'vs-short-setup',
    'WATCH': 'vs-watch', 'AVOID': 'vs-avoid', 'NO DATA': 'vs-nd'
}
def fmt(v, spec='', suf='', pre=''):
    if v is None or (isinstance(v, float) and np.isnan(v)): return '-'
    try:
        fv = float(v)
        return f"{pre}{fv:{spec}}{suf}" if spec else f"{pre}{fv}{suf}"
    except: return str(v)

def clr(v, good_pos=True):
    try:
        fv=float(v)
        if good_pos: return 'cp' if fv>=0 else 'cn'
        return 'cn' if fv>=0 else 'cp'
    except: return ''

VERDICT_RANK = {'STRONG LONG': 1, 'LONG SETUP': 2, 'WATCH': 3, 'SHORT SETUP': 4, 'STRONG SHORT': 5, 'AVOID': 6, 'NO DATA': 7}
df['Verdict_Rank'] = df['VERDICT'].map(VERDICT_RANK).fillna(8)
df = df.sort_values(
    by=['Verdict_Rank', 'Total_Score', 'RR', 'ATS_Surge', 'Vol_Surge'],
    ascending=[True, False, False, False, False]
)

rows_html = ""
for _, r in df.iterrows():
    vc = VERDICT_CLASS.get(r['VERDICT'], '')
    def g(k, default=0): return r.get(k, default)

    # conditional classes
    gap_cls = clr(g('Gap_pct'))
    f52_cls = clr(g('From52W'))
    vs_cls  = 'vh' if (g('Vol_Surge') or 0) > 1.5 else ''
    ats_cls = 'vh' if (g('ATS_Surge') or 0) > 1.5 else ''
    rsi_v   = g('RSI',0); rsi_cls = 'rsi-ok' if 55<=rsi_v<=70 else ''
    adx_v   = g('ADX',0); adx_cls = 'adx-ok' if adx_v>20 else ''

    import math
    p_qty = g('P_Qty', 0); p_qty = 0 if pd.isna(p_qty) else float(p_qty)
    shares = g('Shares', 0); shares = 0 if pd.isna(shares) else float(shares)
    curr_p = g('Current_P', 0); curr_p = 0 if pd.isna(curr_p) else float(curr_p)

    buy_btn_qty = abs(p_qty) if p_qty < 0 else shares
    sell_btn_qty = abs(p_qty) if p_qty > 0 else shares
    buy_btn_amt = round(buy_btn_qty * curr_p) if not math.isnan(buy_btn_qty * curr_p) else 0
    sell_btn_amt = round(sell_btn_qty * curr_p) if not math.isnan(sell_btn_qty * curr_p) else 0

    p_status_val = r.get('P_Status', '')
    p_status_val = '' if pd.isna(p_status_val) else str(p_status_val)

    # ── Only the 19 columns the user needs ───────────────────────────────
    # Col#:  0       1              2              3           4          5        6             7       8            9            10            11            12       13     14     15          16           17        18
    rows_html += f"""<tr class="{vc}" data-sector="{r.get('Sector','')}" data-advisory="{r.get('Advisory','')}" data-account="{r.get('Account','')}" data-verdict="{r.get('VERDICT','')}" data-papertrade="{p_status_val}">
      <td><b>{r.get('Symbol','')}</b></td>
      <td class="n" data-order="{g('Current_P',0)}"><b>&#8377;{fmt(g('Current_P'),'.2f')}</b></td>
      <td class="n" data-order="{g('Entry',0)}">&#8377;{fmt(g('Entry'),'.2f')}</td>
      <td class="n cn" data-order="{g('SL',0)}">&#8377;{fmt(g('SL'),'.2f')}</td>
      <td class="n cp" data-order="{g('T1',0)}">&#8377;{fmt(g('T1'),'.2f')}</td>
      <td class="n" data-order="{g('RR',0)}">{fmt(g('RR'),'.2f')}x</td>
      <td data-order="{VERDICT_CLASS.get(r.get('VERDICT',''),'z')}"><span class="badge {vc}">{r.get('VERDICT','')}</span></td>
      <td class="n sc-total" data-order="{g('Total_Score',0)}"><b>{abs(g('Total_Score',0)) if g('Total_Score',0) > -99 else '-'}</b></td>
      <td class="n {ats_cls}" data-order="{g('ATS_Surge',0)}">{fmt(g('ATS_Surge'),'.2f')}x</td>
      <td class="n {vs_cls}" data-order="{g('Vol_Surge',0)}">{fmt(g('Vol_Surge'),'.2f')}x</td>
      <td class="n {gap_cls}" data-order="{g('Gap_pct',0)}">{fmt(g('Gap_pct'),'+.2f')}%</td>
      <td class="n {f52_cls}" data-order="{g('From52W',0)}">{fmt(g('From52W'),'.1f')}%</td>
      <td class="n" data-order="{g('FNO_PCR',0)}">{fmt(g('FNO_PCR'),'.2f') if g('FNO_PCR') is not None else '-'}</td>
      <td class="n" data-order="{g('FNO_OI_Chg',0)}">{fmt(g('FNO_OI_Chg'),'+.2f')+'%' if g('FNO_OI_Chg') is not None else '-'}</td>
      <td><span class="badge" style="{'background:rgba(248,81,73,.15);color:#f85149;' if g('P_Status') in ['SL HIT', 'SOLD'] else ('background:rgba(63,185,80,.15);color:#3fb950;' if g('P_Status')=='BOUGHT' else 'background:var(--bg3);color:var(--muted);')}">{g('P_Status') if g('P_Status') else '-'}</span></td>
      <td class="n {adx_cls}" data-order="{g('ADX',0)}">{fmt(g('ADX'),'.1f')}</td>
      <td class="n {rsi_cls}" data-order="{g('RSI',0)}">{fmt(g('RSI'),'.1f')}</td>
      <td class="n" data-order="{g('ATR_pct',0)}">{fmt(g('ATR_pct'),'.2f')}%</td>
      <td class="n {clr(g('P_PnL'))}" data-order="{g('P_PnL',0)}">&#8377;{fmt(g('P_PnL'),',.0f') if g('P_Status') else '-'}</td>
      <td class="n {clr(g('P_Realized'))}" data-order="{g('P_Realized',0)}">&#8377;{fmt(g('P_Realized'),',.0f') if g('P_Status') else '-'}</td>
      <td class="tc-action">
        <button class="btn-trade buy" onclick="executeTrade('Buy', '{r.get('Symbol','')}', {curr_p}, {buy_btn_qty}, {buy_btn_amt})">Buy</button>
        <button class="btn-trade sell" onclick="executeTrade('Sell', '{r.get('Symbol','')}', {curr_p}, {sell_btn_qty}, {sell_btn_amt})">Sell</button>
      </td>
    </tr>"""

# ─── Auto Paper-Trading & 90-Day Walk-Forward Engine ───────────────────────
auto_paper_html = ""
auto_summary = {}
try:
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from auto_paper_engine import run_auto_paper_engine
    _, auto_summary, auto_paper_html = run_auto_paper_engine(
        raw_df=raw,
        portfolio_symbols=portfolio['NSE_Symbol'].tolist(),
        root_dir=ROOT_DIR,
        live_prices=live_prices,
        nifty_df=nifty_df,
        capital_per_trade=50_000.0,
        max_open_trades=5,
        replay_days=90,
    )
except Exception as _ape:
    print(f"  [warn] Auto paper engine error: {_ape}")

# ─── Featured Top Cards ────────────────────────────────────────────────────
top2_longs = df[df['Total_Score'] > 0].sort_values(['Total_Score', 'RR'], ascending=[False, False]).head(2)
top2_shorts = df[(df['Total_Score'] < 0) & (df['VERDICT'] != 'NO DATA')].sort_values(['Total_Score', 'RR'], ascending=[True, False]).head(2)
featured = pd.concat([top2_longs, top2_shorts])

cards_html = ""
import math
for _, r in featured.iterrows():
    vc = VERDICT_CLASS.get(r.get('VERDICT',''), 'vs-nd')
    
    # Pre-compute formatting and trade logic exactly as done for table rows
    def g(k, default=0): return r.get(k, default)
    p_qty = g('P_Qty', 0); p_qty = 0 if pd.isna(p_qty) else float(p_qty)
    shares = g('Shares', 0); shares = 0 if pd.isna(shares) else float(shares)
    curr_p = g('Current_P', 0); curr_p = 0 if pd.isna(curr_p) else float(curr_p)

    buy_btn_qty = abs(p_qty) if p_qty < 0 else shares
    sell_btn_qty = abs(p_qty) if p_qty > 0 else shares
    buy_btn_amt = round(buy_btn_qty * curr_p) if not math.isnan(buy_btn_qty * curr_p) else 0
    sell_btn_amt = round(sell_btn_qty * curr_p) if not math.isnan(sell_btn_qty * curr_p) else 0

    cards_html += f"""
    <div class="trade-card {vc}">
      <div class="tc-header">
        <div>
          <div class="tc-sym">{g('Symbol','')}</div>
          <div class="tc-name">{str(g('Stock_Name',''))[:30]}</div>
        </div>
        <span class="badge {vc}">{g('VERDICT','')}</span>
      </div>
      <div class="tc-grid">
        <div class="tc-stat"><div class="tc-lbl">Score</div><div class="tc-val">{abs(g('Total_Score',0))}/13</div></div>
        <div class="tc-stat"><div class="tc-lbl">Price</div><div class="tc-val">&#8377;{fmt(curr_p,'.2f')}</div></div>
        <div class="tc-stat"><div class="tc-lbl">Entry</div><div class="tc-val">&#8377;{fmt(g('Entry',0),'.2f')}</div></div>
        <div class="tc-stat"><div class="tc-lbl">ATR SL</div><div class="tc-val cn">&#8377;{fmt(g('SL',0),'.2f')}</div></div>
        
        <div class="tc-stat"><div class="tc-lbl">Target 1</div><div class="tc-val cp">&#8377;{fmt(g('T1',0),'.2f')}</div></div>
        <div class="tc-stat"><div class="tc-lbl">R:R</div><div class="tc-val">{fmt(g('RR',0),'.2f')}x</div></div>
        <div class="tc-stat"><div class="tc-lbl">ATS Surge</div><div class="tc-val">{fmt(g('ATS_Surge',0),'.2f')}x</div></div>
        <div class="tc-stat"><div class="tc-lbl">Vol Surge</div><div class="tc-val">{fmt(g('Vol_Surge',0),'.2f')}x</div></div>
        
        <div class="tc-stat"><div class="tc-lbl">Gap% D-T</div><div class="tc-val {'cp' if g('Gap_pct',0)>=0 else 'cn'}">{fmt(g('Gap_pct',0),'+.2f')}%</div></div>
        <div class="tc-stat"><div class="tc-lbl">From 52W%</div><div class="tc-val {'cp' if g('From52W',0)>=0 else 'cn'}">{fmt(g('From52W',0),'.1f')}%</div></div>
        <div class="tc-stat"><div class="tc-lbl">ADX</div><div class="tc-val">{fmt(g('ADX',0),'.1f')}</div></div>
        <div class="tc-stat"><div class="tc-lbl">RSI</div><div class="tc-val">{fmt(g('RSI',0),'.1f')}</div></div>
      </div>
      <div style="margin-top:16px; padding-top:16px; border-top:1px solid var(--border); display:flex; justify-content:space-between; align-items:center;">
        <div style="font-size:11px; color:var(--muted);">
          Shares: {fmt(shares,',.0f')} | Risk: &#8377;{fmt(g('Max_Risk',0),',.0f')}
        </div>
        <div class="tc-action">
          <button class="btn-trade buy" style="padding:6px 16px; font-size:12px;" onclick="executeTrade('Buy', '{g('Symbol','')}', {curr_p}, {buy_btn_qty}, {buy_btn_amt})">Buy</button>
          <button class="btn-trade sell" style="padding:6px 16px; font-size:12px;" onclick="executeTrade('Sell', '{g('Symbol','')}', {curr_p}, {sell_btn_qty}, {sell_btn_amt})">Sell</button>
        </div>
      </div>
    </div>"""

# ─── Full HTML Template ───────────────────────────────────────────────────────
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Swing Trade Desk &mdash; {scan_date}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.datatables.net/1.13.6/css/jquery.dataTables.min.css">
<link rel="stylesheet" href="https://cdn.datatables.net/buttons/2.4.2/css/buttons.dataTables.min.css">
<link rel="stylesheet" href="https://cdn.datatables.net/colreorder/1.7.0/css/colReorder.dataTables.min.css">
<style>
:root{{
  --bg:#0d1117;--bg2:#161b22;--bg3:#21262d;
  --border:#30363d;--text:#c9d1d9;--muted:#8b949e;
  --primary:#3b82f6;--success:#238636;--danger:#da3633;--warning:#d29922;
}}
*{{box-sizing:border-box;margin:0;padding:0;font-family:'Inter',sans-serif;}}
body{{background:var(--bg);color:var(--text);font-size:13px;}}
header{{background:linear-gradient(135deg,#0d1117,#161b22);border-bottom:1px solid var(--border);padding:24px 40px 20px;}}
header h1{{font-size:26px;font-weight:700;color:#e6edf3;}}
header p{{color:var(--muted);font-size:12px;margin-top:4px;}}
.stat-bar{{display:flex;gap:12px;margin-top:20px;flex-wrap:wrap;}}
.stat{{ background:var(--bg3);border:1px solid var(--border);border-radius:10px;padding:12px 20px;flex:1;min-width:130px;cursor:pointer;transition:border-color .2s,transform .1s;}}
#stat-sl{{background:linear-gradient(135deg,rgba(63,185,80,.25),transparent);border-color:rgba(63,185,80,.6);}}
#stat-ls{{background:linear-gradient(135deg,rgba(63,185,80,.15),transparent);border-color:rgba(63,185,80,.4);}}
#stat-wa{{background:linear-gradient(135deg,rgba(255,215,0,.15),transparent);border-color:rgba(255,215,0,.4);}}
#stat-ss{{background:linear-gradient(135deg,rgba(248,81,73,.15),transparent);border-color:rgba(248,81,73,.4);}}
#stat-sst{{background:linear-gradient(135deg,rgba(248,81,73,.25),transparent);border-color:rgba(248,81,73,.6);}}
#stat-all{{background:linear-gradient(135deg,rgba(121,192,255,.15),transparent);border-color:rgba(121,192,255,.4);}}
.stat:hover{{border-color:var(--primary);transform:translateY(-2px);}}
.stat.active{{border-color:var(--primary);box-shadow:0 0 0 1px var(--primary);}}
.cards-row{{display:flex;gap:20px;padding:24px 40px;flex-wrap:wrap;}}
.trade-card{{flex:1;min-width:280px;background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:20px;position:relative;overflow:hidden;}}
.trade-card.vs-strong{{border-color:rgba(255,215,0,.5);}}
.trade-card.vs-long{{border-color:rgba(35,134,54,.5);}}
.tc-header{{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:16px;}}
.tc-sym{{font-size:20px;font-weight:700;color:#e6edf3;}}
.tc-name{{font-size:12px;color:var(--muted);margin-top:2px;}}
.tc-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;}}
.tc-stat{{background:var(--bg3);border-radius:8px;padding:10px;}}
.tc-lbl{{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.4px;margin-bottom:4px;}}
.tc-val{{font-size:15px;font-weight:600;color:#e6edf3;}}
.framework-box{{margin:0 40px 24px;background:var(--bg2);border:1px solid var(--border);border-radius:12px;padding:18px 24px;}}
.framework-box h3{{font-size:13px;color:var(--primary);margin-bottom:12px;text-transform:uppercase;letter-spacing:.5px;}}
.fw-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;font-size:12px;color:var(--muted);}}
.fw-item{{padding:10px;background:var(--bg3);border-radius:8px;}}
.fw-item strong{{display:block;color:#e6edf3;font-size:13px;margin-bottom:4px;}}
.vs-strong{{background:rgba(63,185,80,.08);}}.badge.vs-strong{{background:rgba(63,185,80,.2);color:#3fb950;border:1px solid rgba(63,185,80,.4);}}
.vs-long{{background:rgba(63,185,80,.05);}}.badge.vs-long{{background:rgba(63,185,80,.15);color:#3fb950;border:1px solid rgba(63,185,80,.3);}}
.vs-watch{{background:rgba(255,215,0,.06);}}.badge.vs-watch{{background:rgba(255,215,0,.2);color:#f0c000;border:1px solid rgba(255,215,0,.4);}}
.vs-short-setup{{background:rgba(248,81,73,.05);}}.badge.vs-short-setup{{background:rgba(248,81,73,.15);color:#f85149;border:1px solid rgba(248,81,73,.3);}}
.vs-short-strong{{background:rgba(248,81,73,.08);}}.badge.vs-short-strong{{background:rgba(248,81,73,.2);color:#f85149;border:1px solid rgba(248,81,73,.4);}}
.vs-avoid{{background:transparent;}}.badge.vs-avoid{{background:transparent;color:var(--muted);border:1px solid var(--border);}}
.vs-nd .badge{{background:var(--bg3);color:var(--muted);border:1px solid var(--border);}}
.table-wrap{{padding:0 40px 40px;overflow-x:auto;}}
table.dataTable{{width:100% !important;border-collapse:collapse;}}
table.dataTable thead th{{background:var(--bg2);color:var(--muted);text-transform:uppercase;font-size:9px;letter-spacing:.6px;font-weight:600;padding:8px 10px;border-bottom:1px solid var(--border);white-space:nowrap;}}
table.dataTable tbody tr{{border-bottom:1px solid var(--border);transition:background .15s;}}
table.dataTable tbody tr:hover{{background:var(--bg3) !important;}}
td{{padding:8px 10px;vertical-align:middle;white-space:nowrap;}}
td.n{{text-align:center;}}
.cp{{color:#3fb950;font-weight:600;}}
.cn{{color:#f85149;font-weight:600;}}
.vh{{color:#d2a8ff;font-weight:600;}}
.rsi-ok{{color:#f0c000;font-weight:600;}}
.adx-ok{{color:#79c0ff;font-weight:600;}}
.sc{{color:var(--primary);font-weight:600;}}
.sc-total{{color:#f0c000;font-weight:700;font-size:14px;}}
.badge{{padding:3px 10px;border-radius:20px;font-size:11px;font-weight:600;display:inline-block;white-space:nowrap;}}
.vs-strong{{background:rgba(255,215,0,.08);}}.badge.vs-strong{{background:rgba(255,215,0,.2);color:#f0c000;border:1px solid rgba(255,215,0,.4);}}
.vs-long{{background:rgba(35,134,54,.06);}}.badge.vs-long{{background:rgba(63,185,80,.2);color:#3fb950;border:1px solid rgba(63,185,80,.4);}}
.vs-watch{{background:rgba(210,153,34,.06);}}.badge.vs-watch{{background:rgba(210,153,34,.2);color:#d29922;border:1px solid rgba(210,153,34,.4);}}
.vs-avoid{{background:transparent;}}.badge.vs-avoid{{background:rgba(248,81,73,.1);color:#f85149;border:1px solid rgba(248,81,73,.3);}}
.vs-nd .badge{{background:var(--bg3);color:var(--muted);border:1px solid var(--border);}}
.filter-bar{{display:flex;gap:12px;padding:12px 40px;background:var(--bg2);border-bottom:1px solid var(--border);flex-wrap:wrap;align-items:center;}}
.filter-bar label{{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;margin-right:4px;}}
.filter-bar select{{background:var(--bg3);border:1px solid var(--border);color:var(--text);border-radius:6px;padding:6px 28px 6px 10px;font-size:12px;outline:none;cursor:pointer;appearance:none;-webkit-appearance:none;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8'%3E%3Cpath d='M0 0l6 8 6-8z' fill='%238b949e'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 8px center;min-width:140px;}}
.filter-bar select:focus{{border-color:var(--primary);}}
.filter-bar select option{{background:var(--bg3);color:var(--text);}}
.filter-bar .clear-btn{{background:transparent;border:1px solid var(--border);color:var(--muted);border-radius:6px;padding:6px 14px;font-size:12px;cursor:pointer;}}
.filter-bar .clear-btn:hover{{border-color:var(--danger);color:var(--danger);}}
.dataTables_wrapper{{color:var(--text);}}
.dataTables_filter input,.dataTables_length select{{background:var(--bg3);border:1px solid var(--border);color:var(--text);border-radius:6px;padding:4px 8px;outline:none;}}
.dataTables_length select option{{background:var(--bg3);color:var(--text);}}
.dataTables_info,.dataTables_paginate{{color:var(--muted);font-size:12px;padding:12px 0;}}
.paginate_button{{background:var(--bg3) !important;border:1px solid var(--border) !important;color:var(--text) !important;border-radius:6px;margin:2px;}}
.paginate_button.current{{background:var(--primary) !important;color:#fff !important;border-color:var(--primary) !important;}}
.dt-buttons .dt-button{{background:var(--bg3);border:1px solid var(--border);color:var(--muted);border-radius:6px;padding:5px 12px;font-size:11px;cursor:pointer;}}
.dt-buttons .dt-button:hover{{border-color:var(--primary);color:#e6edf3;}}
div.dt-button-collection{{background:var(--bg2) !important;border:1px solid var(--primary) !important;padding:8px !important;border-radius:8px !important;box-shadow:0 8px 24px rgba(0,0,0,0.5) !important;width:200px !important;}}
div.dt-button-collection .dt-button{{background:var(--bg3) !important;color:var(--text) !important;margin:2px 0 !important;border:1px solid var(--border) !important;border-radius:4px !important;text-align:left !important;padding:6px 12px !important;}}
div.dt-button-collection .dt-button:hover, div.dt-button-collection .dt-button.active{{background:rgba(59,130,246,0.15) !important;color:#79c0ff !important;border-color:var(--primary) !important;}}
.btn-trade{{padding:4px 10px; border-radius:4px; font-size:11px; font-weight:600; cursor:pointer; border:none; margin-right:4px; transition:opacity 0.2s;}}
.btn-trade:hover{{opacity:0.8;}}
.btn-trade.buy{{background:var(--success); color:white;}}
.btn-trade.sell{{background:var(--danger); color:white;}}
</style>
</head>
<body>
<header>
  <h1>📊 Swing Trade Desk</h1>
  <p>Long & Short Strategy &nbsp;|&nbsp; 1% TSL &nbsp;|&nbsp; Capital: &#8377;10,00,000 &nbsp;|&nbsp; Max Risk: &#8377;10,000 &nbsp;|&nbsp; <span style="background:var(--primary);color:#fff;padding:4px 10px;border-radius:12px;font-weight:600;margin-left:8px;">Live Dashboard Generated: {scan_date}</span></p>
  <div class="stat-bar">
    <div class="stat" id="stat-sl" onclick="filterVerdict('STRONG LONG')"><div class="num" style="color:#3fb950">{strong_long}</div><div class="lbl">Strong Long</div></div>
    <div class="stat" id="stat-ls" onclick="filterVerdict('LONG SETUP')"><div class="num" style="color:#3fb950">{long_setup}</div><div class="lbl">Long Setup</div></div>
    <div class="stat" id="stat-wa" onclick="filterVerdict('WATCH')"><div class="num" style="color:#f0c000">{watch_count}</div><div class="lbl">Watch</div></div>
    <div class="stat" id="stat-ss" onclick="filterVerdict('SHORT SETUP')"><div class="num" style="color:#f85149">{short_setup}</div><div class="lbl">Short Setup</div></div>
    <div class="stat" id="stat-sst" onclick="filterVerdict('STRONG SHORT')"><div class="num" style="color:#f85149">{strong_short}</div><div class="lbl">Strong Short</div></div>
    <div class="stat" id="stat-pt" onclick="filterPaperTrades()">
      <div class="num" style="color:#79c0ff">{len([s for s in paper_positions.values() if s['qty'] != 0])} Active</div>
      <div class="lbl">Paper Trades</div>
    </div>
  </div>
</header>

<div class="cards-row">
  {cards_html if cards_html else '<p style="color:var(--muted);padding:20px;">No high-conviction setups today. Check back tomorrow!</p>'}
</div>

<div class="framework-box">
  <h3>Scoring Framework (Max 13 pts)</h3>
  <div class="fw-grid">
    <div class="fw-item"><strong>Trend Score (6 pts)</strong>DEMA&gt;TEMA (+1), Fresh Crossover (+1), Price&gt;EMA50 (+1), Price&gt;EMA200 (+1), Within 15% 52W High (+1), DEMA-TEMA Gap&gt;0.5% (+1)</div>
    <div class="fw-item"><strong>Momentum Score (7 pts)</strong>ROC(5)&gt;1% (+1), ROC(10)&gt;2% (+1), ROC(21)&gt;4% (+1), Vol Surge&gt;1.5x (+1), ATS Surge&gt;1.5x (+1), RSI 50-72 (+1), ADX&gt;20 (+1)</div>
    <div class="fw-item"><strong>Position Sizing</strong>Risk/Trade = &#8377;10,000 (1% of 10L). TSL = 1% below entry. Shares = &#8377;10,000 / (Entry × 0.01). Capped at &#8377;2,00,000 per position. Target = Entry + 2×ATR.</div>
  </div>
</div>

{auto_paper_html}

<div class="filter-bar">
  <label>Verdict</label>
  <select id="flt-verdict" onchange="applyCustomFilters()">
    <option value="">All Verdicts</option>
    <option value="STRONG LONG">STRONG LONG</option>
    <option value="LONG SETUP">LONG SETUP</option>
    <option value="SHORT SETUP">SHORT SETUP</option>
    <option value="STRONG SHORT">STRONG SHORT</option>
    <option value="WATCH">WATCH</option>
    <option value="AVOID">AVOID</option>
  </select>
  <label>Sector</label>
  <select id="flt-sector" onchange="applyCustomFilters()"><option value="">All Sectors</option></select>
  <label>Advisory</label>
  <select id="flt-advisory" onchange="applyCustomFilters()"><option value="">All Advisory</option></select>
  <label>Account</label>
  <select id="flt-account" onchange="applyCustomFilters()"><option value="">All Accounts</option></select>
  <button class="clear-btn" onclick="clearCustomFilters()">&#x2715; Clear Filters</button>
</div>

<div class="table-wrap">
  <table id="swingTable" class="dataTable" style="width:100%">
    <thead><tr>
      <th>Symbol</th>
      <th>Current Price</th><th>Entry</th><th>ATR SL</th><th>Target 1</th><th>R:R</th>
      <th>VERDICT</th><th>Score</th><th>ATS Surge</th><th>Vol Surge</th><th>Gap% D-T</th><th>From 52W%</th>
      <th>F&O PCR</th><th>OI Chg%</th>
      <th>Action</th><th>ADX</th><th>RSI</th><th>ATR%</th><th>P.PnL</th><th>Realized</th><th>Trade</th>
    </tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</div>

<script src="https://code.jquery.com/jquery-3.7.0.min.js"></script>
<script src="https://cdn.datatables.net/1.13.6/js/jquery.dataTables.min.js"></script>
<script src="https://cdn.datatables.net/colreorder/1.7.0/js/dataTables.colReorder.min.js"></script>
<script src="https://cdn.datatables.net/buttons/2.4.2/js/dataTables.buttons.min.js"></script>
<script src="https://cdn.datatables.net/buttons/2.4.2/js/buttons.html5.min.js"></script>
<script src="https://cdn.datatables.net/buttons/2.4.2/js/buttons.colVis.min.js"></script>
<script>
$(document).ready(function(){{
  window.dt = $('#swingTable').DataTable({{
    stateSave: true,
    colReorder: true,
    pageLength: 50,
    order: [],
    scrollX: true,
    dom: '<"top-bar"Bfl>rt<"bot-bar"ip>',
    buttons: [
      {{ extend:'colvis', text:'Columns' }},
      {{ extend:'csv', text:'Export CSV', filename:'Swing_Trade_Desk_{datetime.now().strftime("%Y%m%d")}' }}
    ],
    columnDefs: [
      {{ type: 'num', targets: [1,2,3,4,5,7,8,9,10,11,12,13,15,16,17,18,19] }}
    ],
    language: {{ search: 'Filter:', searchPlaceholder: 'Search symbol...' }}
  }});

  // Populate custom filter dropdowns from row data attributes
  var sectors = new Set(), advisories = new Set(), accounts = new Set();
  $('#swingTable tbody tr').each(function() {{
    var s = $(this).data('sector'), a = $(this).data('advisory'), ac = $(this).data('account');
    if(s) s.split(',').forEach(function(v){{ sectors.add(v.trim()); }});
    if(a) a.split('/').forEach(function(v){{ advisories.add(v.trim()); }});
    if(ac) ac.split('/').forEach(function(v){{ accounts.add(v.trim()); }});
  }});
  Array.from(sectors).sort().forEach(function(v){{ if(v) $('#flt-sector').append('<option value="'+v+'">'+v+'</option>'); }});
  Array.from(advisories).sort().forEach(function(v){{ if(v) $('#flt-advisory').append('<option value="'+v+'">'+v+'</option>'); }});
  Array.from(accounts).sort().forEach(function(v){{ if(v) $('#flt-account').append('<option value="'+v+'">'+v+'</option>'); }});

  // Custom row filter using data attributes
  window.showOnlyPaperTrades = false;
  $.fn.dataTable.ext.search.push(function(settings, data, dataIndex) {{
    var tr = dt.row(dataIndex).node();
    var fVer = document.getElementById('flt-verdict').value;
    var fSec = document.getElementById('flt-sector').value;
    var fAdv = document.getElementById('flt-advisory').value;
    var fAcc = document.getElementById('flt-account').value;
    
    if (window.showOnlyPaperTrades && !['BOUGHT', 'SOLD', 'CLOSED', 'SL HIT'].includes($(tr).data('papertrade'))) return false;
    if (fVer && $(tr).data('verdict') !== fVer) return false;
    if (fSec && $(tr).data('sector') !== fSec) return false;
    if (fAdv && $(tr).data('advisory').indexOf(fAdv) === -1) return false;
    if (fAcc && $(tr).data('account').indexOf(fAcc) === -1) return false;
    return true;
  }});

  window.applyCustomFilters = function() {{ dt.draw(); }};
  window.clearCustomFilters = function() {{
    document.getElementById('flt-verdict').value = '';
    document.getElementById('flt-sector').value = '';
    document.getElementById('flt-advisory').value = '';
    document.getElementById('flt-account').value = '';
    window.showOnlyPaperTrades = false;
    document.querySelectorAll('.stat').forEach(function(s) {{ s.classList.remove('active'); }});
    dt.draw();
  }};

  window.filterVerdict = function(verdict) {{
    window.showOnlyPaperTrades = false;
    document.getElementById('flt-verdict').value = verdict;
    document.querySelectorAll('.stat').forEach(function(s) {{ s.classList.remove('active'); }});
    var map = {{'STRONG LONG':'stat-sl','LONG SETUP':'stat-ls','WATCH':'stat-wa','SHORT SETUP':'stat-ss','STRONG SHORT':'stat-sst'}};
    if (map[verdict]) document.getElementById(map[verdict]).classList.add('active');
    applyCustomFilters();
  }};

  window.filterPaperTrades = function() {{
    window.showOnlyPaperTrades = true;
    document.getElementById('flt-verdict').value = '';
    document.getElementById('flt-sector').value = '';
    document.getElementById('flt-advisory').value = '';
    document.getElementById('flt-account').value = '';
    document.querySelectorAll('.stat').forEach(function(s) {{ s.classList.remove('active'); }});
    document.getElementById('stat-pt').classList.add('active');
    applyCustomFilters();
  }};
}});

function executeTrade(action, symbol, price, qty, amount) {{
    if(qty <= 0) {{
        alert("Quantity must be greater than 0 to trade.");
        return;
    }}
    if(confirm(action + " " + qty + " shares of " + symbol + " at " + price + "?")) {{
        fetch('http://127.0.0.1:5000/api/trade', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ symbol: symbol, action: action, price: price, quantity: qty, amount: amount }})
        }})
        .then(response => response.json())
        .then(data => {{
            if(data.status === 'success') {{
                alert("Trade executed successfully!");
            }} else {{
                alert("Error: " + data.message);
            }}
        }})
        .catch(error => {{
            alert("Error connecting to local server. Make sure you leave the run_swing_trader.bat command window open!");
        }});
    }}
}}
</script>
</body>
</html>
"""

with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    f.write(html)

csv_out_path = os.path.join(ROOT_DIR, 'outputs', 'reports', 'Swing_Trade_Signals.csv')
df.to_csv(csv_out_path, index=False)

print(f"\nDone! Scanned {len(df)} stocks.")
print(f"  STRONG LONG: {strong_long} | LONG SETUP: {long_setup} | STRONG SHORT: {strong_short} | SHORT SETUP: {short_setup} | WATCH: {watch_count} | AVOID: {avoid_count}")
if auto_summary:
    print(f"\n  [AUTO PAPER ENGINE — {auto_summary['replay_window']}]")
    print(f"  Closed: {auto_summary['closed_trades']} | Win Rate: {auto_summary['win_rate']}% | Profit Factor: {auto_summary['profit_factor']} | Avg Hold: {auto_summary['avg_hold_days']}d")
    print(f"  Realized Net P&L: Rs {auto_summary['realized_pnl']:+,.2f} | Open ({auto_summary['open_trades']}): Rs {auto_summary['unrealized_pnl']:+,.2f} | Pending: {auto_summary['pending_trades']} | Max DD: Rs {auto_summary['max_dd_rs']:,.2f}")
    print(f"  Exits: {auto_summary['exit_breakdown']}")
    print(f"  Auto Ledger: {auto_summary['ledger_path']}")
print(f"  Report: {OUTPUT_PATH}")
if '--no-browser' not in sys.argv:
    webbrowser.open(OUTPUT_PATH)
