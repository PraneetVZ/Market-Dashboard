# NSE Market Dashboard & Swing Trading Showcase

**Live Market Sentiment Dashboard:** https://praneetvz.github.io/Market-Dashboard/

This repository hosts:
1. **`index.html`** — Live auto-refreshed NSE Market Sentiment & Command Center dashboard.
2. **`showcase/`** — Sanitized, read-only copies of selected Python trading & scanner engines (auto-synced whenever refreshed locally; no private credentials, portfolios, or personal data included):
   - [`showcase/swing_trader_main.py`](showcase/swing_trader_main.py) — Multi-factor Swing Trade Desk (DEMA/TEMA, EMA 50/200, RSI, ADX, ATR%, Volume/ATS Surge, Nifty 50 Regime).
   - [`showcase/swing_trader_auto_paper.py`](showcase/swing_trader_auto_paper.py) — Zero-lookahead 90-day walk-forward & live auto paper-trading engine (ATR/7% SL, T1 breakeven/trail, T2 target, 15D max hold).
   - [`showcase/stealth_bulk_buy_screener.py`](showcase/stealth_bulk_buy_screener.py) — NSE Stealth Directional Bulk Buy EOD screener (filters HFT intraday churn, tracks ₹50K/trade 5-day paper ledger).
   - [`showcase/institutional_volume_scanner.py`](showcase/institutional_volume_scanner.py) — ATR-normalized institutional footprint scanner (ATS Surge, Delivery %, CMF, Force Index, 1Y POC, Fisher).
   - [`showcase/market_sentiment.py`](showcase/market_sentiment.py) — Market breadth, India VIX, FII/DII, and macro sentiment dashboard generator.

> *SEBI Disclaimer: Shared strictly for educational and quantitative research purposes. Not investment advice.*
