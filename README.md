# NSE Market Dashboard & Live Strategy Showcase

**Live Unified Dashboard:** https://praneetvz.github.io/Market-Dashboard/

### Live Auto-Refreshed Strategy Output Pages
- **Market Sentiment & Live Strategy Hub:** [https://praneetvz.github.io/Market-Dashboard/](https://praneetvz.github.io/Market-Dashboard/)
- **Swing Trade Desk & 90D Auto Paper-Trading Ledger:** [https://praneetvz.github.io/Market-Dashboard/swing_trader.html](https://praneetvz.github.io/Market-Dashboard/swing_trader.html)
- **Stealth Directional Bulk Buy Screener & ₹50K Paper Ledger:** [https://praneetvz.github.io/Market-Dashboard/stealth_bulk_buy.html](https://praneetvz.github.io/Market-Dashboard/stealth_bulk_buy.html)
- **Institutional Volume Footprint Scanner:** [https://praneetvz.github.io/Market-Dashboard/institutional_volume.html](https://praneetvz.github.io/Market-Dashboard/institutional_volume.html)

### Sanitized Showcase Scripts (`showcase/`)
- [`showcase/swing_trader_main.py`](showcase/swing_trader_main.py) — Multi-factor Swing Trade Desk (`DEMA/TEMA`, `EMA 50/200`, RSI, ADX, ATR%, Volume/ATS Surge, Nifty 50 Regime).
- [`showcase/swing_trader_auto_paper.py`](showcase/swing_trader_auto_paper.py) — Zero-lookahead 90-day walk-forward & live auto paper-trading engine (`ATR/7% SL`, `T1` breakeven/trail, `T2` target, `15D` max hold).
- [`showcase/stealth_bulk_buy_screener.py`](showcase/stealth_bulk_buy_screener.py) — NSE Stealth Directional Bulk Buy EOD screener (strips HFT churn, tracks ₹50K/trade 5-day paper ledger).
- [`showcase/institutional_volume_scanner.py`](showcase/institutional_volume_scanner.py) — ATR-normalized institutional footprint scanner (ATS Surge, Delivery %, CMF, Force Index, 1Y POC, Fisher).
- [`showcase/market_sentiment.py`](showcase/market_sentiment.py) — Market breadth, India VIX, FII/DII, and macro sentiment dashboard generator.

> *SEBI Disclaimer: Shared strictly for educational and quantitative research purposes. Not investment advice.*
