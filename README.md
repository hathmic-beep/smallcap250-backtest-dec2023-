# smallcap250-backtest-dec2023-
# Nifty Smallcap 250 Backtest (Dec 2023 – Present)

Systematic small-cap momentum & trend rotation backtest using Upstox V3 daily historical candles with **next-day open execution**, dynamic liquidity scaling, circuit-lock handling, and full order/charge audit logs.

## How to Run on GitHub
1. Create a new repository and push all files above.
2. Add your Upstox token under **Settings → Secrets and variables → Actions** as `UPSTOX_ACCESS_TOKEN`.
3. Open **Actions → Run Smallcap 250 Backtest (Dec 2023 - Today) → Run workflow**.
4. View results in the `reports/` folder:
   - `summary.json` — CAGR, Total Return, Max Drawdown, Sharpe, Win Rate, Profit Factor, Total Friction
   - `orders.csv` — Every executed BUY/SELL order with fill price, charges, and reason
   - `closed_trades.csv` — Completed round-trip trades and net PnL
   - `nav_history.csv` — Daily equity curve, cash, invested capital, and market breadth
   - `open_positions.csv` — Current holdings as of the latest bar
