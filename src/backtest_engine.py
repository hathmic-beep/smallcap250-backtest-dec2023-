import json
import os
import time
import warnings

import numpy as np
import pandas as pd

from fetch_upstox_data import (
    fetch_all_candles,
    load_smallcap_symbols,
    map_upstox_equity_tokens,
)

warnings.filterwarnings("ignore")

# ==========================================
# BACKTEST CONFIGURATION
# ==========================================
START_CAPITAL = 30_000_000.0        # ₹3 Crore
BACKTEST_START = "2023-12-01"
DATA_WARMUP_START = "2022-08-01"    # Warmup for 252d / 200DMA indicators

MAX_HOLDINGS = 20
SINGLE_STOCK_CAP = 0.06             # 6% max per stock
MIN_ALLOC = 50_000.0                # ₹50k minimum order
ADTV_PARTICIPATION_CAP = 0.03       # Max 3% of 20d ADTV
TRAIL_STOP_DROP = 0.25              # 25% trailing stop from peak close
BREADTH_ENTRY_FLOOR = 0.40          # >=40% of eligible stocks > 200-DMA

# Delivery friction + slippage (per leg)
ENTRY_FRICTION = 0.0010 + 0.00015 + 0.00005 + 0.0015   # 0.270%
EXIT_FRICTION = 0.0010 + 0.00005 + 0.0015              # 0.265%

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)


def build_features(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    enriched = {}
    for sym, df in bars.items():
        d = df.copy()
        d["daily_ret"] = d["Close"].pct_change()
        d["dma_50"] = d["Close"].rolling(50).mean()
        d["dma_100"] = d["Close"].rolling(100).mean()
        d["dma_200"] = d["Close"].rolling(200).mean()

        mom_12m_1m = (d["Close"].shift(21) / d["Close"].shift(252)) - 1.0
        vol_60d = d["daily_ret"].rolling(60).std() * np.sqrt(252)
        d["adj_mom"] = mom_12m_1m / vol_60d.replace(0, np.nan)

        d["trend_score"] = (d["Close"] > d["dma_50"]).astype(float).rolling(126).mean()

        up_vol = np.where(d["Close"] > d["Close"].shift(1), d["Volume"], 0.0)
        dn_vol = np.where(d["Close"] < d["Close"].shift(1), d["Volume"], 0.0)
        vol_ratio = (
            pd.Series(up_vol, index=d.index).rolling(60).mean()
            / pd.Series(dn_vol, index=d.index).rolling(60).mean().replace(0, np.nan)
        )
        high_52w = d["High"].rolling(252).max()
        d["flow_score"] = vol_ratio.clip(0, 5) * (d["Close"] / high_52w.replace(0, np.nan))

        d["adtv_20d"] = (d["Close"] * d["Volume"]).rolling(20).mean()
        d["circuit_lock"] = (d["High"] == d["Low"]) | (d["Volume"] == 0)
        d["vol_20d"] = d["daily_ret"].rolling(20).std() * np.sqrt(252)
        enriched[sym] = d
    return enriched


def compute_metrics(nav_df: pd.DataFrame, trades_df: pd.DataFrame, total_friction: float, circuit_holds: int) -> dict:
    start_nav = float(nav_df["NAV"].iloc[0])
    end_nav = float(nav_df["NAV"].iloc[-1])
    total_ret = (end_nav / start_nav) - 1.0

    days = (pd.to_datetime(nav_df["Date"].iloc[-1]) - pd.to_datetime(nav_df["Date"].iloc[0])).days
    years = max(days / 365.25, 1e-6)
    cagr = (end_nav / start_nav) ** (1.0 / years) - 1.0

    nav_df = nav_df.copy()
    nav_df["peak"] = nav_df["NAV"].cummax()
    nav_df["dd"] = (nav_df["NAV"] / nav_df["peak"]) - 1.0
    max_dd = float(nav_df["dd"].min())

    daily_rets = nav_df["NAV"].pct_change().dropna()
    sharpe = (daily_rets.mean() / daily_rets.std() * np.sqrt(252)) if daily_rets.std() > 0 else 0.0

    if not trades_df.empty:
        wins = trades_df[trades_df["NetPnL"] > 0]
        losses = trades_df[trades_df["NetPnL"] <= 0]
        win_rate = len(wins) / len(trades_df)
        gross_win = wins["NetPnL"].sum()
        gross_loss = abs(losses["NetPnL"].sum())
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else 999.0
    else:
        win_rate = 0.0
        profit_factor = 0.0

    return {
        "PeriodStart": str(nav_df["Date"].iloc[0]),
        "PeriodEnd": str(nav_df["Date"].iloc[-1]),
        "StartingCapital": round(start_nav, 2),
        "EndingNAV": round(end_nav, 2),
        "NetProfitINR": round(end_nav - start_nav, 2),
        "TotalReturnPct": round(total_ret * 100, 2),
        "CAGRPct": round(cagr * 100, 2),
        "MaxDrawdownPct": round(max_dd * 100, 2),
        "SharpeRatio": round(float(sharpe), 2),
        "ClosedTrades": int(len(trades_df)),
        "WinRatePct": round(win_rate * 100, 2),
        "ProfitFactor": round(float(profit_factor), 2),
        "TotalFrictionINR": round(total_friction, 2),
        "CircuitHolds": int(circuit_holds),
    }


def run_backtest(enriched: dict[str, pd.DataFrame], token_map: dict[str, str]) -> None:
    all_days = sorted(list(set().union(*(df.index for df in enriched.values()))))
    bt_days = [dt for dt in all_days if dt >= pd.to_datetime(BACKTEST_START)]
    if not bt_days:
        raise ValueError("No trading days found after BACKTEST_START.")

    day_series = pd.Series(all_days, index=all_days)
    month_ends = set(day_series.groupby(day_series.index.to_period("M")).last().values)

    cash = START_CAPITAL
    book: dict[str, dict] = {}
    closed_trades: list[dict] = []
    orders: list[dict] = []
    nav_history: list[dict] = []

    pending_sells: dict[str, str] = {}   # sym -> reason
    pending_buys: list[dict] = []        # queued from previous close for next-day open

    total_friction = 0.0
    circuit_holds = 0

    for dt in bt_days:
        dt_str = dt.strftime("%Y-%m-%d")

        # ---------------------------------------------------
        # A. EXECUTE QUEUED SELLS AT TODAY'S OPEN
        # ---------------------------------------------------
        for sym, reason in list(pending_sells.items()):
            if sym not in book:
                pending_sells.pop(sym, None)
                continue
            df = enriched.get(sym)
            if df is None or dt not in df.index:
                continue
            row = df.loc[dt]
            if bool(row["circuit_lock"]):
                circuit_holds += 1
                continue

            exec_px = float(row["Open"])
            pos = book.pop(sym)
            pending_sells.pop(sym, None)

            gross_val = pos["shares"] * exec_px
            friction = gross_val * EXIT_FRICTION
            net_val = gross_val - friction
            cash += net_val
            total_friction += friction

            net_pnl = net_val - pos["total_cost"]
            mult = net_val / pos["total_cost"]

            orders.append({
                "Date": dt_str,
                "Symbol": sym,
                "InstrumentKey": token_map.get(sym, ""),
                "Side": "SELL",
                "Shares": pos["shares"],
                "FillPx": round(exec_px, 2),
                "GrossValue": round(gross_val, 2),
                "ChargesAndSlippage": round(friction, 2),
                "NetValue": round(net_val, 2),
                "Reason": reason,
            })
            closed_trades.append({
                "Ticker": sym,
                "BuyDate": pos["buy_date"],
                "SellDate": dt_str,
                "DaysHeld": (dt - pd.to_datetime(pos["buy_date"])).days,
                "BuyPx": round(pos["buy_px"], 2),
                "SellPx": round(exec_px, 2),
                "Shares": pos["shares"],
                "NetPnL": round(net_pnl, 2),
                "ReturnPct": round((mult - 1.0) * 100, 2),
                "Multiple": round(mult, 2),
                "Reason": reason,
            })

        # ---------------------------------------------------
        # B. EXECUTE QUEUED BUYS AT TODAY'S OPEN
        # ---------------------------------------------------
        if pending_buys:
            held_val = sum(
                pos["shares"] * float(enriched[s].loc[dt, "Open"])
                if (s in enriched and dt in enriched[s].index)
                else pos["shares"] * float(pos.get("last_px", pos["buy_px"]))
                for s, pos in book.items()
            )
            total_nav = cash + held_val

            for pick in pending_buys:
                sym = pick["sym"]
                if sym in book or len(book) >= MAX_HOLDINGS:
                    continue
                df = enriched.get(sym)
                if df is None or dt not in df.index:
                    continue
                row = df.loc[dt]
                if bool(row["circuit_lock"]):
                    continue

                exec_px = float(row["Open"])
                alloc = min(
                    total_nav * SINGLE_STOCK_CAP,
                    cash * pick["weight"],
                    pick["adtv_20d"] * ADTV_PARTICIPATION_CAP,
                )
                if alloc < MIN_ALLOC or cash < alloc:
                    continue

                qty = int((alloc / (1.0 + ENTRY_FRICTION)) // exec_px)
                if qty <= 0:
                    continue

                gross_cost = qty * exec_px
                friction = gross_cost * ENTRY_FRICTION
                full_cost = gross_cost + friction
                if full_cost > cash:
                    continue

                cash -= full_cost
                total_friction += friction
                book[sym] = {
                    "instrument_key": token_map.get(sym, ""),
                    "shares": qty,
                    "buy_date": dt_str,
                    "buy_px": exec_px,
                    "high_watermark": exec_px,
                    "last_px": exec_px,
                    "total_cost": full_cost,
                }
                orders.append({
                    "Date": dt_str,
                    "Symbol": sym,
                    "InstrumentKey": token_map.get(sym, ""),
                    "Side": "BUY",
                    "Shares": qty,
                    "FillPx": round(exec_px, 2),
                    "GrossValue": round(gross_cost, 2),
                    "ChargesAndSlippage": round(friction, 2),
                    "NetValue": round(full_cost, 2),
                    "Reason": f"Month-End Alpha (Rank {pick['rank_pct']*100:.1f}%)",
                })
            pending_buys = []

        # ---------------------------------------------------
        # C. END-OF-DAY SIGNALS (QUEUE FOR NEXT TRADING DAY)
        # ---------------------------------------------------
        above_200 = 0
        eligible_200 = 0
        for df in enriched.values():
            if dt in df.index:
                r = df.loc[dt]
                if pd.notna(r["dma_200"]):
                    eligible_200 += 1
                    if r["Close"] > r["dma_200"]:
                        above_200 += 1
        breadth = (above_200 / eligible_200) if eligible_200 > 0 else 0.0

        # Update watermarks & check 25% trailing stop at close
        held_val_eod = 0.0
        for sym, pos in book.items():
            df = enriched.get(sym)
            if df is not None and dt in df.index:
                px = float(df.loc[dt, "Close"])
                pos["last_px"] = px
                pos["high_watermark"] = max(float(pos["high_watermark"]), px)
                if px <= float(pos["high_watermark"]) * (1.0 - TRAIL_STOP_DROP):
                    pending_sells[sym] = "25% Trailing Stop"
            held_val_eod += pos["shares"] * float(pos["last_px"])

        # Month-end rebalance signal generation (to fill next trading day open)
        if dt in month_ends:
            years_since_2023 = max(0, dt.year - 2023)
            adtv_cutoff = 30_000_000 * (1.18 ** years_since_2023)

            scored = []
            for sym, df in enriched.items():
                if dt not in df.index:
                    continue
                row = df.loc[dt]
                if (
                    pd.notna(row["adj_mom"])
                    and pd.notna(row["trend_score"])
                    and pd.notna(row["flow_score"])
                    and pd.notna(row["dma_200"])
                    and row["adtv_20d"] >= adtv_cutoff
                    and not bool(row["circuit_lock"])
                ):
                    scored.append({
                        "sym": sym,
                        "px": float(row["Close"]),
                        "dma_100": float(row["dma_100"]),
                        "dma_200": float(row["dma_200"]),
                        "adj_mom": float(row["adj_mom"]),
                        "trend_score": float(row["trend_score"]),
                        "flow_score": float(row["flow_score"]),
                        "vol_20d": float(row["vol_20d"]) if pd.notna(row["vol_20d"]) else 0.35,
                        "adtv_20d": float(row["adtv_20d"]),
                    })

            if len(scored) >= 30:
                sdf = pd.DataFrame(scored)
                sdf["r_mom"] = sdf["adj_mom"].rank(pct=True)
                sdf["r_trd"] = sdf["trend_score"].rank(pct=True)
                sdf["r_flw"] = sdf["flow_score"].rank(pct=True)
                sdf["alpha_score"] = 0.45 * sdf["r_mom"] + 0.30 * sdf["r_trd"] + 0.25 * sdf["r_flw"]
                sdf["rank_pct"] = sdf["alpha_score"].rank(pct=True)
                rank_lookup = sdf.set_index("sym").to_dict("index")

                for sym in list(book.keys()):
                    if sym in pending_sells:
                        continue
                    meta = rank_lookup.get(sym)
                    df = enriched.get(sym)
                    if df is None or dt not in df.index:
                        continue
                    row = df.loc[dt]
                    px = float(row["Close"])
                    weak_rank = (meta is None) or (meta["rank_pct"] < 0.65)
                    lost_100dma = pd.notna(row["dma_100"]) and (px < float(row["dma_100"]))
                    if weak_rank and lost_100dma:
                        pending_sells[sym] = "Rank <65% + <100DMA"

                projected_book_count = len(book) - len([s for s in pending_sells if s in book])
                slots_free = MAX_HOLDINGS - projected_book_count
                if slots_free > 0 and breadth >= BREADTH_ENTRY_FLOOR:
                    entries = sdf[
                        (~sdf["sym"].isin(book.keys()))
                        & (sdf["rank_pct"] >= 0.85)
                        & (sdf["px"] > sdf["dma_200"])
                    ].sort_values("alpha_score", ascending=False).head(slots_free)

                    if not entries.empty:
                        inv_vol = 1.0 / entries["vol_20d"].clip(lower=0.15)
                        weights = inv_vol / inv_vol.sum()
                        for idx, row_pick in entries.iterrows():
                            pending_buys.append({
                                "sym": row_pick["sym"],
                                "weight": float(weights.loc[idx]),
                                "adtv_20d": float(row_pick["adtv_20d"]),
                                "rank_pct": float(row_pick["rank_pct"]),
                            })

        nav_history.append({
            "Date": dt_str,
            "NAV": round(cash + held_val_eod, 2),
            "Cash": round(cash, 2),
            "Invested": round(held_val_eod, 2),
            "Positions": len(book),
            "BreadthPct": round(breadth * 100, 2),
        })

    # Export reports
    nav_df = pd.DataFrame(nav_history)
    trades_df = pd.DataFrame(closed_trades)
    orders_df = pd.DataFrame(orders)
    open_df = pd.DataFrame([{"Ticker": k, **v} for k, v in book.items()])

    nav_df.to_csv(os.path.join(REPORT_DIR, "nav_history.csv"), index=False)
    trades_df.to_csv(os.path.join(REPORT_DIR, "closed_trades.csv"), index=False)
    orders_df.to_csv(os.path.join(REPORT_DIR, "orders.csv"), index=False)
    open_df.to_csv(os.path.join(REPORT_DIR, "open_positions.csv"), index=False)

    summary = compute_metrics(nav_df, trades_df, total_friction, circuit_holds)
    with open(os.path.join(REPORT_DIR, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n================ BACKTEST SUMMARY ================")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("==================================================\n")


if __name__ == "__main__":
    t0 = time.time()
    access_token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    symbols = load_smallcap_symbols()
    token_map = map_upstox_equity_tokens(symbols)
    bars = fetch_all_candles(token_map, access_token, from_date=DATA_WARMUP_START)
    enriched = build_features(bars)
    run_backtest(enriched, token_map)
    print(f"[Done] Finished in {time.time() - t0:.1f}s.")
