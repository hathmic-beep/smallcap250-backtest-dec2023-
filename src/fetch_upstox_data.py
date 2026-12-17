import gzip
import io
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import pandas as pd
import requests

NSE_UNIVERSE_URL = "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv"
LOCAL_UNIVERSE_CSV = "ind_niftysmallcap250list.csv"
NSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"
UPSTOX_HIST_V3_BASE = "https://api.upstox.com/v3/historical-candle"


def load_smallcap_symbols() -> list[str]:
    """Loads Nifty Smallcap 250 symbols from local CSV or NSE archive."""
    if os.path.exists(LOCAL_UNIVERSE_CSV):
        df = pd.read_csv(LOCAL_UNIVERSE_CSV, encoding="utf-8-sig")
    else:
        headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.niftyindices.com/"}
        resp = requests.get(NSE_UNIVERSE_URL, headers=headers, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))

    df.columns = [str(c).strip() for c in df.columns]
    col = next((c for c in df.columns if c.lower() == "symbol"), None)
    if not col:
        raise KeyError(f"Could not find Symbol column. Found: {list(df.columns)}")

    syms = [str(s).strip().upper() for s in df[col].dropna().unique() if str(s).strip()]
    print(f"[Universe] Loaded {len(syms)} symbols.")
    return syms


def map_upstox_equity_tokens(symbols: list[str]) -> dict[str, str]:
    """Maps NSE trading symbols to Upstox instrument_key (NSE_EQ|INE...)."""
    print("[Instruments] Downloading Upstox NSE instrument master...")
    resp = requests.get(NSE_INSTRUMENTS_URL, timeout=30)
    resp.raise_for_status()
    with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
        idf = pd.read_csv(gz, low_memory=False)

    cols_lower = {str(c).strip().lower(): c for c in idf.columns}
    seg_col = cols_lower.get("segment")
    exch_col = cols_lower.get("exchange")
    itype_col = cols_lower.get("instrument_type")
    symbol_col = cols_lower.get("tradingsymbol") or cols_lower.get("trading_symbol")
    key_col = cols_lower.get("instrument_key") or cols_lower.get("instrument_token")

    if not symbol_col or not key_col:
        raise KeyError(f"Missing symbol/key columns. Available: {list(idf.columns)}")

    mask = pd.Series(True, index=idf.index)
    if seg_col and itype_col:
        mask = idf[seg_col].astype(str).str.upper().isin(["NSE_EQ", "NSE"]) & (
            idf[itype_col].astype(str).str.upper().isin(["EQ", "EQUITY"])
        )
    elif seg_col:
        mask = idf[seg_col].astype(str).str.upper().isin(["NSE_EQ", "NSE"])
    elif exch_col and itype_col:
        mask = idf[exch_col].astype(str).str.upper().isin(["NSE_EQ", "NSE"]) & (
            idf[itype_col].astype(str).str.upper().isin(["EQ", "EQUITY"])
        )

    eq_df = idf[mask].copy()
    eq_df[symbol_col] = eq_df[symbol_col].astype(str).str.strip().str.upper()

    mapping = (
        eq_df[eq_df[symbol_col].isin(set(symbols))]
        .drop_duplicates(subset=[symbol_col])
        .set_index(symbol_col)[key_col]
        .to_dict()
    )
    print(f"[Instruments] Mapped {len(mapping)} / {len(symbols)} symbols.")
    return mapping


def _fetch_single_symbol(
    sym: str,
    inst_key: str,
    access_token: str,
    from_date: str,
    to_date: str,
) -> tuple[str, pd.DataFrame | None]:
    headers = {"Authorization": f"Bearer {access_token}", "Accept": "application/json"}
    encoded_key = requests.utils.quote(inst_key, safe="")

    # Chunk into ~1,100-day blocks to stay comfortably inside Upstox V3 limits
    start_dt = pd.to_datetime(from_date)
    end_dt = pd.to_datetime(to_date)
    all_rows = []

    cur_end = end_dt
    while cur_end >= start_dt:
        cur_start = max(start_dt, cur_end - timedelta(days=1050))
        url = (
            f"{UPSTOX_HIST_V3_BASE}/{encoded_key}/days/1/"
            f"{cur_end.strftime('%Y-%m-%d')}/{cur_start.strftime('%Y-%m-%d')}"
        )
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200:
                candles = r.json().get("data", {}).get("candles", [])
                for c in candles:
                    if len(c) >= 6:
                        all_rows.append({
                            "Date": pd.to_datetime(c[0]).tz_localize(None).normalize(),
                            "Open": float(c[1]),
                            "High": float(c[2]),
                            "Low": float(c[3]),
                            "Close": float(c[4]),
                            "Volume": float(c[5]),
                        })
        except Exception:
            pass
        cur_end = cur_start - timedelta(days=1)

    if len(all_rows) < 260:
        return sym, None

    df = pd.DataFrame(all_rows).dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").set_index("Date")
    if len(df) < 260:
        return sym, None
    return sym, df


def fetch_all_candles(
    token_map: dict[str, str],
    access_token: str,
    from_date: str = "2022-08-01",
    to_date: str | None = None,
    max_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    if not access_token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN is missing.")
    if to_date is None:
        to_date = datetime.utcnow().strftime("%Y-%m-%d")

    print(f"[Data] Fetching daily candles from {from_date} to {to_date} for {len(token_map)} symbols...")
    results: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_fetch_single_symbol, sym, key, access_token, from_date, to_date): sym
            for sym, key in token_map.items()
        }
        for fut in as_completed(futures):
            sym, df = fut.result()
            if df is not None:
                results[sym] = df

    print(f"[Data] Ready with {len(results)} symbols having >= 260 daily bars.")
    return results
