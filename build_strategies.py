import os
import re
import math
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import pandas as pd

# =========================
# CONSTANTS / CONFIG
# =========================
EXCH_DEFAULT = "NSE"        # Always NSE
PRODUCT_DEFAULT = "NRML"    # Always NRML
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "4OUTPUT.csv")
CSV_SEP = ";"               # Match your input files

# Fixed option TGT/SL
OPT_TGT = 15
OPT_SL  = 10

# Turn OFF standalone futures completely
INCLUDE_STANDALONE_FUTURES = False

# Strict mapping: your six SIGNAL values only
SIGNAL_TO_TREND = {
    "STRONG-SELL":   "Strong Bearish",
    "MODERATE-SELL": "Moderate Bearish",
    "SIDEWAY":       "Sideways",
    "EVENT":         "Bullish (Event)",
    "STRONG-BULL":   "Strong Bullish",
    "MODERATE-BULL": "Moderate Bullish",
}

# Strategies per TREND (exact names)
TREND_TO_STRATEGIES = {
    "Strong Bullish": [
        # "Future Long",  # disabled via INCLUDE_STANDALONE_FUTURES
        "Ratio Spread CE (2:1)",
        "Bull Call Spread",
        "Naked CE Buy",
    ],
    "Moderate Bullish": [
        "Long Collar",     # (Fut Buy + Buy ATM PE + Sell OTM CE)
        "Covered Call",    # (Fut Buy + Sell OTM CE)
        "Bull Put Ladder", # (Sell ATM PE + Buy OTM PE + Buy Deep OTM PE)
        "Bull Put Spread", # (Sell ATM PE + Buy OTM PE)
    ],
    "Bullish (Event)": [
        "Long Straddle",
        "Long Strangle",
        "Long Iron Butterfly",
        "Long Iron Condor",
    ],
    "Sideways": [
        "Short Straddle",
        "Short Strangle",
        "Short Iron Butterfly",
        "Short Iron Condor",
    ],
    "Strong Bearish": [
        # "Future Sell",  # disabled via INCLUDE_STANDALONE_FUTURES
        "Naked PE Buy",
        "Bear Put Spread",
        "Ratio Spread PE (2:1)",
    ],
    "Moderate Bearish": [
        "Covered Put",     # (Fut Sell + Sell OTM PE)
        "Short Collar",    # (Fut Sell + Buy ATM CE + Sell OTM PE)
        "Bear Call Spread",
        "Bear Call Ladder",
    ],
}

OTM_STEPS = 1
DEEP_OTM_STEPS = 2

# Option symbol parser: e.g., IGL25AUG200PE or NIFTY29AUG2444500CE
opt_pat = re.compile(
    r"^(?P<und>[A-Za-z0-9_]+?)(?P<exp>\d{2}[A-Z]{3}\d{2}|\d{2}[A-Z]{3}|\d{1,2}[A-Z]{3}\d{2}|[A-Z]{3}\d{2}|[A-Z]{3})?(?P<strike>\d+)?(?P<cp>CE|PE)$"
)

# =========================
# HELPERS
# =========================
def parse_option_symbol(scrip: str) -> Optional[Dict]:
    """Parse an option symbol: 'UNDERLYING[EXP]STRIKE(CE|PE)'. Return parts or None."""
    s = scrip.replace("-", "").replace("_", "")
    m = opt_pat.match(s)
    if not m:
        return None
    d = m.groupdict()
    try:
        strike = int(d.get("strike") or 0)
    except Exception:
        strike = 0
    return {
        "und": (d.get("und") or "").upper(),
        "exp": (d.get("exp") or "").upper(),
        "strike": strike,
        "cp": (d.get("cp") or "").upper(),
    }

def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Uppercase and trim column names and string cells."""
    df.columns = [c.strip().upper() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df

def read_inputs(
    f1="1INPUT-RECENT-SIGNAL.csv",
    f2="2INPUT-ATMOTM-LTP.csv",
    f3="3INPUT-FUTURE-CMP.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the three input CSVs (semicolon separated) from the script folder."""
    base = os.path.dirname(__file__)
    p1 = os.path.join(base, f1)
    p2 = os.path.join(base, f2)
    p3 = os.path.join(base, f3)

    df1 = pd.read_csv(p1, sep=CSV_SEP, engine="python")
    df2 = pd.read_csv(p2, sep=CSV_SEP, engine="python")
    df3 = pd.read_csv(p3, sep=CSV_SEP, engine="python")

    df1, df2, df3 = normalize_cols(df1), normalize_cols(df2), normalize_cols(df3)

    df1 = df1[[c for c in ["SCRIP","SIGNAL","TP","TGT","SL","LOTSIZE"] if c in df1.columns]].copy()
    df2 = df2[[c for c in ["SCRIP","CLOSE"] if c in df2.columns]].copy()
    df3 = df3[[c for c in ["SCRIP","SCRIP-FUT","CLOSE"] if c in df3.columns]].copy()

    for col in ["TP","TGT","SL","LOTSIZE"]:
        if col in df1.columns:
            df1[col] = pd.to_numeric(df1[col], errors="coerce")
    if "CLOSE" in df2.columns:
        df2["CLOSE"] = pd.to_numeric(df2["CLOSE"], errors="coerce")
    if "CLOSE" in df3.columns:
        df3["CLOSE"] = pd.to_numeric(df3["CLOSE"], errors="coerce")

    return df1, df2, df3

def build_option_lookup(df2: pd.DataFrame):
    """
    Build per-underlying option chain view, infer strike steps, and collect expiries.
    Returns:
      by_und: dict[UNDERLYING] -> DataFrame(RAW,UNDERLYING,EXP,STRIKE,CP,CLOSE)
      strike_steps: dict[UNDERLYING] -> int step
      expiries_by_und: dict[UNDERLYING] -> list[str] expiries sorted by frequency
    """
    parsed = []
    for _, r in df2.iterrows():
        meta = parse_option_symbol(r["SCRIP"])
        if not meta:
            continue
        parsed.append({
            "RAW": r["SCRIP"],
            "UNDERLYING": meta["und"],
            "EXP": meta["exp"],
            "STRIKE": meta["strike"],
            "CP": meta["cp"],
            "CLOSE": r.get("CLOSE", None),
        })
    optdf = pd.DataFrame(parsed)
    by_und: Dict[str, pd.DataFrame] = {}
    strike_steps: Dict[str, int] = {}
    expiries_by_und: Dict[str, List[str]] = {}

    if optdf.empty:
        return by_und, strike_steps, expiries_by_und

    for und, g in optdf.groupby("UNDERLYING"):
        g = g.sort_values(["EXP", "STRIKE"]).reset_index(drop=True)
        by_und[und] = g

        diffs = g["STRIKE"].dropna().astype(int).sort_values().diff().dropna()
        step = int(diffs.mode().iloc[0]) if not diffs.empty else 1
        if step <= 0:
            step = 1
        strike_steps[und] = step

        exp_counts = g["EXP"].value_counts()
        expiries_by_und[und] = exp_counts.index.tolist() if not exp_counts.empty else [""]

    return by_und, strike_steps, expiries_by_und

def infer_trend_from_signal(signal_raw: str) -> str:
    """Map your six SIGNAL variants to TREND (case/spacing/hyphen tolerant)."""
    s = re.sub(r"[^A-Z-]", "", str(signal_raw).upper())
    for k, v in SIGNAL_TO_TREND.items():
        if s.replace("_","-").replace(" ","-") == k or s.replace("-","") == k.replace("-",""):
            return v
    if "STRONGSELL"   in s.replace("-",""): return "Strong Bearish"
    if "MODERATESELL" in s.replace("-",""): return "Moderate Bearish"
    if "SIDEWAY"      in s:                 return "Sideways"
    if "EVENT"        in s:                 return "Bullish (Event)"
    if "STRONGBULL"   in s.replace("-",""): return "Strong Bullish"
    if "MODERATEBULL" in s.replace("-",""): return "Moderate Bullish"
    return "Moderate Bullish"

def nearest_strike(g: pd.DataFrame, anchor_price: float, exp: str) -> int:
    """ATM strike = available strike closest to anchor_price in given expiry (or all if exp empty)."""
    gg = g[g["EXP"] == exp] if exp else g
    if gg.empty:
        gg = g
    idx = (gg["STRIKE"] - anchor_price).abs().idxmin()
    return int(gg.loc[idx, "STRIKE"])

def _strike_exists(g: pd.DataFrame, exp: str, strike: int, cp: str) -> bool:
    gg = g[g["EXP"] == exp] if exp else g
    return not gg[(gg["STRIKE"] == strike) & (gg["CP"] == cp)].empty

def find_nearest_available_strike(
    g: pd.DataFrame, exp: str, start_strike: int, direction: str, step_size: int, max_hops: int = 20
) -> Optional[int]:
    """
    If the desired strike isn't present at a given expiry, walk to the nearest
    available strike on the required side (direction: 'UP' or 'DOWN').
    """
    if g is None or g.empty:
        return None
    gg = g[g["EXP"] == exp] if exp else g
    if gg.empty:
        gg = g
    strikes = set(gg["STRIKE"].dropna().astype(int).tolist())
    if start_strike in strikes:
        return start_strike
    if direction == "UP":
        for i in range(1, max_hops + 1):
            cand = start_strike + i * step_size
            if cand in strikes:
                return cand
    else:
        for i in range(1, max_hops + 1):
            cand = start_strike - i * step_size
            if cand in strikes:
                return cand
    return None

def get_option(g: pd.DataFrame, exp: str, strike: int, cp: str) -> Tuple[str, Optional[float]]:
    """Return (symbol, CLOSE) for exp/strike/cp or ("", None) if not found."""
    if g is None or g.empty:
        return "", None
    gg = g if not exp else g[g["EXP"] == exp]
    row = gg[(gg["STRIKE"] == strike) & (gg["CP"] == cp)]
    if row.empty:
        return "", None
    row = row.iloc[0]
    return row["RAW"], (None if pd.isna(row["CLOSE"]) else float(row["CLOSE"]))

def emit_leg(
    rows: List[Dict],
    seen_keys: set,
    *,
    signal: str,
    scrip: str,
    price: Optional[float],
    lotsize,
    tgt,
    sl,
    strategy: str,
    qnty: int,
    trend: str,
    exch: str = EXCH_DEFAULT,
    product: str = PRODUCT_DEFAULT,
) -> None:
    """Append one trade leg, de-duplicating on (SCRIP, STRATEGY, SIGNAL) per input row."""
    key = (scrip, strategy, signal)
    if key in seen_keys:
        return
    seen_keys.add(key)
    out_price = "" if (price is None or (isinstance(price, float) and math.isnan(price))) else round(float(price), 2)
    rows.append({
        "SIGNAL": signal.upper(),
        "EXCH": exch,
        "PRODUCT": product,
        "SCRIP": scrip,
        "PRICE": out_price,
        "LOTSIZE": lotsize,
        "TGT": tgt,
        "SL": sl,
        "STRATEGY": strategy,
        "QNTY": qnty,
        "TREND": trend
    })

# ========= ALL-OR-NOTHING OPTION BUILDER =========
def prepare_option_legs(
    *,
    g: pd.DataFrame,
    expiries: List[str],
    tp_anchor: float,
    step: int,
    legs: List[Tuple[str, str, int, int]],  # (BUY/SELL, CE/PE, offset_steps, qnty)
) -> Optional[Tuple[str, Dict[Tuple[str, str, int, int], Tuple[str, float]]]]:
    """
    Prepare all option legs for a strategy. Returns the chosen expiry and a dict mapping each
    leg spec to (symbol, price). If any leg cannot be resolved, returns None.
    """
    if g is None or g.empty or pd.isna(tp_anchor):
        return None
    exp_candidates = expiries if expiries else [""]

    for exp in exp_candidates:
        try:
            atm = nearest_strike(g, float(tp_anchor), exp)
        except Exception:
            continue

        resolved_strikes: Dict[Tuple[str, str, int, int], int] = {}
        ok = True
        for sig, cp, off, qnty in legs:
            desired = atm + (off * step)
            if off == 0:
                if not _strike_exists(g, exp, desired, cp):
                    ok = False; break
                strike = desired
            else:
                direction = "UP" if (cp == "CE" and off > 0) else "DOWN" if (cp == "PE" and off < 0) else None
                if direction is None:
                    ok = False; break
                strike = find_nearest_available_strike(g, exp, desired, direction, step)
                if strike is None:
                    ok = False; break
            resolved_strikes[(sig, cp, off, qnty)] = strike

        if not ok:
            continue

        prepared: Dict[Tuple[str, str, int, int], Tuple[str, float]] = {}
        for spec, strike in resolved_strikes.items():
            sig, cp, off, qnty = spec
            sym, pr = get_option(g, exp, strike, cp)
            if not sym or pr is None:
                prepared = {}
                ok = False
                break
            prepared[spec] = (sym, pr)

        if ok and prepared:
            return exp, prepared

    return None

def emit_option_strategy_all_or_nothing(
    rows: List[Dict],
    seen_keys: set,
    *,
    g: pd.DataFrame,
    expiries: List[str],
    tp_anchor: float,
    step: int,
    lotsize,
    trend: str,
    strategy_name: str,
    legs: List[Tuple[str, str, int, int]],  # (BUY/SELL, CE/PE, offset_steps, qnty)
) -> bool:
    """
    Build & emit an options strategy only if **all** legs exist at a single expiry.
    PRICE from File-2 CLOSE. TGT/SL for options are fixed to 15 / 10.
    """
    prep = prepare_option_legs(g=g, expiries=expiries, tp_anchor=tp_anchor, step=step, legs=legs)
    if prep is None:
        return False

    _, prepared = prep
    for (sig, cp, off, qnty), (sym, pr) in prepared.items():
        emit_leg(rows, seen_keys, signal=sig, scrip=sym, price=pr,
                 lotsize=lotsize, tgt=OPT_TGT, sl=OPT_SL, strategy=strategy_name,
                 qnty=qnty, trend=trend)
    return True

def add_futures_leg_for_combo(
    rows: List[Dict],
    seen_keys: set,
    *,
    fut_symbol: str,
    fut_close: float,
    lotsize,
    trend: str,
    strategy_name: str,
    is_buy: bool,
):
    """Add the futures leg for a combo, labeled with the combo's name, using ±5%/±4%."""
    if not fut_symbol or pd.isna(fut_close):
        return
    if is_buy:
        tgt = round(float(fut_close) * 1.05, 2)
        sl  = round(float(fut_close) * 0.96, 2)
        emit_leg(rows, seen_keys, signal="BUY", scrip=fut_symbol, price=fut_close,
                 lotsize=lotsize, tgt=tgt, sl=sl, strategy=strategy_name, qnty=1, trend=trend)
    else:
        tgt = round(float(fut_close) * 0.95, 2)
        sl  = round(float(fut_close) * 1.04, 2)
        emit_leg(rows, seen_keys, signal="SELL", scrip=fut_symbol, price=fut_close,
                 lotsize=lotsize, tgt=tgt, sl=sl, strategy=strategy_name, qnty=1, trend=trend)

# =========================
# MAIN
# =========================
def main():
    """
    Full pipeline (standalone futures disabled):
    - Read inputs
    - Build option lookup, strike steps, and expiries
    - Map SIGNAL -> TREND
    - For each File-1 row:
        * Compute ATM from TP
        * Build ALL strategies of that TREND
          - Options: PRICE from File-2 CLOSE; TGT/SL = 15/10 (fixed)
          - Futures:
              Standalone rows are disabled
              Combos: futures leg **only if** options legs succeeded, labeled with combo name
        * Avoid duplicates per row
    - Global de-dup & write semicolon CSV next to the script
    """
    df1, df2, df3 = read_inputs()

    by_und, strike_steps, expiries_by_und = build_option_lookup(df2)

    # FUT map: underlying -> (future symbol, fut close)
    fut_map: Dict[str, Tuple[str, float]] = {}
    for _, r in df3.iterrows():
        und = r.get("SCRIP", "")
        if und:
            fut_map[und.upper()] = (
                r.get("SCRIP-FUT", ""),
                r.get("CLOSE", float("nan")),
            )

    rows: List[Dict] = []

    for _, r in df1.iterrows():
        und = str(r.get("SCRIP", "")).upper()
        signal_raw = str(r.get("SIGNAL", ""))
        lotsize = r.get("LOTSIZE", "")
        tp = r.get("TP", float("nan"))

        trend = infer_trend_from_signal(signal_raw)
        g = by_und.get(und)
        step = strike_steps.get(und, 1)
        expiries = expiries_by_und.get(und, [""])

        fut_symbol, fut_close = fut_map.get(und, ("", float("nan")))

        # per-row de-dupe set
        seen_keys = set()

        # --- Emit strategies for this TREND ---
        for strat in TREND_TO_STRATEGIES.get(trend, []):
            # ---------- STRONG BULLISH (no standalone futures) ----------
            if strat == "Ratio Spread CE (2:1)":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Ratio Spread CE (2:1)",
                    legs=[("BUY","CE",0,2), ("SELL","CE",+OTM_STEPS,1)]
                )
            elif strat == "Bull Call Spread":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Bull Call Spread",
                    legs=[("BUY","CE",0,1), ("SELL","CE",+OTM_STEPS,1)]
                )
            elif strat == "Naked CE Buy":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Naked CE Buy",
                    legs=[("BUY","CE",0,1)]
                )

            # ---------- MODERATE BULLISH ----------
            elif strat == "Long Collar":
                ok = emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Long Collar",
                    legs=[("BUY","PE",0,1), ("SELL","CE",+OTM_STEPS,1)]
                )
                if ok and fut_symbol and pd.notna(fut_close):
                    add_futures_leg_for_combo(rows, seen_keys, fut_symbol=fut_symbol, fut_close=fut_close,
                                              lotsize=lotsize, trend=trend, strategy_name="Long Collar", is_buy=True)
            elif strat == "Covered Call":
                ok = emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Covered Call",
                    legs=[("SELL","CE",+OTM_STEPS,1)]
                )
                if ok and fut_symbol and pd.notna(fut_close):
                    add_futures_leg_for_combo(rows, seen_keys, fut_symbol=fut_symbol, fut_close=fut_close,
                                              lotsize=lotsize, trend=trend, strategy_name="Covered Call", is_buy=True)
            elif strat == "Bull Put Ladder":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Bull Put Ladder",
                    legs=[("SELL","PE",0,1), ("BUY","PE",-OTM_STEPS,1), ("BUY","PE",-DEEP_OTM_STEPS,1)]
                )
            elif strat == "Bull Put Spread":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Bull Put Spread",
                    legs=[("SELL","PE",0,1), ("BUY","PE",-OTM_STEPS,1)]
                )

            # ---------- BULLISH (EVENT) ----------
            elif strat == "Long Straddle":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Long Straddle",
                    legs=[("BUY","CE",0,1), ("BUY","PE",0,1)]
                )
            elif strat == "Long Strangle":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Long Strangle",
                    legs=[("BUY","CE",+OTM_STEPS,1), ("BUY","PE",-OTM_STEPS,1)]
                )
            elif strat == "Long Iron Butterfly":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Long Iron Butterfly",
                    legs=[("BUY","CE",0,1), ("BUY","PE",0,1), ("SELL","CE",+OTM_STEPS,1), ("SELL","PE",-OTM_STEPS,1)]
                )
            elif strat == "Long Iron Condor":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Long Iron Condor",
                    legs=[("BUY","CE",+OTM_STEPS,1), ("BUY","PE",-OTM_STEPS,1),
                          ("SELL","CE",+DEEP_OTM_STEPS,1), ("SELL","PE",-DEEP_OTM_STEPS,1)]
                )

            # ---------- SIDEWAYS ----------
            elif strat == "Short Straddle":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Short Straddle",
                    legs=[("SELL","CE",0,1), ("SELL","PE",0,1)]
                )
            elif strat == "Short Strangle":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Short Strangle",
                    legs=[("SELL","CE",+OTM_STEPS,1), ("SELL","PE",-OTM_STEPS,1)]
                )
            elif strat == "Short Iron Butterfly":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Short Iron Butterfly",
                    legs=[("SELL","CE",0,1), ("SELL","PE",0,1), ("BUY","CE",+OTM_STEPS,1), ("BUY","PE",-OTM_STEPS,1)]
                )
            elif strat == "Short Iron Condor":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Short Iron Condor",
                    legs=[("SELL","CE",+OTM_STEPS,1), ("SELL","PE",-OTM_STEPS,1),
                          ("BUY","CE",+DEEP_OTM_STEPS,1), ("BUY","PE",-DEEP_OTM_STEPS,1)]
                )

            # ---------- STRONG BEARISH ----------
            elif strat == "Naked PE Buy":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Naked PE Buy",
                    legs=[("BUY","PE",0,1)]
                )
            elif strat == "Bear Put Spread":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Bear Put Spread",
                    legs=[("BUY","PE",0,1), ("SELL","PE",-OTM_STEPS,1)]
                )
            elif strat == "Ratio Spread PE (2:1)":
                emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Ratio Spread PE (2:1)",
                    legs=[("BUY","PE",0,2), ("SELL","PE",-OTM_STEPS,1)]
                )

            # ---------- MODERATE BEARISH ----------
            elif strat == "Covered Put":
                ok = emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Covered Put",
                    legs=[("SELL","PE",-OTM_STEPS,1)]
                )
                if ok and fut_symbol and pd.notna(fut_close):
                    add_futures_leg_for_combo(rows, seen_keys, fut_symbol=fut_symbol, fut_close=fut_close,
                                              lotsize=lotsize, trend=trend, strategy_name="Covered Put", is_buy=False)
            elif strat == "Short Collar":
                ok = emit_option_strategy_all_or_nothing(
                    rows, seen_keys, g=g, expiries=expiries, tp_anchor=tp, step=step,
                    lotsize=lotsize, trend=trend, strategy_name="Short Collar",
                    legs=[("BUY","CE",0,1), ("SELL","PE",-OTM_STEPS,1)]
                )
                if ok and fut_symbol and pd.notna(fut_close):
                    add_futures_leg_for_combo(rows, seen_keys, fut_symbol=fut_symbol, fut_close=fut_close,
                                              lotsize=lotsize, trend=trend, strategy_name="Short Collar", is_buy=False)

    # Output
    out_df = pd.DataFrame(rows, columns=[
        "SIGNAL","EXCH","PRODUCT","SCRIP","PRICE","LOTSIZE","TGT","SL","STRATEGY","QNTY","TREND"
    ])

    # Global de-dup
    out_df.drop_duplicates(subset=["SIGNAL","EXCH","PRODUCT","SCRIP","STRATEGY","QNTY","TREND"], inplace=True)

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_PATH, sep=CSV_SEP, index=False)
    print(f"Generated {len(out_df)} legs -> {OUTPUT_PATH}")

if __name__ == "__main__":
    main()