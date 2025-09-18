
import re
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------------------------------------------------
# Optional: console-friendly display if not running in notebook
# ------------------------------------------------------------
try:
    from caas_jupyter_tools import display_dataframe_to_user  # type: ignore
except ImportError:  # Running locally (non-Notebook)
    def display_dataframe_to_user(title: str, df: pd.DataFrame):  # minimal shim
        print(f"\n{title}\n{'=' * len(title)}")
        with pd.option_context("display.max_rows", 200, "display.max_columns", None):
            print(df)

# ------------------------------------------------------------
# Data directory (current script folder or CWD fallback)
# ------------------------------------------------------------
try:
    DATA_DIR = Path(__file__).parent
except NameError:
    DATA_DIR = Path.cwd()

# ------------------------------------------------------------
# Inputs (semicolon-separated CSVs)
# ------------------------------------------------------------
FUTURES_CSV   = DATA_DIR / "3INPUT-FUTURE-CMP.csv"
SIGNALS_CSV   = DATA_DIR / "4OUTPUT.csv"
LADDER_CSV    = DATA_DIR / "ZERODHA-ALLSCRIP.csv"   # NEW: authoritative price ladder
OUT_DIR       = DATA_DIR

# ------------------------------------------------------------
# Load / clean
# ------------------------------------------------------------
futures = pd.read_csv(FUTURES_CSV, sep=";", engine="python")
strategies = pd.read_csv(SIGNALS_CSV, sep=";", engine="python")
futures.columns = [c.strip() for c in futures.columns]
strategies.columns = [c.strip() for c in strategies.columns]
for c in ["SCRIP", "STRATEGY", "SIGNAL"]:
    if c in strategies.columns:
        strategies[c] = strategies[c].astype(str).str.strip()

# ------------------------------------------------------------
# Symbol normalization (extend map if you have aliases)
# ------------------------------------------------------------
NORMALIZE_MAP = {
    # Example: "SBI": "SBIN"
}

def normalize_symbol(sym: str) -> str:
    if sym is None:
        return ""
    s = str(sym).strip().upper()
    return NORMALIZE_MAP.get(s, s)

# ------------------------------------------------------------
# Parse option code like SBIN26SEP820PE or NIFTY25SEP24500PE
# ------------------------------------------------------------
def parse_option_code(code: str):
    code = str(code).strip().upper()
    m = re.match(r"^([A-Z0-9]+?)(\d{1,2}[A-Z]{3})(\d+(?:\.\d+)?)(PE|CE)$", code)
    if m:
        u, exp, strike, typ = m.groups()
        return normalize_symbol(u), exp, float(strike), typ
    m2 = re.match(r"^([A-Z0-9]+?)(\d+(?:\.\d+)?)(PE|CE)$", code)
    if m2:
        u, strike, typ = m2.groups()
        return normalize_symbol(u), None, float(strike), typ
    return None, None, None, None

# ------------------------------------------------------------
# Futures spot (latest CLOSE per underlying)
# ------------------------------------------------------------
def latest_spot(underlying: str):
    df = futures.loc[futures["SCRIP"].astype(str).map(normalize_symbol) == normalize_symbol(underlying)]
    if df.empty:
        return None
    if "CLOSE" not in df.columns:
        raise ValueError("3INPUT-FUTURE-CMP.csv must contain 'CLOSE' column")
    return float(df["CLOSE"].iloc[-1])

# ------------------------------------------------------------
# Ladder loader / detector (ZERODHA-ALLSCRIP.csv)
# Supports either:
#  (a) per-symbol ladder: columns like [SCRIP, PRICE], or
#  (b) global ladder: a single numeric column (e.g., PRICE)
# ------------------------------------------------------------
ladder_df = pd.read_csv(LADDER_CSV)
ladder_df.columns = [c.strip() for c in ladder_df.columns]

def detect_ladder_columns(df: pd.DataFrame):
    cols = {c.lower(): c for c in df.columns}
    sym_candidates = ["underlying", "symbol", "scrip", "name"]
    price_candidates = ["price", "strike", "level", "tick", "ladder"]
    sym_col = next((cols[c] for c in sym_candidates if c in cols), None)
    price_col = next((cols[c] for c in price_candidates if c in cols), None)
    if price_col is None and len(df.columns) == 1:
        price_col = df.columns[0]
    return sym_col, price_col

LADDER_SYM_COL, LADDER_PRICE_COL = detect_ladder_columns(ladder_df)
if LADDER_PRICE_COL is None:
    raise ValueError("Could not detect a price column in ZERODHA-ALLSCRIP.csv. Add a numeric 'Price'.")

if LADDER_SYM_COL is not None:
    ladder_df[LADDER_SYM_COL] = ladder_df[LADDER_SYM_COL].astype(str).map(normalize_symbol)

def get_symbol_ladder(symbol: str):
    if LADDER_SYM_COL is None:
        # global ladder
        vals = pd.to_numeric(ladder_df[LADDER_PRICE_COL], errors="coerce").dropna().unique().tolist()
    else:
        flt = ladder_df[LADDER_SYM_COL].astype(str).map(normalize_symbol) == normalize_symbol(symbol)
        vals = pd.to_numeric(ladder_df.loc[flt, LADDER_PRICE_COL], errors="coerce").dropna().unique().tolist()
    vals = sorted(set(vals))
    return vals

# ------------------------------------------------------------
# Bracket & select prices strictly from ladder
# Rule:
#  - Find lower <= spot <= upper on ladder.
#  - UP 10 starts at upper (include it).
#  - DOWN 10 starts one step below lower (skip lower).
#  - If strikes/breakeven are outside, extend using ladder values (no synthetic points).
# ------------------------------------------------------------
def bracket_on_ladder(ladder, spot):
    if not ladder:
        return None, None, -1, -1
    arr = np.array(ladder, dtype=float)
    upper_idx = int(np.searchsorted(arr, spot, side="left"))
    if upper_idx == len(arr):  # spot above max
        lower_idx = len(arr) - 1
        return arr[lower_idx], None, lower_idx, -1
    if arr[upper_idx] == spot:
        return arr[upper_idx], arr[upper_idx], upper_idx, upper_idx
    lower_idx = upper_idx - 1
    lower_val = arr[lower_idx] if lower_idx >= 0 else None
    return lower_val, arr[upper_idx], lower_idx, upper_idx

def select_prices_from_ladder(ladder, spot, k1, k2, breakeven, up_count=10, down_count=10):
    if not ladder:
        return []
    lower, upper, li, ui = bracket_on_ladder(ladder, spot)
    selected = []

    # UP sequence from upper (include upper)
    if upper is not None and ui >= 0:
        selected.extend(ladder[ui: ui + up_count])

    # DOWN sequence from one below lower (skip lower itself)
    if lower is not None and li > 0:
        start = li - 1
        down_vals = list(reversed(ladder[max(0, start - down_count + 1): start + 1]))
        selected.extend(down_vals)

    # Fallback if selection is empty (spot outside ladder range): take a window around closest ladder point
    if not selected:
        arr = np.array(ladder, dtype=float)
        anchor = int(np.argmin(np.abs(arr - spot)))
        lo = max(0, anchor - down_count)
        hi = min(len(arr), anchor + up_count)
        selected = ladder[lo:hi]

    selected = sorted(set(float(x) for x in selected))

    # Ensure K1/K2/breakeven are within min..max by extending with ladder values
    def extend_to_cover(values, ladder_vals, keys):
        if not values or not ladder_vals:
            return values
        keys = [float(v) for v in keys if v is not None and not (isinstance(v, float) and math.isnan(v))]
        if not keys:
            return values
        lo, hi = min(values), max(values)
        min_key, max_key = min(keys), max(keys)
        # Extend downward
        while min_key < lo:
            if lo not in ladder_vals:
                break
            idx = ladder_vals.index(lo)
            if idx == 0:
                break
            lo = ladder_vals[idx - 1]
            values.append(lo)
        # Extend upward
        while max_key > hi:
            if hi not in ladder_vals:
                break
            idx = ladder_vals.index(hi)
            if idx == len(ladder_vals) - 1:
                break
            hi = ladder_vals[idx + 1]
            values.append(hi)
        return sorted(set(values))

    keys = [k1, k2] + ([breakeven] if breakeven is not None else [])
    selected = extend_to_cover(selected, ladder, keys)
    return selected

# ------------------------------------------------------------
# Payoff math (per-unit points, no lot scaling)
# ------------------------------------------------------------
def payoff_per_unit(S, K1, K2, debit, credit):
    long_iv = np.maximum(K1 - S, 0.0)
    short_iv = np.maximum(K2 - S, 0.0)
    long_pay = long_iv - debit
    short_pay = credit - short_iv
    strat = long_pay + short_pay
    return long_iv, short_iv, long_pay, short_pay, strat

def summary_stats(K1, K2, debit, credit):
    spread = K1 - K2
    net = credit - debit  # positive = net credit, negative = net debit
    net_type = "Credit" if net > 0 else ("Even" if abs(net) < 1e-12 else "Debit")
    if net < 0:
        breakeven = K1 - (debit - credit)
        max_profit = spread - (debit - credit)
        max_loss = (debit - credit)
    else:
        breakeven = None
        max_profit = spread + net
        max_loss = 0.0
    return spread, net, net_type, breakeven, max_profit, max_loss

# ------------------------------------------------------------
# Build Bear Put Spreads and generate outputs
# ------------------------------------------------------------
bps = strategies[strategies["STRATEGY"].str.strip().str.lower() == "bear put spread"].copy()
if bps.empty:
    print("No 'Bear Put Spread' rows found in 4OUTPUT.csv")
    exit(0)

parsed = bps["SCRIP"].apply(parse_option_code).tolist()
bps[["underlying", "expiry", "strike", "type"]] = pd.DataFrame(parsed, index=bps.index)
bps = bps[bps["type"] == "PE"].copy()

artifacts = []

for (u, exp), g in bps.groupby(["underlying", "expiry"], dropna=False):
    if u is None:
        continue
    # Pair BUY PE (higher strike) with SELL PE (lower strike)
    buys = g[g["SIGNAL"].str.upper() == "BUY"].sort_values("strike", ascending=False)
    sells = g[g["SIGNAL"].str.upper() == "SELL"].sort_values("strike", ascending=True)
    used = set()
    pairs = []
    for bi, brow in buys.iterrows():
        for si, srow in sells.iterrows():
            if si in used:
                continue
            if srow["strike"] < brow["strike"]:
                used.add(si)
                pairs.append((brow, srow))
                break
    if not pairs:
        continue

    # Spot & ladder for this symbol
    spot = latest_spot(u)
    ladder_vals = get_symbol_ladder(u)
    if not ladder_vals:
        # Fallback: synthesize ladder ONLY from strikes of this underlying in strategies
        parsed_all = strategies['SCRIP'].apply(parse_option_code)
        underlying_strikes = sorted({t[2] for t in parsed_all if t[0] == u and t[2] is not None})
        if underlying_strikes:
            # Infer step size (smallest positive diff) else default 5 for > 100, else 1
            if len(underlying_strikes) >= 2:
                diffs = sorted({round(underlying_strikes[i+1]-underlying_strikes[i], 2)
                                for i in range(len(underlying_strikes)-1)
                                if underlying_strikes[i+1] > underlying_strikes[i]})
                step = diffs[0] if diffs else (5 if underlying_strikes[-1] > 100 else 1)
            else:
                step = 5 if underlying_strikes[0] > 100 else 1
            lo = underlying_strikes[0] - 5*step
            hi = underlying_strikes[-1] + 5*step
            ladder_vals = [round(x,2) for x in np.arange(lo, hi+step, step) if x > 0]
            print(f"No ladder values for {u} in {LADDER_CSV.name}; synthesized ladder with step {step} ({len(ladder_vals)} levels).")
        else:
            print(f"No ladder values for {u} in {LADDER_CSV.name} and no strikes in strategies; skipping.")
            continue

    for idx, (buy, sell) in enumerate(pairs, start=1):
        K1 = float(buy["strike"])
        K2 = float(sell["strike"])
        debit = float(buy["PRICE"])
        credit = float(sell["PRICE"])
        # Ensure K1 is the higher strike (long put) for consistent formula usage
        if K2 > K1:
            K1, K2, debit, credit, buy, sell = K2, K1, credit, debit, sell, buy

        spread, net, net_type, breakeven, max_profit, max_loss = summary_stats(K1, K2, debit, credit)

        # Select ladder prices per rule (10 up from upper, 10 down skipping lower)
        anchor = K1 if (spot is None or math.isnan(spot)) else float(spot)
        prices = select_prices_from_ladder(ladder_vals, anchor, K1, K2, breakeven, up_count=10, down_count=10)
        if len(prices) < 2:
            # broaden selection for thin fallback ladders
            prices = sorted(set(ladder_vals))
        if not prices:
            print(f"Price selection empty for {u} {exp}; skipping pair.")
            continue

        S = np.array(prices, dtype=float)
        long_iv, short_iv, long_pay, short_pay, strat = payoff_per_unit(S, K1, K2, debit, credit)

        # ----- Write outputs -----
        suffix = f"-{idx}" if len(pairs) > 1 else ""
        core = f"BEARPUT-SPREAD-{str(u).upper()}"

        # 2-row summary CSV (per-unit points)
        out_csv = OUT_DIR / f"5OUTPUT-{core}{suffix}.csv"
        summary_rows = [
            {"Underlying": u, "Spot": spot, "Leg": 1, "Transaction Type": "BUY",  "Option Type": "PE",
             "Strike": K1, "Premium": debit, "Qty": int(buy.get("QNTY", 1)),
             "Net (Credit-Debit)": net, "NetType": net_type, "Spread": spread,
             "Breakeven": breakeven if breakeven is not None else "N/A",
             "MaxProfit": max_profit, "MaxLoss": max_loss, "Security": buy["SCRIP"]},
            {"Underlying": u, "Spot": spot, "Leg": 2, "Transaction Type": "SELL", "Option Type": "PE",
             "Strike": K2, "Premium": credit, "Qty": int(sell.get("QNTY", 1)),
             "Net (Credit-Debit)": net, "NetType": net_type, "Spread": spread,
             "Breakeven": breakeven if breakeven is not None else "N/A",
             "MaxProfit": max_profit, "MaxLoss": max_loss, "Security": sell["SCRIP"]},
        ]
        pd.DataFrame(summary_rows).to_csv(out_csv, index=False)

        # Payoff table CSV (strictly ladder prices)
        payoff = pd.DataFrame({
            "Price": np.sort(S),  # ensure ascending order
            "Long_IV": long_iv,
            "Short_IV": short_iv,
            "Long_Payoff": long_pay,
            "Short_Payoff": short_pay,
            "Strategy_Payoff": strat,
        })
        payoff_csv = OUT_DIR / f"5OUTPUT-{core}{suffix}-PAYOFF.csv"
        payoff.to_csv(payoff_csv, index=False)
        try:
            print(f"Wrote payoff {payoff_csv.name}: prices {float(S.min())} -> {float(S.max())} ({len(S)} levels)")
        except Exception:
            pass

        # Chart PNG
        png_path = OUT_DIR / f"{core}{suffix}.png"
        plt.figure()
        plt.plot(S, strat)
        plt.title("Bear Put Spread Payoff (per-unit points)")
        plt.xlabel("Price at Expiry")
        plt.ylabel("P/L (points)")
        plt.grid(True)
        plt.savefig(png_path, bbox_inches="tight")
        plt.close()

        artifacts.append({
            "Underlying": u, "Expiry": exp,
            "SummaryCSV": out_csv.as_posix(),
            "PayoffCSV": payoff_csv.as_posix(),
            "ChartPNG": png_path.as_posix(),
            "K1": K1, "K2": K2, "Debit": debit, "Credit": credit,
            "Net": net, "NetType": net_type, "Spread": spread,
            "Breakeven": breakeven if breakeven is not None else "N/A",
            "MaxProfit": max_profit, "MaxLoss": max_loss, "Spot": spot
        })

# ------------------------------------------------------------
# Aggregate metadata
# ------------------------------------------------------------
artifact_df = pd.DataFrame(artifacts)
if artifact_df.empty:
    print("No Bear Put Spread pairs identified / generated from inputs.")
else:
    display_dataframe_to_user("Bear Put Spread — Outputs (per-unit points, ladder-based prices)", artifact_df)
    meta_path = OUT_DIR / "5OUTPUT-BEARPUT-SPREAD-ARTIFACTS.csv"
    artifact_df.to_csv(meta_path, index=False)
    print(f"\nSaved metadata -> {meta_path}")
