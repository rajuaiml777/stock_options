import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Optional dependency: fall back to simple console printing if notebook helper not present
try:
    from caas_jupyter_tools import display_dataframe_to_user  # type: ignore
except ImportError:  # Running locally (non-Notebook)
    def display_dataframe_to_user(title: str, df: pd.DataFrame):  # minimal shim
        print(f"\n{title}\n{'=' * len(title)}")
        with pd.option_context("display.max_rows", 200, "display.max_columns", None):
            print(df)

# Data directory (current script folder)
DATA_DIR = Path(__file__).parent

# Load inputs (semicolon separated)
futures = pd.read_csv(DATA_DIR / "3INPUT-FUTURE-CMP.csv", sep=";", engine="python")
strategies = pd.read_csv(DATA_DIR / "4OUTPUT.csv", sep=";", engine="python")

# Clean
futures.columns = [c.strip() for c in futures.columns]
strategies.columns = [c.strip() for c in strategies.columns]
for c in ["SCRIP","STRATEGY","SIGNAL"]:
    strategies[c] = strategies[c].astype(str).str.strip()

# Helpers
def parse_option_code(code: str):
    code = str(code).strip().upper()
    m = re.match(r"^([A-Z0-9]+?)(\d{1,2}[A-Z]{3})(\d+(?:\.\d+)?)(PE|CE)$", code)
    if m:
        u, exp, strike, typ = m.groups()
        return u, exp, float(strike), typ
    m2 = re.match(r"^([A-Z0-9]+?)(\d+)(PE|CE)$", code)
    if m2:
        u, strike, typ = m2.groups()
        return u, None, float(strike), typ
    return None, None, None, None

def latest_spot(underlying: str):
    df = futures.loc[futures["SCRIP"].astype(str).str.upper()==str(underlying).upper()]
    if df.empty: return None
    return float(df["CLOSE"].iloc[-1])

def is_index_symbol(sym: str):
    return str(sym).upper() in {"NIFTY","BANKNIFTY","FINNIFTY","MIDCPNIFTY"}

def price_grid(K1,K2,is_index):
    spread = abs(K1-K2)
    lo = max(0, min(K1,K2) - 3*spread)
    hi = max(K1,K2) + 3*spread
    step = 50 if is_index else (5 if spread >= 10 else 1)
    return np.arange(lo, hi+step, step)

def payoff_per_unit(S,K1,K2,debit,credit):
    long_iv = np.maximum(K1 - S, 0.0)
    short_iv = np.maximum(K2 - S, 0.0)
    long_pay = long_iv - debit
    short_pay = credit - short_iv
    strat = long_pay + short_pay
    return long_iv, short_iv, long_pay, short_pay, strat

def summary_stats(K1,K2,debit,credit):
    spread = K1 - K2
    net = credit - debit
    net_type = "Credit" if net > 0 else ("Even" if net==0 else "Debit")
    if net < 0:
        breakeven = K1 - (debit - credit)
        max_profit = spread - (debit - credit)
        max_loss = (debit - credit)
    else:
        breakeven = None
        max_profit = spread + net
        max_loss = 0.0
    return spread, net, net_type, breakeven, max_profit, max_loss

bps = strategies[strategies["STRATEGY"].str.lower()=="bear put spread"].copy()
parsed = bps["SCRIP"].apply(parse_option_code).tolist()
bps[["underlying","expiry","strike","type"]] = pd.DataFrame(parsed, index=bps.index)
bps = bps[bps["type"]=="PE"].copy()

pairs_by_key = {}
for (u, exp), g in bps.groupby(["underlying","expiry"], dropna=False):
    buys = g[g["SIGNAL"].str.upper()=="BUY"].sort_values("strike", ascending=False)
    sells = g[g["SIGNAL"].str.upper()=="SELL"].sort_values("strike", ascending=True)
    used = set()
    for bi, brow in buys.iterrows():
        for si, srow in sells.iterrows():
            if si in used: continue
            if srow["strike"] < brow["strike"]:
                used.add(si)
                pairs_by_key.setdefault((u,exp), []).append((brow, srow))
                break

base = DATA_DIR  # write outputs alongside inputs
artifacts = []

for (u, exp), pairs in pairs_by_key.items():
    spot = latest_spot(u)
    is_index = is_index_symbol(u)
    for idx, (buy, sell) in enumerate(pairs, start=1):
        K1 = float(buy["strike"])
        K2 = float(sell["strike"])
        debit = float(buy["PRICE"])
        credit = float(sell["PRICE"])
        # Ensure K1 is the higher strike (long put) for consistent formula usage
        if K2 > K1:
            K1, K2, debit, credit, buy, sell = K2, K1, credit, debit, sell, buy

        spread, net, net_type, breakeven, max_profit, max_loss = summary_stats(K1, K2, debit, credit)

        suffix = f"-{idx}" if len(pairs) > 1 else ""
        core = f"BEARPUT-SPREAD-{str(u).upper()}"
        out_csv = base / f"5OUTPUT-{core}{suffix}.csv"

        summary_rows = [
            {"Underlying": u, "Spot": spot, "Leg": 1, "Transaction Type": "BUY", "Option Type": "PE",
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

        S = price_grid(K1, K2, is_index)
        long_iv, short_iv, long_pay, short_pay, strat = payoff_per_unit(S, K1, K2, debit, credit)
        payoff = pd.DataFrame({
            "Price": S,
            "Long_IV": long_iv,
            "Short_IV": short_iv,
            "Long_Payoff": long_pay,
            "Short_Payoff": short_pay,
            "Strategy_Payoff": strat,
        })
        payoff_csv = base / f"5OUTPUT-{core}{suffix}-PAYOFF.csv"
        payoff.to_csv(payoff_csv, index=False)

        png_path = base / f"{core}{suffix}.png"
        plt.figure()
        plt.plot(S, strat)
        plt.title("Bear Put Spread Payoff (per-unit points)")
        plt.xlabel("Price at Expiry")
        plt.ylabel("P/L (points)")
        plt.grid(True)
        plt.savefig(png_path, bbox_inches="tight")
        plt.close()

        artifacts.append({
            "Underlying": u, "Expiry": exp, "SummaryCSV": out_csv.as_posix(),
            "PayoffCSV": payoff_csv.as_posix(), "ChartPNG": png_path.as_posix(),
            "K1": K1, "K2": K2, "Debit": debit, "Credit": credit,
            "Net": net, "NetType": net_type, "Spread": spread,
            "Breakeven": breakeven if breakeven is not None else "N/A",
            "MaxProfit": max_profit, "MaxLoss": max_loss, "Spot": spot
        })

def main():
    artifact_df = pd.DataFrame(artifacts)
    if artifact_df.empty:
        print("No Bear Put Spread pairs identified from input file.")
        return
    display_dataframe_to_user("Bear Put Spread — Enhanced Outputs (per-unit points)", artifact_df)
    # Also save aggregate artifact metadata CSV
    meta_path = base / "5OUTPUT-BEARPUT-SPREAD-ARTIFACTS.csv"
    artifact_df.to_csv(meta_path, index=False)
    print(f"\nSaved individual summaries, payoff tables, charts and aggregated metadata -> {meta_path}")

if __name__ == "__main__":
    main()