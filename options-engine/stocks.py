"""A+ STOCK (long shares) setups for the Grok Bot Terminal.

Reuses the options engine's data, signals and exit logic (setups.py) but tests
LONG SHARES ONLY (Robinhood can't short), with share-level costs:
  - commission $0 (Robinhood), slippage 0.05% of price on entry AND exit
  - entry at the next session's open, stop/target from the signal-day ATR,
    stop assumed first if both hit in one bar, gaps through a level fill at the open
Exit variants = setups.VARIANTS x hold of 5 or 10 trading days, chosen on
IN-SAMPLE expectancy only. Out-of-sample = last 12 months (same split as options).
Pass rule: in-sample AND out-of-sample net expectancy > 0 and >= 30 OOS trades.
Sizing: shares = floor(200 / (entry - stop)), capped by buying power.
"""
import numpy as np, pandas as pd
import setups as S

SLIP = 0.0005          # 0.05% per side
COMM = 0.0             # Robinhood: no commission on shares
RISK = 200.0           # max $ loss at the stop
BP = 2145.60           # MCP buying power (Dec 12, 2026)
GOAL = 1000.0
HOLDS = [5, 10]
MIN_OOS = 30
LONG_SETUPS = {
    "BRK": ("Breakout (long shares)", S.DAILY_SETUPS["BRK"][1]),
    "CONT": ("Trend continuation (long shares)", S.DAILY_SETUPS["CONT"][1]),
    "PB": ("Pullback reclaim (long shares)", S.DAILY_SETUPS["PB"][1]),
}

def size(e, risk_ps):
    if not (risk_ps > 0) or not (e > 0): return 0
    return int(max(0, min(RISK // risk_ps, BP // e)))

def net_trade(date, e, x, risk_ps, a, how, ticker):
    eb = e*(1+SLIP); xs = x*(1-SLIP)
    pct = (xs-eb)/eb*100
    sh = size(e, risk_ps)
    pnl = sh*(xs-eb) - COMM
    return {"date": date, "pct": pct, "R": (xs-eb)/risk_ps, "atr": (xs-eb)/a if a else 0,
            "shares": sh, "usd": pnl, "how": how, "ticker": ticker}

def sim_long(f, mask, kt, ks, hold, ticker):
    trades = []; i_free = 0; idx = f.index; n = len(f)
    O, H, L, C, A = f.o.values, f.h.values, f.l.values, f.c.values, f.atr.values
    for i in np.where(mask.values)[0]:
        if i < 60 or i+1 >= n or i+1 < i_free: continue
        e = O[i+1]; a = A[i]
        if not (a > 0): continue
        stop = e - ks*a; tgt = e + kt*a
        last = min(i+hold, n-1)
        x = None; jx = None; how = "time"
        for j in range(i+1, last+1):
            o, h, l = O[j], H[j], L[j]
            if j > i+1:
                if o <= stop: x, jx, how = o, j, "stop"; break
                if o >= tgt: x, jx, how = o, j, "target"; break
            if l <= stop: x, jx, how = stop, j, "stop"; break
            if h >= tgt: x, jx, how = tgt, j, "target"; break
        if x is None:
            if last < i+hold and last == n-1: break   # still open at end of data
            x, jx = C[last], last
        trades.append(net_trade(idx[i+1].strftime("%Y-%m-%d"), e, x, ks*a, a, how, ticker))
        i_free = jx + 1
    return trades

def st(tr):
    n = len(tr)
    if n == 0: return {"n": 0}
    tr = sorted(tr, key=lambda t: t["date"])
    pct = np.array([t["pct"] for t in tr]); R = np.array([t["R"] for t in tr]); usd = np.array([t["usd"] for t in tr])
    w = pct > 0
    eq = np.cumsum(R); peak = np.maximum.accumulate(np.concatenate([[0], eq]))[1:]
    equ = np.cumsum(usd); peaku = np.maximum.accumulate(np.concatenate([[0], equ]))[1:]
    pf = (usd[usd > 0].sum()/-usd[usd < 0].sum()) if (usd < 0).any() else None
    return {"n": n, "win": float(w.mean()*100), "avg_win": float(pct[w].mean()) if w.any() else 0.0,
            "avg_loss": float(pct[~w].mean()) if (~w).any() else 0.0, "exp_pct": float(pct.mean()),
            "exp_R": float(R.mean()), "mdd_R": float(np.max(peak-eq)), "usd_exp": float(usd.mean()),
            "usd_total": float(usd.sum()), "usd_mdd": float(np.max(peaku-equ)),
            "usd_avg_win": float(usd[usd > 0].mean()) if (usd > 0).any() else 0.0,
            "usd_avg_loss": float(usd[usd < 0].mean()) if (usd < 0).any() else 0.0,
            "pf": None if pf is None else float(pf),
            "targets": int(sum(t["how"] == "target" for t in tr)), "stops": int(sum(t["how"] == "stop" for t in tr))}

def run(daily, feats, sigs, oos_start, asof, intra=None, bt=None):
    results = []
    for code, (name, rule) in LONG_SETUPS.items():
        grid = []
        for (kt, ks) in S.VARIANTS:
            for hold in HOLDS:
                tr = []
                for t, s in sigs.items():
                    if bt is not None and t not in bt: continue
                    tr += sim_long(feats[t], s[(code, "bull")].fillna(False), kt, ks, hold, t)
                ins = [x for x in tr if pd.Timestamp(x["date"]) < oos_start]
                oos = [x for x in tr if pd.Timestamp(x["date"]) >= oos_start]
                grid.append({"target_atr": kt, "stop_atr": ks, "hold": hold, "is": st(ins), "oos": st(oos)})
        elig = [g for g in grid if g["is"].get("n", 0) >= 15] or grid
        c = max(elig, key=lambda g: g["is"].get("exp_pct", -9))
        results.append({"code": code, "name": name, "rule": rule, "kind": "daily", "grid": grid, "chosen": c,
                        "hold": f'{c["hold"]} trading days'})
    # intraday long shares (5-minute bars, last ~60 trading days)
    if intra:
        allv = {}
        for t in S.TICKERS:
            if t in intra and t in daily:
                for v, tr in S.intraday_trades(t, intra[t], daily[t]).items():
                    for x in tr:
                        if x["side"] != "bull": continue
                        allv.setdefault(v, []).append(net_trade(x["date"], x["e"], x["x"], x["risk"], x["risk"]/(v[1]*0.3), "", t))
        days = sorted({x["date"] for v in allv.values() for x in v})
        if days:
            cut = days[int(len(days)*0.6)]
            grid = []
            for v in S.VARIANTS:
                tr = allv.get(v, [])
                grid.append({"target_atr": v[0]*0.3, "stop_atr": v[1]*0.3, "hold": 0,
                             "is": st([x for x in tr if x["date"] < cut]), "oos": st([x for x in tr if x["date"] >= cut])})
            elig = [g for g in grid if g["is"].get("n", 0) >= 15] or grid
            c = max(elig, key=lambda g: g["is"].get("exp_pct", -9))
            results.append({"code": "ORBV", "name": "Intraday ORB + VWAP (long shares)", "rule": S.INTRA_SETUPS["ORBV"][1],
                            "kind": "intraday", "grid": grid, "chosen": c, "hold": "same day (flat by 3:50 PM ET)",
                            "span": (days[0], days[-1]), "cut": cut})
    for r in results:
        c = r["chosen"]
        r["validated"] = c["is"].get("exp_pct", -1) > 0 and c["oos"].get("exp_pct", -1) > 0 and c["oos"].get("n", 0) >= MIN_OOS
    # live signals on the last completed daily bar
    live = []
    rmap = {r["code"]: r for r in results if r["kind"] == "daily"}
    for t, s in sigs.items():
        f = feats[t]
        if f.index[-1] != asof: continue
        last = f.iloc[-1]
        for code in LONG_SETUPS:
            if bool(s[(code, "bull")].fillna(False).iloc[-1]):
                r = rmap[code]; c = r["chosen"]
                e = float(last.c); a = float(last.atr)
                stop = e - c["stop_atr"]*a; tgt = e + c["target_atr"]*a
                sh = size(e, e-stop)
                live.append({"src": "", "ticker": t, "code": code, "name": r["name"], "validated": r["validated"],
                             "entry": round(e, 2), "stop": round(stop, 2), "target": round(tgt, 2), "atr": round(a, 2),
                             "rvol": round(float(last.rvol), 2), "rsi": round(float(last.rsi), 1), "shares": sh,
                             "cost": round(sh*e, 2), "profit": round(sh*(tgt-e), 2), "loss": round(sh*(e-stop), 2),
                             "hold": c["hold"], "oos": c["oos"]})
    live.sort(key=lambda l: (not l["validated"], -l["rvol"]))
    return {"results": results, "live": live, "slip": SLIP, "risk": RISK, "bp": BP, "goal": GOAL,
            "min_oos": MIN_OOS, "holds": HOLDS}
