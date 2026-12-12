#!/usr/bin/env python3
"""A+ Options Setups engine for the Grok Bot Terminal.

Fetches free Yahoo Finance data (yfinance), flags high-confluence setups,
backtests each setup type with in-sample / out-of-sample splits, prices live
option ideas from the yfinance option chain, and writes:
  setups.json   - all numbers
  section.html  - the HTML section build.mjs injects into the terminal page
Run:  ./pyvenv/bin/python setups.py   (build.mjs runs it automatically)
"""
import json, math, os, sys, datetime as dt, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
TICKERS = ["SPY","QQQ","IWM","NVDA","TSLA","AAPL","AMD","AMZN","AVGO","GOOGL","MU","PLTR",
           "COIN","HOOD","MSTR","CRWD","CRWV","IREN","NBIS","MRNA"]
BUDGET = 1000.0
HOLD_DAYS = 5          # daily time stop (trading days) - limits theta bleed
OPT_DTE_MODEL = 14     # modeled option at entry for daily setups (calendar days)
INTRA_DTE_MODEL = 2    # modeled option for intraday setups
SLIP = 0.025           # pay mid+2.5%, sell mid-2.5% in the option model
OOS_DAYS = 365         # daily: last 12 months held out
# exit variants: (target ATR multiple, stop ATR multiple). Chosen on IN-SAMPLE expectancy only.
VARIANTS = [(0.75,1.5),(1.0,1.0),(1.5,1.0),(2.0,1.0),(3.0,1.0)]
ET = "America/New_York"

def now_et():
    return pd.Timestamp.now(tz=ET)

# ---------------- indicators ----------------
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rsi(c, n=14):
    d = c.diff(); up = d.clip(lower=0); dn = -d.clip(upper=0)
    au = up.ewm(alpha=1/n, adjust=False).mean(); ad = dn.ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100/(1 + au/ad.replace(0, np.nan))
def atr(df, n=14):
    pc = df.Close.shift(1)
    tr = pd.concat([df.High-df.Low, (df.High-pc).abs(), (df.Low-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def ncdf(x): return 0.5*(1+math.erf(x/math.sqrt(2)))
def bs(S, K, T, iv, call=True, r=0.04):
    T = max(T, 1/365/24)
    if iv <= 0: iv = 0.3
    d1 = (math.log(S/K) + (r + iv*iv/2)*T)/(iv*math.sqrt(T)); d2 = d1 - iv*math.sqrt(T)
    if call: return S*ncdf(d1) - K*math.exp(-r*T)*ncdf(d2)
    return K*math.exp(-r*T)*ncdf(-d2) - S*ncdf(-d1)
def bs_delta(S, K, T, iv, call=True, r=0.04):
    T = max(T, 1/365/24); iv = iv if iv > 0 else 0.3
    d1 = (math.log(S/K) + (r + iv*iv/2)*T)/(iv*math.sqrt(T))
    return ncdf(d1) if call else ncdf(d1) - 1

def opt_model_ret(S0, S1, call, T0_days, dt_days, iv):
    """Modeled ATM option return: buy at entry, sell at exit (Black-Scholes, constant IV, slippage)."""
    K = S0
    p0 = bs(S0, K, T0_days/365, iv, call) * (1+SLIP)
    p1 = bs(S1, K, max(T0_days-dt_days, 0.01)/365, iv, call) * (1-SLIP)
    return p1/p0 - 1

# ---------------- data ----------------
def split_download(data, tickers):
    out = {}
    for t in tickers:
        try:
            df = data[t].dropna(how="all")
            df = df[["Open","High","Low","Close","Volume"]].dropna()
            if len(df): out[t] = df
        except Exception:
            pass
    return out

def load_daily():
    d = yf.download(TICKERS, period="5y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    out = split_download(d, TICKERS)
    n = now_et()
    for t, df in out.items():
        df.index = pd.to_datetime(df.index).tz_localize(None)
        # drop an unfinished session bar if run during market hours
        if df.index[-1].date() == n.date() and n.hour < 16:
            df = df.iloc[:-1]
        out[t] = df
    return out

def load_intraday():
    d = yf.download(TICKERS, period="60d", interval="5m", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    out = split_download(d, TICKERS)
    for t, df in out.items():
        idx = pd.to_datetime(df.index)
        idx = idx.tz_localize("UTC") if idx.tz is None else idx
        df.index = idx.tz_convert(ET)
        df = df.between_time("09:30", "15:55")
        out[t] = df
    return out

# ---------------- daily setups ----------------
DAILY_SETUPS = {
    "BRK": ("Breakout", "Close above the 20-day high on 1.5x+ volume, EMA 8>21>50 stack, above 20-day VWAP, RSI 55-78, MACD histogram positive, SPY above its 50-day EMA."),
    "CONT": ("Trend continuation", "EMA 8>21>50 stack with a rising 50, close above the prior day's high and the 20-day VWAP, 1.2x+ volume, RSI 52-70, MACD histogram positive and rising, SPY trend agrees."),
    "PB": ("Pullback reclaim", "In an EMA 8>21>50 uptrend, price tagged the 21 EMA in the last 3 days, then closed back above the 8 EMA on a green candle with RSI turning up from 48+, volume at least average, above 20-day VWAP, SPY trend agrees."),
}
def daily_features(df, spy):
    f = pd.DataFrame(index=df.index)
    c = df.Close
    f["c"], f["o"], f["h"], f["l"] = c, df.Open, df.High, df.Low
    f["e8"], f["e21"], f["e50"] = ema(c,8), ema(c,21), ema(c,50)
    f["atr"] = atr(df)
    f["rsi"] = rsi(c)
    m = ema(c,12) - ema(c,26); f["mh"] = m - ema(m,9)
    tp = (df.High+df.Low+df.Close)/3
    f["vwap20"] = (tp*df.Volume).rolling(20).sum()/df.Volume.rolling(20).sum()
    f["rvol"] = df.Volume/df.Volume.rolling(20).mean().shift(1)
    f["hi20"], f["lo20"] = df.High.rolling(20).max().shift(1), df.Low.rolling(20).min().shift(1)
    f["ph"], f["pl"] = df.High.shift(1), df.Low.shift(1)
    f["hv20"] = np.log(c).diff().rolling(20).std()*math.sqrt(252)
    sp = spy.Close.reindex(df.index).ffill(); se = ema(spy.Close,50).reindex(df.index).ffill()
    f["mkt_up"], f["mkt_dn"] = sp > se, sp < se
    return f

def daily_conditions(f):
    """Return dict of (setup, side) -> boolean Series, plus pillar scores."""
    up_stack = (f.e8>f.e21)&(f.e21>f.e50)&(f.e50>f.e50.shift(5))
    dn_stack = (f.e8<f.e21)&(f.e21<f.e50)&(f.e50<f.e50.shift(5))
    mh_up = (f.mh>f.mh.shift(1)); mh_dn = (f.mh<f.mh.shift(1))
    sig = {}
    sig[("BRK","bull")] = up_stack&(f.c>f.hi20)&(f.rvol>=1.5)&f.rsi.between(55,78)&(f.mh>0)&(f.c>f.vwap20)&f.mkt_up
    sig[("BRK","bear")] = dn_stack&(f.c<f.lo20)&(f.rvol>=1.5)&f.rsi.between(22,45)&(f.mh<0)&(f.c<f.vwap20)&f.mkt_dn
    sig[("CONT","bull")] = up_stack&(f.c>f.e21)&(f.c>f.ph)&(f.c>f.vwap20)&(f.rvol>=1.2)&f.rsi.between(52,70)&(f.mh>0)&mh_up&f.mkt_up&~sig[("BRK","bull")]
    sig[("CONT","bear")] = dn_stack&(f.c<f.e21)&(f.c<f.pl)&(f.c<f.vwap20)&(f.rvol>=1.2)&f.rsi.between(30,48)&(f.mh<0)&mh_dn&f.mkt_dn&~sig[("BRK","bear")]
    tag_up = (f.l.rolling(3).min() <= f.e21*1.01); tag_dn = (f.h.rolling(3).max() >= f.e21*0.99)
    sig[("PB","bull")] = up_stack&tag_up&(f.c>f.e8)&(f.c>f.o)&(f.rsi>=48)&(f.rsi>f.rsi.shift(1))&(f.rvol>=1.0)&(f.c>f.vwap20)&mh_up&f.mkt_up
    sig[("PB","bear")] = dn_stack&tag_dn&(f.c<f.e8)&(f.c<f.o)&(f.rsi<=52)&(f.rsi<f.rsi.shift(1))&(f.rvol>=1.0)&(f.c<f.vwap20)&mh_dn&f.mkt_dn
    # 5 confluence pillars for the watchlist
    pill_up = pd.DataFrame({"trend":up_stack&(f.c>f.e21),"level":f.c>f.vwap20,"volume":f.rvol>=1.2,
                            "momentum":(f.mh>0)&mh_up&f.rsi.between(50,72),"market":f.mkt_up})
    pill_dn = pd.DataFrame({"trend":dn_stack&(f.c<f.e21),"level":f.c<f.vwap20,"volume":f.rvol>=1.2,
                            "momentum":(f.mh<0)&mh_dn&f.rsi.between(28,50),"market":f.mkt_dn})
    return sig, pill_up, pill_dn

def sim_daily(f, mask, side, kt, ks):
    trades = []; i_free = 0
    idx = f.index; n = len(f)
    O, H, L, C, A, HV = f.o.values, f.h.values, f.l.values, f.c.values, f.atr.values, f.hv20.values
    sgn = 1 if side == "bull" else -1
    for i in np.where(mask.values)[0]:
        if i < 60 or i+1 >= n or i+1 < i_free: continue
        e = O[i+1]; a = A[i]
        if not (a > 0) or not np.isfinite(HV[i]): continue
        stop = e - sgn*ks*a; tgt = e + sgn*kt*a
        exit_px = None; j_exit = None; how = "time"
        last = min(i+HOLD_DAYS, n-1)
        if last <= i: continue
        for j in range(i+1, last+1):
            o, h, l = O[j], H[j], L[j]
            if j > i+1:  # gap through a level at the open
                if sgn*(o-stop) <= 0: exit_px, j_exit, how = o, j, "stop"; break
                if sgn*(o-tgt) >= 0: exit_px, j_exit, how = o, j, "target"; break
            hit_s = (l <= stop) if sgn == 1 else (h >= stop)
            hit_t = (h >= tgt) if sgn == 1 else (l <= tgt)
            if hit_s: exit_px, j_exit, how = stop, j, "stop"; break   # both in one bar -> assume stop (conservative)
            if hit_t: exit_px, j_exit, how = tgt, j, "target"; break
        if exit_px is None:
            if last < i+HOLD_DAYS and last == n-1: break   # still open at end of data; skip
            exit_px, j_exit = C[last], last
        mv = sgn*(exit_px-e)
        cal = (idx[j_exit]-idx[i+1]).days + 1
        iv = max(HV[i]*1.15, 0.15)
        oret = opt_model_ret(e, exit_px, side=="bull", OPT_DTE_MODEL, cal, iv)
        trades.append({"date": idx[i+1].strftime("%Y-%m-%d"), "pct": mv/e*100, "atr": mv/a, "R": mv/(ks*a),
                       "opt": oret, "how": how})
        i_free = j_exit + 1
    return trades

def stats(tr):
    n = len(tr)
    if n == 0: return {"n": 0}
    tr = sorted(tr, key=lambda t: t["date"])
    pct = np.array([t["pct"] for t in tr]); R = np.array([t["R"] for t in tr]); A = np.array([t["atr"] for t in tr])
    opt = np.array([t["opt"] for t in tr])*BUDGET
    w = pct > 0
    def mdd(x):
        eq = np.cumsum(x); peak = np.maximum.accumulate(np.concatenate([[0], eq]))[1:]
        return float(np.max(peak-eq)) if len(x) else 0.0
    ow = opt > 0
    return {"n": n, "win": float(w.mean()*100),
            "avg_win": float(pct[w].mean()) if w.any() else 0.0, "avg_loss": float(pct[~w].mean()) if (~w).any() else 0.0,
            "exp_pct": float(pct.mean()), "exp_R": float(R.mean()), "exp_atr": float(A.mean()), "mdd_R": mdd(R),
            "opt_win": float(ow.mean()*100), "opt_avg_win": float(opt[ow].mean()) if ow.any() else 0.0,
            "opt_avg_loss": float(opt[~ow].mean()) if (~ow).any() else 0.0,
            "opt_exp": float(opt.mean()), "opt_mdd": mdd(opt)}

# ---------------- intraday setups ----------------
INTRA_SETUPS = {"ORBV": ("Intraday ORB + VWAP trend",
    "5-minute chart, 10:00-12:30 ET: close breaks the 9:30-10:00 opening range in the direction of the daily trend (EMA 8 vs 21), above/below session VWAP, 5m EMA 9>21 (or <), 5m RSI 55-75 (or 25-45), volume running 1.3x+ its 10-day pace for that time of day. One trade per ticker per day; flat by 3:50 PM.")}

def intraday_trades(t, df5, dfd):
    if df5 is None or len(df5) < 500: return {}
    d = df5.copy()
    d["day"] = d.index.date
    tp = (d.High+d.Low+d.Close)/3
    d["vwap"] = (tp*d.Volume).groupby(d.day).cumsum()/d.Volume.groupby(d.day).cumsum()
    d["e9"], d["e21"], d["rsi"] = ema(d.Close,9), ema(d.Close,21), rsi(d.Close)
    d["k"] = d.groupby("day").cumcount()
    d["cumv"] = d.Volume.groupby(d.day).cumsum()
    piv = d.pivot_table(index="day", columns="k", values="cumv")
    pace = piv.shift(1).rolling(10, min_periods=5).mean()
    d["rvol"] = [ (cv / pace.at[dy, k]) if (k in pace.columns and pd.notna(pace.at[dy, k]) and pace.at[dy, k] > 0) else np.nan
                  for dy, k, cv in zip(d.day, d.k, d.cumv)]
    fd = dfd.copy(); fd["e8"], fd["e21"], fd["atr"] = ema(fd.Close,8), ema(fd.Close,21), atr(fd)
    fd["hv20"] = np.log(fd.Close).diff().rolling(20).std()*math.sqrt(252)
    fd_prev = fd.shift(1)  # use only yesterday's daily values
    fd_prev.index = fd_prev.index.date
    out = {}
    for (kt, ks) in VARIANTS:
        tr = []
        for dy, g in d.groupby("day"):
            if dy not in fd_prev.index or len(g) < 70: continue
            pr = fd_prev.loc[dy]
            if not np.isfinite(pr.atr) or not np.isfinite(pr.hv20): continue
            orh, orl = g.High.iloc[:6].max(), g.Low.iloc[:6].min()
            bull_day = pr.e8 > pr.e21; bear_day = pr.e8 < pr.e21
            win = g.between_time("10:00", "12:30")
            done = False
            for ts, r in win.iterrows():
                if done: break
                side = None
                if bull_day and r.Close > orh and r.Close > r.vwap and r.e9 > r.e21 and 55 <= r.rsi <= 75 and r.rvol >= 1.3: side = "bull"
                if bear_day and r.Close < orl and r.Close < r.vwap and r.e9 < r.e21 and 25 <= r.rsi <= 45 and r.rvol >= 1.3: side = "bear"
                if side is None: continue
                done = True
                after = g[g.index > ts]
                if len(after) < 2: break
                sgn = 1 if side == "bull" else -1
                e = after.Open.iloc[0]; a = pr.atr*0.3   # intraday unit = 0.3 x daily ATR
                stop = e - sgn*ks*a; tgt = e + sgn*kt*a
                exit_px = None; t_exit = None
                for ts2, b in after.iterrows():
                    if ts2.time() >= dt.time(15, 50): exit_px, t_exit = b.Open, ts2; break
                    hs = (b.Low <= stop) if sgn == 1 else (b.High >= stop)
                    ht = (b.High >= tgt) if sgn == 1 else (b.Low <= tgt)
                    if hs: exit_px, t_exit = stop, ts2; break
                    if ht: exit_px, t_exit = tgt, ts2; break
                if exit_px is None: exit_px, t_exit = after.Close.iloc[-1], after.index[-1]
                mv = sgn*(exit_px-e)
                hrs = (t_exit-after.index[0]).total_seconds()/3600
                iv = max(pr.hv20*1.15, 0.15)
                oret = opt_model_ret(e, exit_px, side=="bull", INTRA_DTE_MODEL, hrs/24, iv)
                tr.append({"date": str(dy), "pct": mv/e*100, "atr": mv/pr.atr, "R": mv/(ks*a), "opt": oret, "side": side,
                           "e": float(e), "x": float(exit_px), "risk": float(ks*a)})
        out[(kt, ks)] = tr
    return out

# ---------------- live option suggestion ----------------
def suggest_option(t, side, spot, atr_v, kt, ks, next_session):
    call = side == "bull"
    try:
        tk = yf.Ticker(t); exps = list(tk.options)
    except Exception as e:
        return {"error": "option chain unavailable"}
    cands = []
    for ex in exps:
        dte = (pd.Timestamp(ex).date() - next_session).days
        if 5 <= dte <= 21: cands.append((abs(dte-12), dte, ex))
    if not cands: return {"error": "no 5-21 DTE expiration listed"}
    cands.sort()
    for _, dte, ex in cands[:3]:
        try:
            ch = tk.option_chain(ex); tbl = ch.calls if call else ch.puts
        except Exception:
            continue
        rows = []
        for _, r in tbl.iterrows():
            bid, ask, last = float(r.bid or 0), float(r.ask or 0), float(r.lastPrice or 0)
            mid = (bid+ask)/2 if bid > 0 and ask > 0 else last
            if mid <= 0.05: continue
            iv = float(r.impliedVolatility or 0)
            if not (0.05 < iv < 4): continue
            T = max(dte, 1)/365
            de = bs_delta(spot, float(r.strike), T, iv, call)
            if 0.40 <= abs(de) <= 0.60:
                rows.append({"strike": float(r.strike), "bid": bid, "ask": ask, "mid": mid, "iv": iv, "delta": de,
                             "oi": int(r.openInterest) if pd.notna(r.openInterest) else 0,
                             "quoted": bid > 0 and ask > 0})
        if not rows: continue
        fit = [x for x in rows if x["mid"]*100 <= BUDGET*1.05]
        pool = fit if fit else rows
        best = sorted(pool, key=lambda x: (abs(abs(x["delta"])-0.5), -x["oi"]))[0] if fit else sorted(pool, key=lambda x: x["mid"])[0]
        per = best["mid"]*100
        qty = max(1, int((BUDGET*1.05)//per))
        sgn = 1 if call else -1
        T = max(dte, 1)/365
        stop_u = spot - sgn*ks*atr_v; tgt_u = spot + sgn*kt*atr_v
        p_stop = bs(stop_u, best["strike"], max(dte-2, 1)/365, best["iv"], call)
        p_tgt = bs(tgt_u, best["strike"], max(dte-3, 1)/365, best["iv"], call)
        return {"expiry": ex, "dte": dte, "strike": best["strike"], "type": "C" if call else "P",
                "delta": round(abs(best["delta"]), 2), "bid": best["bid"], "ask": best["ask"], "mid": round(best["mid"], 2),
                "iv": round(best["iv"]*100), "oi": best["oi"], "quoted": best["quoted"],
                "qty": qty, "cost": round(qty*per), "over_budget": per > BUDGET*1.05,
                "stop_prem": round(max(p_stop, 0.01), 2), "tgt_prem": round(p_tgt, 2),
                "stop_u": round(stop_u, 2), "tgt_u": round(tgt_u, 2)}
    return {"error": "no 0.40-0.60 delta strike with a usable quote"}

# ---------------- main ----------------
def main():
    daily = load_daily()
    if "SPY" not in daily: raise SystemExit("SPY daily data missing")
    spy = daily["SPY"]
    asof = max(df.index[-1] for df in daily.values())
    oos_start = asof - pd.Timedelta(days=OOS_DAYS)
    # next session (skip weekends; holidays not modeled)
    ns = (asof + pd.Timedelta(days=1)).date()
    while ns.weekday() >= 5: ns += dt.timedelta(days=1)

    feats, sigs, pills = {}, {}, {}
    trades = {}   # (setup, side, variant) -> list
    for t, df in daily.items():
        f = daily_features(df, spy); feats[t] = f
        s, pu, pd_ = daily_conditions(f); sigs[t] = s; pills[t] = (pu, pd_)
        for (code, side), mask in s.items():
            for v in VARIANTS:
                for tr in sim_daily(f, mask.fillna(False), side, *v):
                    tr["ticker"] = t
                    trades.setdefault((code, side, v), []).append(tr)

    def split(tr):
        a = [x for x in tr if pd.Timestamp(x["date"]) < oos_start]; b = [x for x in tr if pd.Timestamp(x["date"]) >= oos_start]
        return a, b

    results = []
    for code, (name, rule) in DAILY_SETUPS.items():
        for side in ("bull", "bear"):
            grid = []
            for v in VARIANTS:
                tr = trades.get((code, side, v), [])
                ins, oos = split(tr)
                grid.append({"target_atr": v[0], "stop_atr": v[1], "is": stats(ins), "oos": stats(oos)})
            elig = [g for g in grid if g["is"].get("n", 0) >= 15] or grid
            chosen = max(elig, key=lambda g: g["is"].get("exp_atr", -9))
            results.append({"code": code, "side": side, "name": name, "rule": rule, "kind": "daily",
                            "hold": f"{HOLD_DAYS} trading days", "grid": grid, "chosen": chosen})

    # intraday
    intra_ok = True
    intra = None
    try:
        intra = load_intraday()
        allv = {}
        for t in TICKERS:
            if t in intra and t in daily:
                for v, tr in intraday_trades(t, intra[t], daily[t]).items():
                    for x in tr: x["ticker"] = t
                    allv.setdefault(v, []).extend(tr)
        days = sorted({x["date"] for v in allv.values() for x in v})
        cut = days[int(len(days)*0.6)] if days else None
        span = (days[0], days[-1]) if days else None
        for side in ("bull", "bear"):
            grid = []
            for v in VARIANTS:
                tr = [x for x in allv.get(v, []) if x["side"] == side]
                grid.append({"target_atr": v[0], "stop_atr": v[1],
                             "is": stats([x for x in tr if x["date"] < cut]), "oos": stats([x for x in tr if x["date"] >= cut])})
            elig = [g for g in grid if g["is"].get("n", 0) >= 15] or grid
            chosen = max(elig, key=lambda g: g["is"].get("exp_atr", -9))
            name, rule = INTRA_SETUPS["ORBV"]
            results.append({"code": "ORBV", "side": side, "name": name, "rule": rule, "kind": "intraday",
                            "hold": "same day (flat by 3:50 PM ET)", "grid": grid, "chosen": chosen,
                            "span": span, "cut": cut})
    except Exception as e:
        intra_ok = False; print("intraday skipped:", e, file=sys.stderr)

    # grade setup types: A+ only if both IS and OOS expectancy are positive
    for r in results:
        c = r["chosen"]
        r["validated"] = c["is"].get("exp_pct", -1) > 0 and c["oos"].get("exp_pct", -1) > 0 and c["oos"].get("opt_exp", -1) > 0 and c["oos"].get("n", 0) >= 10

    # live signals on the last completed daily bar
    live, watch = [], []
    rmap = {(r["code"], r["side"]): r for r in results if r["kind"] == "daily"}
    for t, s in sigs.items():
        f = feats[t]
        if f.index[-1] != asof: continue
        last = f.iloc[-1]
        for (code, side), mask in s.items():
            if bool(mask.fillna(False).iloc[-1]):
                r = rmap[(code, side)]; c = r["chosen"]
                live.append({"ticker": t, "code": code, "side": side, "name": r["name"], "validated": r["validated"],
                             "close": round(float(last.c), 2), "atr": round(float(last.atr), 2), "rvol": round(float(last.rvol), 2),
                             "rsi": round(float(last.rsi), 1), "target_atr": c["target_atr"], "stop_atr": c["stop_atr"],
                             "is": c["is"], "oos": c["oos"]})
        pu, pdn = pills[t]
        for side, p in (("bull", pu), ("bear", pdn)):
            row = p.iloc[-1].fillna(False)
            k = int(row.sum())
            if k >= 4 and not any(l["ticker"] == t and l["side"] == side for l in live):
                watch.append({"ticker": t, "side": side, "met": k, "missing": [n for n, v in row.items() if not v]})
    for l in live:
        l["option"] = suggest_option(l["ticker"], l["side"], l["close"], l["atr"], l["target_atr"], l["stop_atr"], ns)
    live.sort(key=lambda l: (not l["validated"], -(l["oos"].get("opt_exp", -999)), -l["rvol"]))

    # A+ STOCK (long shares) setups - same data, signals and split
    stocks = None
    try:
        import stocks as STK
        stocks = STK.run(daily, feats, sigs, oos_start, asof, intra)
    except Exception as e:
        print("stock setups skipped:", e, file=sys.stderr)
    out = {"generated_et": now_et().strftime("%a %b %-d, %Y %-I:%M %p ET"), "asof": asof.strftime("%a %b %-d, %Y"),
           "next_session": ns.strftime("%a %b %-d, %Y"), "oos_start": oos_start.strftime("%b %-d, %Y"),
           "daily_start": min(df.index[0] for df in daily.values()).strftime("%b %-d, %Y"),
           "tickers": len(daily), "intraday_ok": intra_ok, "results": results, "live": live, "watch": watch,
           "variants": VARIANTS, "hold_days": HOLD_DAYS, "budget": BUDGET, "stocks": stocks}
    with open(os.path.join(HERE, "setups.json"), "w") as fh: json.dump(out, fh, indent=1, default=str)
    from render import render
    html = render(out)
    with open(os.path.join(HERE, "section.html"), "w") as fh: fh.write(html)
    print(f"ok asof={out['asof']} live={len(live)} watch={len(watch)} results={len(results)}")

if __name__ == "__main__":
    main()
