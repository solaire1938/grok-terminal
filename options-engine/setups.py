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
           "COIN","HOOD","MSTR","CRWD","CRWV","IREN","NBIS","MRNA","NOW","ORCL","DELL","BE","ORKA","RKLB"]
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
# ---- repair: Yahoo sometimes leaves a completed session's daily Close null (Dec 22, 2026: Close null,
# and with auto_adjust=True yfinance nulls that row's Open/High/Low too), so dropna() drops the session.
# Fill such a completed session from real Yahoo data only: Close = that day's last regular-session
# intraday bar (the 16:00 ET closing-auction bar when present, else the last bar before 16:00);
# missing Open/High/Low = Yahoo's own daily values (raw chart), else that day's regular-session intraday bars.
# Never fills today's bar before 16:00 ET, never invents a value; if no real data, the row stays dropped.
_FILL_LOG = []
def _ychart(t, interval, rng):
    import requests
    for host in ("query1", "query2"):
        try:
            u = f"https://{host}.finance.yahoo.com/v8/finance/chart/{t}?range={rng}&interval={interval}&includePrePost=false"
            j = requests.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=20).json()["chart"]["result"][0]
            q = j["indicators"]["quote"][0]
            idx = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(ET)
            return pd.DataFrame({k.capitalize(): q[k] for k in ("open", "high", "low", "close", "volume")}, index=idx)
        except Exception:
            continue
    return None

def _session_done(day, n):
    return day < n.date() or (day == n.date() and n.hour >= 16)

def _intraday_session(t, day):
    """Returns (close, open, high, low) from real intraday bars of day, or None."""
    for iv, rng in (("1m", "7d"), ("5m", "1mo")):
        m = _ychart(t, iv, rng)
        if m is None or not len(m): continue
        g = m[m.index.date == day]
        if not len(g): continue
        reg = g.between_time("09:30", "15:59").dropna(subset=["Close"])
        late = g[[x >= dt.time(16, 0) for x in g.index.time]].dropna(subset=["Close"])
        if len(late): close = float(late.Close.iloc[-1])
        elif len(reg): close = float(reg.Close.iloc[-1])
        else: continue
        o = h = l = None
        if len(reg) and reg.Open.notna().any():
            o = float(reg.Open.dropna().iloc[0]); h = float(reg.High.max()); l = float(reg.Low.min())
            if len(late):
                h = max(h, float(late.High.max())); l = min(l, float(late.Low.min()))
        return close, o, h, l
    return None

def _raw_daily_row(raw, day):
    if raw is None: return None
    rr = raw[raw.index.date == day]
    return rr.iloc[0] if len(rr) else None

def fill_missing_daily_closes(data, tickers):
    n = now_et()
    multi = isinstance(data.columns, pd.MultiIndex)
    data = data.copy()
    added = False
    for t in tickers:
        try:
            sub = data[t] if multi else data
            days = [x.date() for x in pd.to_datetime(sub.index)]
            todo = [i for i in range(max(0, len(sub) - 5), len(sub))
                    if pd.isna(sub["Close"].iloc[i]) and _session_done(days[i], n)
                    and (pd.notna(sub["Volume"].iloc[i]) or sub[["Open", "High", "Low"]].iloc[i].notna().any())]
            missing_days = []
            done = [d for d in days if _session_done(d, n)]
            if done:
                dd = done[-1] + dt.timedelta(days=1)
                probe = []
                while dd < n.date() or (dd == n.date() and n.hour >= 16):
                    if dd.weekday() < 5 and dd not in days: probe.append(dd)
                    dd += dt.timedelta(days=1)
                missing_days = probe[-3:]
            if not todo and not missing_days: continue
            raw = None; raw_loaded = False
            def raw_row(day):
                nonlocal raw, raw_loaded
                if not raw_loaded: raw = _ychart(t, "1d", "1mo"); raw_loaded = True
                return _raw_daily_row(raw, day)
            def put(lab, col, val):
                if multi: data.loc[lab, (t, col)] = val
                else: data.loc[lab, col] = val
            for i in todo:
                day = days[i]
                got = _intraday_session(t, day)
                if not got: continue
                close, io_, ih, il = got
                vals = {c: sub[c].iloc[i] for c in ("Open", "High", "Low")}
                if any(pd.isna(v) for v in vals.values()):
                    rr = raw_row(day)
                    if rr is not None:
                        for c in ("Open", "High", "Low"):
                            if pd.isna(vals[c]) and pd.notna(rr[c]): vals[c] = float(rr[c])
                    for c, v in (("Open", io_), ("High", ih), ("Low", il)):
                        if pd.isna(vals[c]) and v is not None: vals[c] = v
                if any(pd.isna(v) for v in vals.values()): continue
                lab = sub.index[i]
                for c in ("Open", "High", "Low"): put(lab, c, float(vals[c]))
                put(lab, "Close", close)
                _FILL_LOG.append((t, str(day), round(close, 4)))
            for day in missing_days:
                got = _intraday_session(t, day)
                if not got: continue
                close, io_, ih, il = got
                rr = raw_row(day)
                o, h, l, vol = (rr[c] if rr is not None else None for c in ("Open", "High", "Low", "Volume"))
                if o is None or pd.isna(o): o = io_
                if h is None or pd.isna(h): h = ih
                if l is None or pd.isna(l): l = il
                if any(v is None or pd.isna(v) for v in (o, h, l)): continue
                lab = pd.Timestamp(day)
                if getattr(data.index, "tz", None) is not None: lab = lab.tz_localize(data.index.tz)
                for c, v in {"Open": o, "High": h, "Low": l, "Close": close, "Volume": 0.0 if vol is None or pd.isna(vol) else vol}.items():
                    put(lab, c, float(v))
                added = True
                _FILL_LOG.append((t, str(day), round(close, 4), "added"))
        except Exception as e:
            print(f"daily close fill skipped for {t}: {e}", file=sys.stderr)
    if added: data = data.sort_index()
    return data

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

def load_daily(tickers=None):
    tickers = list(dict.fromkeys(tickers or TICKERS))
    out = {}
    for k in range(0, len(tickers), 40):
        chunk = tickers[k:k+40]
        for attempt in range(3):
            try:
                d = yf.download(chunk, period="5y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
                d = fill_missing_daily_closes(d, chunk)
                got = split_download(d, chunk)
                if got or attempt == 2: out.update(got); break
            except Exception:
                pass
            import time; time.sleep(5*(attempt+1))
    n = now_et()
    for t, df in list(out.items()):
        df.index = pd.to_datetime(df.index).tz_localize(None)
        # drop an unfinished session bar if run during market hours
        if df.index[-1].date() == n.date() and n.hour < 16:
            df = df.iloc[:-1]
        if len(df) < 120: del out[t]; continue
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
RISK_CAP = 150.0; OPT_BP = 2145.60; PROFIT_GOAL = 1000.0
def implied_vol(price, S, K, T, call):
    lo, hi = 0.03, 3.0
    intrinsic = max(S-K, 0) if call else max(K-S, 0)
    if price <= intrinsic + 0.005 or bs(S, K, T, hi, call) < price: return None
    for _ in range(40):
        m = (lo+hi)/2
        if bs(S, K, T, m, call) < price: lo = m
        else: hi = m
    return (lo+hi)/2
# ---------------- quote fallback (pre-market bid/ask are 0 on Yahoo) ----------------
QUOTE_CACHE = os.path.join(HERE, "quote_cache.json")
SIGNAL_DAY = None          # date of the last completed session (set in main)
ENERGY = {"XLE","XOP","OIH","USO","UCO","XOM","CVX","COP","OXY","DVN","EOG","FANG","APA","HAL","SLB","BKR","MPC","PSX","VLO","HES","MRO","CTRA","EQT","OKE","KMI","WMB","PBR","TRGP","LNG","MUR","OVV","RRC","AR","SM","CHRD","MTDR","PR","NOV","FTI","TPL","EC","SU","CNQ","CVE","IMO","TTE","SHEL","BP","EQNR"}
_qcache = None
def _qc():
    global _qcache
    if _qcache is None:
        try: _qcache = json.load(open(QUOTE_CACHE))
        except Exception: _qcache = {}
    return _qcache
def save_quote_cache():
    """Keep only quotes from the last 7 days. Called at the end of main()."""
    c = _qc(); cut = pd.Timestamp.now(tz="UTC").timestamp() - 7*86400
    c = {k: v for k, v in c.items() if v.get("ts", 0) >= cut}
    try: json.dump(c, open(QUOTE_CACHE, "w"))
    except Exception as e: print("quote cache not saved:", e, file=sys.stderr)
def _f(x):
    try:
        x = float(x); return x if x == x else 0.0
    except Exception: return 0.0
def fallback_quote(t, ex, K, typ, r):
    """Used only when Yahoo shows no two-sided live quote (before 9:30 AM ET the bid/ask are 0).
    1) a two-sided quote cached after the signal day's 3 PM ET close; 2) the last trade price if it traded on the signal day
    (priced from the prior close). Returns (bid, ask, source) or None. Never invents a price: no recent trade, no quote."""
    key = f"{t}|{ex}|{K:g}|{typ}"
    cq = _qc().get(key)
    if cq and SIGNAL_DAY is not None:
        t_cq = pd.Timestamp(cq["ts"], unit="s", tz="UTC").tz_convert(ET)
        if t_cq >= pd.Timestamp(SIGNAL_DAY).tz_localize(ET) + pd.Timedelta(hours=15) and cq["ask"] > cq["bid"] > 0:
            return cq["bid"], cq["ask"], "cached"
    lp = _f(r.get("lastPrice")); ltd = r.get("lastTradeDate"); vol = _f(r.get("volume"))
    if lp <= 0 or vol <= 0 or ltd is None or pd.isna(ltd) or SIGNAL_DAY is None: return None
    try:
        ltd = pd.Timestamp(ltd); ltd = ltd.tz_localize("UTC") if ltd.tzinfo is None else ltd
        if ltd.tz_convert(ET).date() < SIGNAL_DAY: return None      # no trade on the signal day: too stale
    except Exception:
        return None
    b, a = _f(r.get("bid")), _f(r.get("ask"))
    if a > 0 and not (b - 0.05 <= lp <= a + 0.05): return None       # last trade disagrees with the (partial) quote: skip
    if lp < 0.50: return None                                         # penny options: a guessed spread is too unreliable
    hs = max(0.05, 0.04*lp)                                           # assumed half-spread, 4% of price (min $0.05, conservative)
    return round(max(lp-hs, 0.01), 2), round(lp+hs, 2), "prior_close"

def suggest_option(t, side, spot, atr_v, kt, ks, next_session):
    """Contract search under the user's rules: delta 0.30-0.50, 14-45 DTE, max $150 loss at the stop, buying power cap.
    Picks the contract that maximizes profit at target while 1+ contracts fit under the $150 stop loss; if even
    1 contract loses more than $150 at the stop, returns the cheapest-risk one flagged watch_only."""
    call = side == "bull"
    try:
        tk = yf.Ticker(t); exps = list(tk.options)
    except Exception as e:
        return {"error": "option chain unavailable"}
    cands = []
    for ex in exps:
        dte = (pd.Timestamp(ex).date() - next_session).days
        if 14 <= dte <= 45: cands.append((abs(dte-21), dte, ex))
    if not cands: return {"error": "no 14-45 DTE expiration listed"}
    cands.sort()
    sgn = 1 if call else -1
    stop_u = spot - sgn*ks*atr_v; tgt_u = spot + sgn*kt*atr_v
    rows = []
    for _, dte, ex in cands[:3]:
        try:
            ch = tk.option_chain(ex); tbl = ch.calls if call else ch.puts
        except Exception:
            continue
        for _, r in tbl.iterrows():
            bid, ask = _f(r.bid), _f(r.ask); qsrc = "live"
            if not (bid > 0 and ask > bid):                     # no live two-sided quote (pre-market): last good price
                fq = fallback_quote(t, ex, float(r.strike), "C" if call else "P", r)
                if fq is None: continue
                bid, ask, qsrc = fq
            mid = (bid+ask)/2; spr = ask-bid
            if mid < 0.10 or spr > max(0.10, 0.20*mid): continue   # tight spreads only
            oi = int(r.openInterest) if pd.notna(r.openInterest) else 0
            if oi < 100: continue
            if qsrc == "live" and abs(float(r.strike)/spot-1) <= 0.12:
                _qc()[f"{t}|{ex}|{float(r.strike):g}|{'C' if call else 'P'}"] = {"bid": bid, "ask": ask, "ts": pd.Timestamp.now(tz="UTC").timestamp()}
            K = float(r.strike); T0 = max(dte, 1)/365
            iv = implied_vol(mid, spot, K, T0, call)               # IV re-solved from the quote's mid so the model matches the market
            if iv is None: continue
            de = bs_delta(spot, K, T0, iv, call)
            if not (0.30 <= abs(de) <= 0.50): continue
            p0 = bs(spot, K, T0, iv, call)
            r_stop = bs(stop_u, K, max(dte-2, 1)/365, iv, call)/p0
            r_tgt = bs(tgt_u, K, max(dte-3, 1)/365, iv, call)/p0
            entry = ask                                            # conservative: pay the ask
            p_stop = max(mid*r_stop - spr/2, 0.0)                  # sell near the bid
            p_tgt = mid*r_tgt - spr/2
            loss_pc = max(entry-p_stop, 0.01)*100; prof_pc = (p_tgt-entry)*100; cost_pc = entry*100
            if prof_pc <= 0: continue
            rows.append({"ex": ex, "dte": dte, "K": K, "bid": bid, "ask": ask, "mid": mid, "iv": iv, "de": de, "oi": oi, "quoted": qsrc == "live", "qsrc": qsrc,
                         "entry": entry, "p_stop": p_stop, "p_tgt": p_tgt, "loss_pc": loss_pc, "prof_pc": prof_pc, "cost_pc": cost_pc})
    if not rows: return {"error": "no 0.30-0.50 delta contract with a usable quote (live, cached or prior-close)"}
    feas = [x for x in rows if x["loss_pc"] <= RISK_CAP and x["cost_pc"] <= OPT_BP]
    if feas:
        for x in feas:
            x["qty"] = int(max(1, min(RISK_CAP//x["loss_pc"], OPT_BP//x["cost_pc"])))
        best = sorted(feas, key=lambda x: (-(x["qty"]*x["prof_pc"]), -x["oi"]))[0]; watch = False
    else:
        best = sorted(rows, key=lambda x: x["loss_pc"])[0]; best["qty"] = 1; watch = True
    q = best["qty"]
    return {"expiry": best["ex"], "dte": best["dte"], "strike": best["K"], "type": "C" if call else "P",
            "delta": round(abs(best["de"]), 2), "bid": best["bid"], "ask": best["ask"], "mid": round(best["mid"], 2),
            "iv": round(best["iv"]*100), "oi": best["oi"], "quoted": best["quoted"], "qsrc": best["qsrc"],
            "qty": q, "cost": round(q*best["cost_pc"]), "profit": round(q*best["prof_pc"]), "loss": round(q*best["loss_pc"]),
            "loss_1": round(best["loss_pc"]), "watch_only": watch, "limit": round(best["entry"], 2),
            "stop_prem": round(max(best["p_stop"], 0.01), 2), "tgt_prem": round(best["p_tgt"], 2),
            "stop_u": round(stop_u, 2), "tgt_u": round(tgt_u, 2), "over_budget": False}

# ---------------- main ----------------
def main():
    import universe as UNI
    uni = UNI.get()
    daily = load_daily(uni["live"])
    for t in TICKERS:
        if t not in daily:
            try: daily.update(load_daily([t]))
            except Exception: pass
    BT = set(uni["backtest"]) & set(daily)
    print("universe:", uni["sources"], "backtest", len(BT), "live", len(daily))
    if _FILL_LOG: print("filled missing daily closes from intraday bars:", len(_FILL_LOG), sorted({x[1] for x in _FILL_LOG}))
    if "SPY" not in daily: raise SystemExit("SPY daily data missing")
    spy = daily["SPY"]
    asof = max(df.index[-1] for df in daily.values())
    oos_start = asof - pd.Timedelta(days=OOS_DAYS)
    global SIGNAL_DAY; SIGNAL_DAY = asof.date()
    # next session (skip weekends; holidays not modeled)
    ns = (asof + pd.Timedelta(days=1)).date()
    while ns.weekday() >= 5: ns += dt.timedelta(days=1)

    feats, sigs, pills = {}, {}, {}
    trades = {}   # (setup, side, variant) -> list
    for t, df in daily.items():
        f = daily_features(df, spy); feats[t] = f
        s, pu, pd_ = daily_conditions(f); sigs[t] = s; pills[t] = (pu, pd_)
        for (code, side), mask in s.items():
            if t not in BT: continue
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
                live.append({"src": uni["src"].get(t, "?"), "ticker": t, "code": code, "side": side, "name": r["name"], "validated": r["validated"],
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
    seen = {}; ded = []
    for l in live:
        k = (l["ticker"], l["side"])
        if k in seen:
            if l["validated"] and seen[k]["validated"]: seen[k]["also"] = seen[k].get("also", []) + [l["name"]]
            continue
        seen[k] = l; ded.append(l)
    live = ded
    # at most one energy put: energy names move together, so only the best-paying one stays tradable
    en = [l for l in live if l["side"] == "bear" and l["ticker"] in ENERGY and l["validated"]
          and not l["option"].get("error") and not l["option"].get("watch_only")]
    if len(en) > 1:
        en.sort(key=lambda l: (-l["option"]["profit"], l["option"]["loss"]))
        for l in en[1:]:
            l["option"]["watch_only"] = True
            l["option"]["watch_reason"] = f"second energy put (max one: energy names move together; {en[0]['ticker']} is the energy pick)"

    # A+ STOCK (long shares) setups - same data, signals and split
    stocks = None
    try:
        import stocks as STK
        stocks = STK.run(daily, feats, sigs, oos_start, asof, intra, bt=BT)
    except Exception as e:
        print("stock setups skipped:", e, file=sys.stderr)
    out = {"generated_et": now_et().strftime("%a %b %-d, %Y %-I:%M %p ET"), "asof": asof.strftime("%a %b %-d, %Y"),
           "next_session": ns.strftime("%a %b %-d, %Y"), "oos_start": oos_start.strftime("%b %-d, %Y"),
           "daily_start": min(df.index[0] for df in daily.values()).strftime("%b %-d, %Y"),
           "tickers": len(BT), "tickers_live": len(daily), "universe": uni, "intraday_ok": intra_ok, "results": results, "live": live, "watch": watch,
           "variants": VARIANTS, "hold_days": HOLD_DAYS, "budget": BUDGET, "stocks": stocks}
    with open(os.path.join(HERE, "setups.json"), "w") as fh: json.dump(out, fh, indent=1, default=str)
    from render import render
    html = render(out)
    with open(os.path.join(HERE, "section.html"), "w") as fh: fh.write(html)
    save_quote_cache()
    print(f"ok asof={out['asof']} live={len(live)} watch={len(watch)} results={len(results)}")

if __name__ == "__main__":
    main()
