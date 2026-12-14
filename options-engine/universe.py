"""Dynamic candidate universe for the A+ engine.

Sources (each logged ok/failed; any failure degrades gracefully):
  yahoo screeners  most_actives, day_gainers, day_losers, (+ trending)   -> "movers"
  MSN Money        markets page embedded quotes (no login)                -> "movers"
  Wikipedia        S&P 500 + Nasdaq-100 constituents                       -> "static" liquid list
  built-in         STATIC_LIQUID (liquid ETFs + mega caps) always merged   -> "static"
The ORIGINAL 20 tickers are always kept.

Filters: US-listed, last close >= $10, 50-day avg volume >= 2.0M shares and avg $ volume >= $75M,
and a liquid option chain (monthly or ~21 DTE expiry within 14-45 DTE; at least 50% of the 6 nearest-the-money quotes have a spread <= $0.15 or <= 20% of mid
(weekend snapshots are stale/wide, so limits are loose; re-check the live quote before entering),
and open interest >= 500 across those 6 strikes; if the chain is unquoted, open interest alone >= 2,000).
Backtest universe = fixed 20 + static liquid names (NOT today's movers) to limit survivorship bias.
Live-scan universe = backtest universe + today's movers that pass the same filters.
"""
import json, os, re, time, io, datetime as dt, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, yfinance as yf, requests
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
YUA = {"User-Agent": "Mozilla/5.0"}   # Yahoo returns 429 to the long Chrome UA from this box
MIN_PRICE, MIN_AVG_VOL, MIN_DOLLAR_VOL = 10.0, 2_000_000, 75_000_000
MAX_SPREAD, MAX_SPREAD_ABS, MIN_OI, MIN_OI_UNQUOTED = 0.20, 0.15, 500, 2000
CAP_STATIC, CAP_MOVERS = 130, 35

STATIC_LIQUID = ("SPY QQQ IWM DIA XLF XLE XLK XLV XLY XLP XLI XLU XLB XLC SMH SOXX XBI ARKK TLT HYG LQD GLD SLV USO UNG EEM EFA FXI KRE XOP GDX "
 "AAPL MSFT NVDA AMZN GOOGL GOOG META TSLA AVGO NFLX AMD INTC MU QCOM CSCO ORCL ADBE CRM IBM TXN AMAT LRCX PLTR UBER SHOP SNOW PANW CRWD NOW "
 "JPM BAC WFC C GS MS V MA PYPL SCHW XOM CVX OXY COP SLB UNH JNJ PFE MRK LLY ABBV BMY MRNA CVS WMT COST HD LOW TGT NKE SBUX MCD KO PEP DIS "
 "BA CAT DE GE F GM LMT RTX T VZ CMCSA COIN HOOD MSTR SOFI RIVN NIO BABA ABNB DKNG").split()
FIXED = ["SPY","QQQ","IWM","NVDA","TSLA","AAPL","AMD","AMZN","AVGO","GOOGL","MU","PLTR",
         "COIN","HOOD","MSTR","CRWD","CRWV","IREN","NBIS","MRNA","NOW","ORCL","DELL","BE","ORKA","RKLB"]

def _ok(s): return bool(re.fullmatch(r"[A-Z]{1,5}", s or ""))

def yahoo_lists(log):
    out = {}
    for scr in ("most_actives", "day_gainers", "day_losers"):
        for host in ("query1", "query2"):
            try:
                r = requests.get(f"https://{host}.finance.yahoo.com/v1/finance/screener/predefined/saved",
                                 params={"scrIds": scr, "count": 100}, headers=YUA, timeout=20)
                q = r.json()["finance"]["result"][0]["quotes"]
                out[scr] = [x["symbol"] for x in q if x.get("quoteType") == "EQUITY" or x.get("quoteType") == "ETF"]
                log[f"yahoo:{scr}"] = f"ok ({len(out[scr])})"; break
            except Exception as e:
                log[f"yahoo:{scr}"] = f"failed ({type(e).__name__})"
    try:
        r = requests.get("https://query1.finance.yahoo.com/v1/finance/trending/US", params={"count": 50}, headers=YUA, timeout=20)
        out["trending"] = [x["symbol"] for x in r.json()["finance"]["result"][0]["quotes"]]
        log["yahoo:trending"] = f"ok ({len(out['trending'])})"
    except Exception as e:
        log["yahoo:trending"] = f"failed ({type(e).__name__})"
    return out

def msn_list(log):
    try:
        syms = []; t = ""
        for attempt in range(4):
            t = requests.get("https://www.msn.com/en-us/money/markets", headers=UA, timeout=25).text
            if '"symbol":"' in t: break
            time.sleep(3*(attempt+1))
        for m in re.finditer(r'"securityType":"(stock|etf|fund)"[^{}]{0,400}?"symbol":"([A-Z.]{1,5})"', t):
            syms.append(m.group(2))
        if not syms:
            syms = [s for s in re.findall(r'"symbol":"([A-Z]{1,5})"', t)]
        syms = list(dict.fromkeys(syms))
        log["msn:markets-page"] = f"ok ({len(syms)})" if syms else "failed (no symbols)"
        return syms
    except Exception as e:
        log["msn:markets-page"] = f"failed ({type(e).__name__})"; return []

def wiki_lists(log):
    out = []
    for name, url, col in (("sp500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"),
                           ("nasdaq100", "https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker")):
        try:
            html = requests.get(url, headers=UA, timeout=25).text
            tabs = pd.read_html(io.StringIO(html))
            syms = []
            for tb in tabs:
                if col in tb.columns: syms = [str(x).replace(".", "-") for x in tb[col].tolist()]; break
            syms = [s for s in syms if re.fullmatch(r"[A-Z]{1,5}(-[A-Z])?", s)]
            log[f"wikipedia:{name}"] = f"ok ({len(syms)})" if syms else "failed (table not found)"
            out += syms
        except Exception as e:
            log[f"wikipedia:{name}"] = f"failed ({type(e).__name__})"
    return list(dict.fromkeys(out))

def px_filter(tickers):
    """price / volume filter from 3 months of daily bars (one bulk download)."""
    keep = {}
    tickers = list(dict.fromkeys(tickers))
    for i in range(0, len(tickers), 150):
        chunk = tickers[i:i+150]
        try:
            d = yf.download(chunk, period="4mo", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
        except Exception:
            continue
        for t in chunk:
            try:
                df = d[t].dropna(how="all").dropna(subset=["Close", "Volume"])
                if len(df) < 40: continue
                px = float(df.Close.iloc[-1]); v50 = float(df.Volume.tail(50).mean()); dv = float((df.Close*df.Volume).tail(50).mean())
                keep[t] = {"px": px, "vol": v50, "dvol": dv,
                           "ok": px >= MIN_PRICE and v50 >= MIN_AVG_VOL and dv >= MIN_DOLLAR_VOL}
            except Exception:
                pass
    return keep

def _opt_check_once(t, px):
    try:
        tk = yf.Ticker(t); exps = tk.options
        today = dt.date.today()
        inwin = [(e, (pd.Timestamp(e).date()-today).days) for e in exps]
        inwin = [(e, d) for e, d in inwin if 14 <= d <= 45]
        if not inwin: return t, False, "no 14-45 DTE expiry"
        monthly = [e for e, d in inwin if 15 <= pd.Timestamp(e).day <= 21 and pd.Timestamp(e).weekday() == 4]
        pick = list(dict.fromkeys(monthly[:1] + [sorted(inwin, key=lambda x: abs(x[1]-21))[0][0]]))
        best = (False, "")
        for e in pick:
            ch = tk.option_chain(e)
            oi = 0; sp = []
            for tb in (ch.calls, ch.puts):
                tb = tb.assign(d=(tb.strike-px).abs()).sort_values("d").head(3)
                oi += int(tb.openInterest.fillna(0).sum())
                for _, r in tb.iterrows():
                    b, a = float(r.bid or 0), float(r.ask or 0)
                    if b > 0 and a > 0: sp.append(1.0 if ((a-b) <= MAX_SPREAD_ABS or (a-b)/((a+b)/2) <= MAX_SPREAD) else 0.0)
            if len(sp) >= 4:
                frac = float(np.mean(sp)); ok = frac >= 0.5 and oi >= MIN_OI
                why = f"{e}: {frac*100:.0f}% of near-money quotes within spread limit, OI {oi}"
            else:
                ok = oi >= MIN_OI_UNQUOTED; why = f"{e}: unquoted, OI {oi}"
            if ok: return t, True, why
            best = (False, why)
        return t, False, best[1]
    except Exception as e:
        if "ate" in type(e).__name__ or "429" in str(e) or "Too Many" in str(e): raise
        return t, False, f"chain error {type(e).__name__}"

CACHE = os.path.join(HERE, "option_cache.json")
def opt_check(t, px, cache):
    c = cache.get(t)
    if c and time.time() - c["ts"] < 5*86400: return t, c["ok"], c["why"] + " (cached)", False
    for attempt in range(5):
        try:
            _, ok, why = _opt_check_once(t, px)
            cache[t] = {"ts": time.time(), "ok": ok, "why": why}
            time.sleep(0.15)
            return t, ok, why, False
        except Exception:
            time.sleep(4*(attempt+1))
    if c: return t, c["ok"], c["why"] + " (stale cache, rate-limited)", True
    return t, False, "rate-limited, unchecked", True

def build():
    log = {}; t0 = time.time()
    yl = yahoo_lists(log); msn = msn_list(log); wiki = wiki_lists(log)
    movers = []
    for k, v in yl.items(): movers += v
    movers += msn
    movers = [s for s in dict.fromkeys(movers) if _ok(s)]
    static = list(dict.fromkeys(FIXED + wiki + STATIC_LIQUID))
    log["static-list"] = f"{len(static)} names (wikipedia {'used' if wiki else 'FAILED, built-in list only'} + built-in liquid list)"
    src = {s: "fixed" for s in FIXED}
    for s in static: src.setdefault(s, "static")
    for s in movers: src.setdefault(s, "movers")
    cand = list(src)
    stats = px_filter(cand)
    log["price-volume-filter"] = f"{sum(1 for v in stats.values() if v['ok'])} of {len(stats)} pass"
    passers = sorted([t for t in cand if t in stats and stats[t]["ok"] and t not in FIXED], key=lambda t: -stats[t]["dvol"])
    st_pool = [t for t in passers if src[t] == "static"][:CAP_STATIC*2]
    mv_pool = [t for t in passers if src[t] == "movers"][:CAP_MOVERS*3]
    chk_names = FIXED + st_pool + mv_pool
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(lambda t: opt_check(t, stats[t]["px"] if t in stats else 100.0, cache), chk_names))
    json.dump(cache, open(CACHE, "w"))
    optok = {t: (ok, why) for t, ok, why, _ in res}
    nrl = sum(1 for r in res if r[3])
    if nrl: log["option-rate-limited"] = f"{nrl} names unchecked/stale after retries (Yahoo 429)"
    log["option-liquidity-filter"] = f"{sum(1 for v in optok.values() if v[0])} of {len(optok)} pass"
    fixed_kept = list(FIXED)   # always kept (flagged if they fail a filter)
    st = [t for t in st_pool if optok.get(t, (False,))[0]][:CAP_STATIC-len(FIXED)]
    mv = [t for t in mv_pool if optok.get(t, (False,))[0]][:CAP_MOVERS]
    backtest = fixed_kept + st
    live = backtest + mv
    flags = {t: ("fixed list fails filter: " + stats.get(t, {}).get("why", "") if False else "") for t in FIXED}
    fixed_fail = [t for t in FIXED if not (t in stats and stats[t]["ok"] and optok.get(t, (False,))[0])]
    info = {"sources": log, "n_backtest": len(backtest), "n_live": len(live), "n_movers": len(mv),
            "n_candidates": len(cand), "backtest": backtest, "live": live, "movers": mv, "src": {t: src[t] for t in live},
            "fixed_failing_filters": fixed_fail, "seconds": round(time.time()-t0),
            "filters": {"min_price": MIN_PRICE, "min_avg_vol": MIN_AVG_VOL, "min_dollar_vol": MIN_DOLLAR_VOL,
                        "max_spread": MAX_SPREAD, "max_spread_abs": MAX_SPREAD_ABS, "min_oi": MIN_OI}}
    return info

def fallback(log=None):
    b = list(dict.fromkeys(FIXED + STATIC_LIQUID))[:CAP_STATIC]
    return {"sources": {"fallback": "universe build failed; fixed 20 + built-in liquid list, no option-chain filter"}, "n_backtest": len(b),
            "n_live": len(b), "n_movers": 0, "n_candidates": len(b), "backtest": b, "live": b, "movers": [], "src": {t: "static" for t in b},
            "fixed_failing_filters": [], "seconds": 0,
            "filters": {"min_price": MIN_PRICE, "min_avg_vol": MIN_AVG_VOL, "min_dollar_vol": MIN_DOLLAR_VOL, "max_spread": MAX_SPREAD, "max_spread_abs": MAX_SPREAD_ABS, "min_oi": MIN_OI}}

def get():
    try:
        info = build()
        if info["n_backtest"] < 30: raise RuntimeError("universe too small")
        json.dump(info, open(os.path.join(HERE, "universe.json"), "w"), indent=1)
        return info
    except Exception as e:
        print("universe build failed:", e)
        p = os.path.join(HERE, "universe.json")
        if os.path.exists(p):
            info = json.load(open(p)); info["sources"]["note"] = f"live build failed ({e}); used last good universe.json"; return info
        return fallback()

if __name__ == "__main__":
    i = get()
    print(json.dumps({k: v for k, v in i.items() if k not in ("backtest", "live", "src")}, indent=1))
    print(len(i["backtest"]), len(i["live"]), i["movers"])
