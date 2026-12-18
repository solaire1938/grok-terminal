"""Renders setups.json into the HTML section injected into the Grok Bot Terminal page."""
import html as H

def f1(x, d=1): return "—" if x is None else f"{x:.{d}f}"
def money(x): return "—" if x is None else (f"+${x:,.0f}" if x >= 0 else f"−${abs(x):,.0f}")
def pct(x): return "—" if x is None else (f"+{x:.2f}%" if x >= 0 else f"−{abs(x):.2f}%")
def side_badge(s): return '<span class="os-bull">CALLS ▲</span>' if s == "bull" else '<span class="os-bear">PUTS ▼</span>'

def stat_cells(s, warn_n=30):
    if not s or s.get("n", 0) == 0: return '<td colspan="7" class="os-mut">no trades</td>'
    w = ' <span class="os-warn" title="Small sample">⚠ small n</span>' if s["n"] < warn_n else ""
    return (f'<td>{s["n"]}{w}</td><td>{f1(s["win"],0)}%</td><td>{pct(s["avg_win"])} / {pct(s["avg_loss"])}</td>'
            f'<td>{pct(s["exp_pct"])} <span class="os-mut">({s["exp_R"]:+.2f}R)</span></td><td>{s["mdd_R"]:.1f}R</td>'
            f'<td>{f1(s["opt_win"],0)}%</td><td>{money(s["opt_exp"])} <span class="os-mut">(DD {money(-s["opt_mdd"])})</span></td>')

CSS = """
<style>
.os-wrap{border:1px solid #2a2c33;border-radius:12px;background:#121318;padding:16px 16px 6px;margin:0 0 26px;}
.os-wrap h2{font-size:20px;margin:0 0 4px;font-weight:700;}
.os-sub{color:#a3a7b3;font-size:13.5px;line-height:1.5;margin:0 0 12px;}
.os-tbl{width:100%;border-collapse:collapse;font-size:13px;margin:6px 0 14px;font-variant-numeric:tabular-nums;}
.os-tbl th{color:#a3a7b3;text-align:left;font-weight:600;padding:7px 8px;border-bottom:1px solid #2a2c33;white-space:nowrap;}
.os-tbl td{padding:7px 8px;border-bottom:1px solid #1f2128;vertical-align:top;}
.os-scroll{overflow-x:auto;}
.os-bull{color:#2fd38a;font-weight:700;white-space:nowrap}.os-bear{color:#ff5c6c;font-weight:700;white-space:nowrap}
.os-mut{color:#80859a}.os-warn{color:#ffb020;font-size:11.5px;white-space:nowrap}
.os-grade{display:inline-block;padding:1px 7px;border-radius:6px;font-weight:700;font-size:12px}
.os-ap{background:#12351f;color:#2fd38a;border:1px solid #2fd38a55}.os-b{background:#33280f;color:#ffb020;border:1px solid #ffb02055}
.os-wrap details{margin:4px 0 12px}.os-wrap summary{cursor:pointer;color:#3de0ff;font-size:14px;font-weight:600;margin:0 0 6px}
.os-ex{font-size:13.5px;line-height:1.55;color:#cfd6ea;background:#141a2a;border:1px solid #2b3a66;border-radius:10px;padding:12px 14px;margin:0 0 14px}
.os-ex li{margin:3px 0}
.os-none{background:#1a1b21;border:1px dashed #3a3d47;border-radius:10px;padding:12px 14px;font-size:14px;color:#cfd2da;margin:4px 0 14px}
</style>
"""

def usd(x): return "—" if x is None else (f"+${x:,.0f}" if x >= 0 else f"−${abs(x):,.0f}")

def stock_cells(s):
    if not s or s.get("n", 0) == 0: return '<td colspan="6" class="os-mut">no trades</td>'
    w = ' <span class="os-warn" title="Small sample">⚠ small n</span>' if s["n"] < 30 else ""
    pf = "—" if s.get("pf") is None else f'{s["pf"]:.2f}'
    return (f'<td>{s["n"]}{w}</td><td>{f1(s["win"],0)}%</td><td>{pct(s["avg_win"])} / {pct(s["avg_loss"])}</td>'
            f'<td>{pct(s["exp_pct"])} <span class="os-mut">({s["exp_R"]:+.2f}R)</span></td>'
            f'<td>{usd(s["usd_exp"])} <span class="os-mut">(total {usd(s["usd_total"])}, DD {usd(-s["usd_mdd"])})</span></td><td>{pf}</td>')

def render_stocks(d, k):
    o = ['<div id="aplus-stocks" style="border-top:1px solid #2a2c33;margin-top:8px;padding-top:14px">']
    o.append('<h2>📈 A+ Stock Setups (long shares only)</h2>')
    if not k:
        o.append('<div class="os-none">Stock setups could not be computed in this build.</div></div>'); return "\n".join(o)
    res = k["results"]; passed = [r for r in res if r["validated"]]; failed = [r for r in res if not r["validated"]]
    o.append(f'<p class="os-sub">Same backtest universe ({d["tickers"]} liquid tickers; live scan {d.get("tickers_live", d["tickers"])}), signals, data and in-sample / out-of-sample split as the options above, but traded as <b>long shares</b> '
             f'(Robinhood can\'t short). Costs: $0 commission, {k["slip"]*100:.2f}% slippage on entry and on exit. Entry at the next open. '
             f'Sizing: shares = floor(${k["risk"]:,.0f} ÷ (entry − stop)), capped by ${k["bp"]:,.2f} buying power, so a stop-out loses about ${k["risk"]:,.0f} at most '
             '(a gap through the stop can lose more). A type passes only if in-sample <b>and</b> out-of-sample expectancy after costs are positive '
             f'with at least {k["min_oos"]} out-of-sample trades. <b>Not financial advice.</b></p>')
    live = [l for l in k["live"] if l["validated"]]
    if not passed:
        o.append('<div class="os-none"><b>No stock setup passed the backtest.</b> Every long-share setup type lost money out-of-sample after costs, '
                 'so none is offered as A+. No stock trades for ' + H.escape(d["next_session"]) + '. Failed types are listed below (hidden by default) for honesty.</div>')
    elif live:
        o.append('<div class="os-scroll"><table class="os-tbl"><thead><tr><th>Ticker</th><th>Setup</th><th>Entry (est.)</th><th>Stop</th><th>Target</th>'
                 '<th>Shares</th><th>Cost</th><th>Profit at target</th><th>Loss at stop</th><th>Out-of-sample</th></tr></thead><tbody>')
        for l in live:
            s = l["oos"]
            o.append(f'<tr><td><b>{l["ticker"]}</b></td><td>{H.escape(l["name"])}<br><span class="os-mut">time stop {l["hold"]}</span></td>'
                     f'<td>${l["entry"]:,.2f}</td><td class="os-bear">${l["stop"]:,.2f}</td><td class="os-bull">${l["target"]:,.2f}</td>'
                     f'<td>{l["shares"]}</td><td>${l["cost"]:,.0f}</td><td class="os-bull">{usd(l["profit"])}</td><td class="os-bear">{usd(-l["loss"])}</td>'
                     f'<td>{s["n"]} trades · {s["win"]:.0f}% win · {usd(s["usd_exp"])}/trade</td></tr>')
        o.append('</tbody></table></div>')
    else:
        o.append('<div class="os-none"><b>No A+ stock setups today.</b> A setup type passed the backtest, but none fired at the last close.</div>')
    def table(rows):
        t = ['<div class="os-scroll"><table class="os-tbl"><thead><tr><th>Setup</th><th>Exit rule</th><th>Sample</th><th>Trades</th><th>Win %</th>'
             '<th>Avg win / avg loss</th><th>Expectancy after costs</th><th>$ per trade at $150 risk</th><th>Profit factor</th><th>Grade</th></tr></thead><tbody>']
        for r in rows:
            c = r["chosen"]
            ex = f'target {c["target_atr"]:.2g}×ATR, stop {c["stop_atr"]:.2g}×ATR, {r["hold"]}'
            g = '<span class="os-grade os-ap">passed</span>' if r["validated"] else '<span class="os-grade os-b">failed backtest</span>'
            for lab, key in (("In-sample", "is"), ("Out-of-sample", "oos")):
                first = key == "is"
                t.append('<tr>' + (f'<td rowspan="2"><b>{H.escape(r["name"])}</b></td><td rowspan="2" class="os-mut">{ex}</td>' if first else "")
                         + f'<td>{lab}</td>{stock_cells(c[key])}' + (f'<td rowspan="2">{g}</td>' if first else "") + '</tr>')
        t.append('</tbody></table></div>'); return "".join(t)
    if passed:
        o.append('<p class="os-sub"><b>Passing stock setup types</b></p>' + table(passed))
    if failed:
        intra = next((r for r in res if r["kind"] == "intraday"), None)
        note = (f' Intraday (last ~60 days of 5-minute bars) had long trades from {intra["span"][0]} to {intra["span"][1]} (in-sample before {intra["cut"]}).' if intra and intra.get("span") else
                ' Intraday 5-minute data was unavailable in this build, so only daily setups were tested.')
        o.append(f'<details><summary>Failed stock setup types ({len(failed)}) — hidden by default</summary>'
                 f'<p class="os-sub">Daily exit rule picked on in-sample expectancy from {len(k["holds"])*5} target/stop/hold combinations; out-of-sample never used for tuning.{note}</p>'
                 + table(failed) + '</details>')
    gl = k["goal"]
    o.append(f'<p class="os-sub"><b>$1,000 goal vs the $150 cap:</b> with a 1 ATR stop and a 2 ATR target, $150 of risk makes about $300 at target; '
             f'reaching ${gl:,.0f} needs a target 5× the stop distance, which these setups don\'t hit often enough to be profitable. The cap wins.</p>')
    o.append('</div>')
    return "\n".join(o)

def render(d):
    o = []
    o.append(CSS)
    o.append('<section class="os-wrap" id="aplus-options">')
    o.append('<h2>⭐ A+ Options Setups</h2>')
    o.append(f'<p class="os-sub">Signals from the close of <b>{d["asof"]}</b> for entry on <b>{d["next_session"]}</b>. '
             f'Each trade is sized so the stop loses at most $150 (the cap wins over the $1,000 profit goal). Built {H.escape(d["generated_et"])}. '
             'Only flagged when trend, VWAP/level, volume, momentum and the SPY trend all agree. <b>Not financial advice.</b></p>')
    live = d["live"]
    def tradeable(l): 
        op = l.get("option", {}); return l["validated"] and not op.get("error") and not op.get("watch_only")
    A = [l for l in live if tradeable(l)]
    W = [l for l in live if l["validated"] and not tradeable(l)]
    B = [l for l in live if not l["validated"]]
    def rows(ls, mode):
        t = ['<div class="os-scroll"><table class="os-tbl"><thead><tr><th>#</th><th>Ticker</th><th>Side / setup</th>'
             '<th>Contract (estimate)</th><th>Qty / cost</th><th>Profit at target</th><th>Loss at stop</th><th>Limit · stop · target (premium)</th>'
             '<th>Underlying stop / target</th><th>Out-of-sample stats</th></tr></thead><tbody>']
        for i, l in enumerate(ls, 1):
            op = l.get("option", {}); s = l["oos"]
            names = H.escape(l["name"]) + ("".join(f' + {H.escape(x)}' for x in l.get("also", [])))
            src = {"fixed": "your list", "static": "liquid list", "movers": "today's movers"}.get(l.get("src"), l.get("src", ""))
            tk = (f'<td><b>{l["ticker"]}</b><br><span class="os-mut">${l["close"]:,.2f} · RVOL {l["rvol"]:.1f} · RSI {l["rsi"]:.0f}<br>from {src}</span></td>'
                  f'<td>{side_badge(l["side"])}<br>{names}</td>')
            if op.get("error"):
                rest = f'<td colspan="6" class="os-mut">{H.escape(op["error"])}: watch only, no tradable contract under the rules</td>'
            else:
                wo = (f' <span class="os-warn">watch-only: {H.escape(op["watch_reason"])}</span>' if op.get("watch_reason") else
                      ' <span class="os-warn">watch-only: 1 contract risks more than $150</span>') if op["watch_only"] else ""
                qs = op.get("qsrc", "live")
                if qs == "prior_close":
                    wo += ' <span class="os-warn" title="Yahoo shows no live bid/ask before 9:30 AM ET, so this contract is priced from its last trade on the signal day plus an assumed 4% half-spread.">⏱ priced from prior close, recheck after 9:30 AM ET</span>'
                elif qs == "cached":
                    wo += ' <span class="os-warn" title="Last two-sided quote saved after the signal day close.">⏱ priced from prior-session quote, recheck after 9:30 AM ET</span>'
                ba = "est. bid/ask" if qs != "live" else "bid/ask"
                rest = (f'<td><b>{l["ticker"]} {op["strike"]:g}{op["type"]}</b> exp {op["expiry"]} ({op["dte"]}d)<br>'
                        f'<span class="os-mut">Δ {op["delta"]:.2f} · {ba} {op["bid"]:.2f}/{op["ask"]:.2f} · OI {op["oi"]:,}</span>{wo}</td>'
                        f'<td>{op["qty"]} × ${op["ask"]*100:,.0f}<br><b>≈ ${op["cost"]:,}</b></td>'
                        f'<td class="os-bull">+${op["profit"]:,}</td><td class="os-bear">−${op["loss"]:,}</td>'
                        f'<td>limit ≈ ${op["limit"]:.2f}<br><span class="os-bear">stop ≈ ${op["stop_prem"]:.2f}</span> · <span class="os-bull">target ≈ ${op["tgt_prem"]:.2f}</span></td>'
                        f'<td>{op["stop_u"]:,.2f} / {op["tgt_u"]:,.2f}<br><span class="os-mut">time stop {d["hold_days"]} trading days</span></td>')
            st = (f'{s["n"]} trades · {s["win"]:.0f}% win · {pct(s["exp_pct"])}/trade<br><span class="os-mut">modeled option {money(s["opt_exp"])} per $1k</span>') if s.get("n") else '<span class="os-mut">—</span>'
            t.append(f'<tr><td>{i}</td>{tk}{rest}<td>{st}</td></tr>')
        t.append('</tbody></table></div>'); return "".join(t)
    if A:
        o.append('<p class="os-sub"><b>A+ options setups for ' + H.escape(d['next_session']) + '</b> (passed the backtest; max $150 loss at the stop, delta 0.30-0.50, 14+ days out, MCP buying power $2,145.60; at most one energy put). '
                 'Profit at target is what the $150 cap allows, usually well under $1,000.</p>' + rows(A, "a"))
        tot = sum(l["option"]["cost"] for l in A)
        bp = d["stocks"]["bp"] if d.get("stocks") else 2145.60
        if any(l["option"].get("qsrc", "live") != "live" for l in A):
            o.append('<p class="os-sub"><span class="os-warn">⏱ Prior-close pricing:</span> before 9:30 AM ET Yahoo has no live bid/ask, so rows flagged ⏱ use the contract\'s last trade from the signal day with an assumed 4% half-spread (entry at the ask). '
                     'Cost, profit and loss are estimates: <b>recheck the live quote after 9:30 AM ET</b> and resize so the stop still loses $150 or less.</p>')
        o.append(f'<p class="os-sub">Taking every row above would cost about ${tot:,.0f} against ${bp:,.2f} buying power, and these puts are correlated (a market bounce hits them together), so pick a few rather than all.</p>')
    else:
        o.append('<div class="os-none"><b>No tradable A+ options setups today.</b> Nothing that passed the backtest fits the $150 stop-loss cap at the last close. '
                 'Sitting out is a valid trade.</div>')
    if W:
        o.append(f'<details><summary>Watch-only A+ signals ({len(W)}): the setup fired but 1 contract risks more than $150 at the stop</summary>' + rows(W, "w") + '</details>')
    if B:
        o.append(f'<details><summary>Signals from setup types that failed the backtest ({len(B)}): not trades, shown for transparency</summary>' + rows(B, "b") + '</details>')
    u = d.get("universe") or {}
    if u:
        lg = u.get("sources", {}); fl = u.get("filters", {})
        o.append('<details><summary>Scan universe: where the tickers came from</summary><div class="os-ex"><ul>'
                 + "".join(f'<li><b>{H.escape(k)}</b>: {H.escape(str(v))}</li>' for k, v in lg.items()) +
                 f'<li><b>Filters</b>: US-listed, last close ≥ ${fl.get("min_price",10):,.0f}, 50-day avg volume ≥ {fl.get("min_avg_vol",0)/1e6:.1f}M shares and ≥ ${fl.get("min_dollar_vol",0)/1e6:.0f}M traded per day, '
                 f'and a liquid option chain (open interest ≥ {fl.get("min_oi",0)} near the money, tight bid/ask on most near-the-money strikes). Your original 20 tickers are always scanned.</li>'
                 f'<li><b>Size</b>: backtest universe {u.get("n_backtest")} tickers (your 20 + the liquid S&amp;P 500 / ETF list). Live scan {u.get("n_live")} tickers (adds {u.get("n_movers")} of today\'s movers that pass the same filters: {H.escape(", ".join(u.get("movers", [])))}).</li>'
                 '<li><b>Survivorship bias</b>: the backtest runs on today\'s liquid S&amp;P 500 members and ETFs, not on names that were delisted or dropped out of the index, which flatters results somewhat. '
                 'Today\'s movers are deliberately <b>not</b> in the backtest (picking yesterday\'s winners would bias it much more); they are only scanned for live signals with the stats of the setup type.</li>'
                 + (f'<li><b>Your tickers that fail the filters (still scanned)</b>: {H.escape(", ".join(u["fixed_failing_filters"]))}</li>' if u.get("fixed_failing_filters") else "") +
                 '</ul></div></details>')
    if d["watch"]:
        items = ", ".join(f'{w["ticker"]} {"calls" if w["side"]=="bull" else "puts"} (missing {"/".join(w["missing"])})' for w in d["watch"][:12])
        o.append(f'<p class="os-sub"><b>Close, but not A+ (4 of 5 pillars):</b> {H.escape(items)}. Watch only; not a signal.</p>')

    o.append('<details><summary>Backtested stats by setup type (tap to open)</summary>')
    o.append(f'<p class="os-sub">Daily setups: backtest on {d["tickers"]} liquid tickers (live scan covers {d.get("tickers_live", d["tickers"])}), data from {d["daily_start"]} to {d["asof"]}. '
             f'<b>In-sample</b> = before {d["oos_start"]} (used to pick the exit). <b>Out-of-sample</b> = {d["oos_start"]} onward (never used for tuning). '
             'Intraday setups use the last ~60 trading days of 5-minute bars (first 60% in-sample, last 40% out-of-sample). '
             'Win rate and % are on the <b>underlying stock move</b>. "Modeled option" re-prices an at-the-money option with Black-Scholes at '
             'entry and exit (historical volatility as IV, 2.5% slippage each way) per $1,000; it is an estimate, not real option fills.</p>')
    o.append('<div class="os-scroll"><table class="os-tbl"><thead><tr><th>Setup</th><th>Side</th><th>Exit rule</th><th>Sample</th><th>Trades</th><th>Win %</th>'
             '<th>Avg win / avg loss</th><th>Expectancy / trade</th><th>Max DD</th><th>Opt. win %</th><th>Modeled option $/trade per $1k</th><th>Grade</th></tr></thead><tbody>')
    for r in d["results"]:
        c = r["chosen"]
        ex = f'target {c["target_atr"]:g}×ATR, stop {c["stop_atr"]:g}×ATR, {r["hold"]}'
        if r["kind"] == "intraday": ex = f'target {c["target_atr"]*0.3:.2f}×ATR, stop {c["stop_atr"]*0.3:.2f}×ATR, {r["hold"]}'
        g = '<span class="os-grade os-ap">validated</span>' if r["validated"] else '<span class="os-grade os-b">not validated</span>'
        for lab, key in (("In-sample", "is"), ("Out-of-sample", "oos")):
            first = key == "is"
            o.append('<tr>' + (f'<td rowspan="2"><b>{H.escape(r["name"])}</b></td><td rowspan="2">{side_badge(r["side"])}</td><td rowspan="2" class="os-mut">{ex}</td>' if first else "")
                     + f'<td>{lab}</td>{stat_cells(c[key])}' + (f'<td rowspan="2">{g}</td>' if first else "") + '</tr>')
    o.append('</tbody></table></div></details>')

    o.append('<details><summary>The win-rate trade-off (why we don\'t chase 95%)</summary>')
    o.append('<p class="os-sub">Same entries, different exits, all trades pooled (in-sample + out-of-sample). Closer targets and wider stops raise the win rate but shrink wins and grow losses. The exit used above was picked on <b>in-sample expectancy</b>, not win rate.</p>')
    o.append('<div class="os-scroll"><table class="os-tbl"><thead><tr><th>Setup</th><th>Side</th><th>Target / stop (ATR)</th><th>Trades</th><th>Win %</th><th>Avg win / avg loss</th><th>Expectancy</th></tr></thead><tbody>')
    for r in d["results"]:
        for gr in r["grid"]:
            a, b = gr["is"], gr["oos"]; n = a.get("n", 0) + b.get("n", 0)
            if n == 0: continue
            def comb(k):
                return (a.get(k, 0)*a.get("n", 0) + b.get(k, 0)*b.get("n", 0))/n
            wa = a.get("win", 0)/100*a.get("n", 0); wb = b.get("win", 0)/100*b.get("n", 0); wins = wa+wb; losses = n-wins
            aw = (a.get("avg_win", 0)*wa + b.get("avg_win", 0)*wb)/wins if wins else 0
            al = (a.get("avg_loss", 0)*(a.get("n", 0)-wa) + b.get("avg_loss", 0)*(b.get("n", 0)-wb))/losses if losses else 0
            mult = 0.3 if r["kind"] == "intraday" else 1
            mark = " ◀ used" if (gr["target_atr"], gr["stop_atr"]) == (r["chosen"]["target_atr"], r["chosen"]["stop_atr"]) else ""
            o.append(f'<tr><td>{H.escape(r["name"])}</td><td>{side_badge(r["side"])}</td><td>{gr["target_atr"]*mult:g} / {gr["stop_atr"]*mult:g}<span class="os-bull">{mark}</span></td>'
                     f'<td>{n}</td><td>{wins/n*100:.0f}%</td><td>{pct(aw)} / {pct(al)}</td><td>{pct(comb("exp_pct"))}</td></tr>')
    o.append('</tbody></table></div></details>')

    o.append('<details><summary>Setup rules</summary><ul class="os-ex">' + "".join(
        f'<li><b>{H.escape(r["name"])}</b> (calls): {H.escape(r["rule"])}</li>' for r in d["results"] if r["side"] == "bull")
        + '<li><b>Puts</b>: the mirror image of each rule (EMA 8&lt;21&lt;50 and falling, below VWAP, weak RSI, SPY below its 50-day EMA).</li></ul></details>')

    o.append('<div class="os-ex"><b>Honest stats, read this first.</b><ul>'
             '<li>No chart wins 95% of the time. A high win rate usually means tiny wins and big losses; <b>expectancy</b> (average result per trade) is the number that matters.</li>'
             '<li>Results are on the stock\'s move with a set target, stop and time stop. Option results are a <b>Black-Scholes estimate</b>, not real historical fills. Spreads, IV crush and fills will differ.</li>'
             '<li>Out-of-sample rows are the honest test. Anything with fewer than 30 trades (⚠) can be luck.</li>'
             '<li>Option strikes, prices, stops and targets are estimates from the free Yahoo option chain at build time (weekend quotes can be stale or wide; contract picks need a two-sided quote, spread ≤ max($0.10, 20% of mid), OI ≥ 100; entry is priced at the ask); check the live quote before entering. Before 9:30 AM ET Yahoo shows no bid/ask, so rows flagged ⏱ are priced from the contract\'s last trade on the signal day plus an assumed 4% half-spread. Intraday ORB + VWAP setups only show stats here; they trigger after 10:00 AM ET on the live chart.</li>'
             '<li>Past results don\'t predict future ones. <b>Not financial advice.</b></li></ul></div>')
    o.append(render_stocks(d, d.get("stocks")))
    o.append('</section>')
    return "\n".join(o)
