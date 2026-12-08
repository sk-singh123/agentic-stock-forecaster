"""Presentation helpers only: all computations live in services."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dashboard.layout import circular_layout
from analysis.workflow import adjusted_frame
from technical_indicators.formulas import compute_all_indicators


def selection_summary(ctx):
    result = ctx.get("selection")
    companies = ctx.get("fundamentals") or {}
    rows = []
    for s in ctx.symbols:
        row = {"Stock": s, "Company": companies.get(s, {}).get("company", s), "Sector": result["sectors"][s],
               "Allocation %": ctx.allocations[s]*100, "Reason": result["reasons"][s]}
        for period, metrics in result["metrics"][s].items():
            for name in ("total_return", "annualized_return", "annualized_volatility", "annualized_downside", "max_drawdown"):
                row[f"{period}: {name.replace('_', ' ')} %"] = metrics[name]*100
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if result["warning"]:
        st.warning(result["warning"])
    st.caption("Historical adjusted-price returns are not guaranteed future returns. All allocations include a positive minimum and total exactly 100.00%.")
    with st.expander("Eligibility, periods and methodology"):
        st.write("Curated universe; not all listed stocks. Every requested period must have sufficient history. Percentile ranks combine annualized return, volatility, downside deviation and drawdown. Conservative/Balanced/Growth use return weights 25%/45%/65%. Period scores are averaged, with a consistency penalty; overlapping periods are sensitivity views, not independent evidence. Greedy selection penalizes positive correlation and repeated sectors. Allocations blend minimum variance with equal weight (100%/50%/0% minimum variance). Minimum weight is min(1%, 50%/N), rounded upward to one basis point. Final allocations are rounded within bounds to exactly 10,000 basis points.")
        st.json(result["excluded"])
        st.json(result["metrics"])


def fundamentals(ctx):
    results = ctx.get("fundamentals") or {}
    symbol = st.selectbox("Selected stock", ctx.symbols, key="fund_symbol")
    result = results.get(symbol, {})
    st.write(result.get("company", symbol))
    st.dataframe(pd.DataFrame(result.get("rows", [])), hide_index=True)
    st.markdown("**Financial health summary**")
    st.write(result.get("health", "Financials unavailable"))
    st.caption(result.get("period_caveat", ""))
    comparison = {s: {r["metric"]: r["value"] for r in f.get("rows", [])} for s, f in results.items()}
    st.markdown("**Selected-stock comparison (units as above)**")
    st.dataframe(pd.DataFrame(comparison))


def technicals(ctx, frames):
    symbol = st.selectbox("Selected stock", ctx.symbols, key="tech_symbol")
    frame = adjusted_frame(frames[symbol]).tail(260)
    indicators = compute_all_indicators(adjusted_frame(frames[symbol])).tail(260)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, row_heights=[.5,.15,.15,.2], vertical_spacing=.04)
    fig.add_trace(go.Candlestick(x=frame.index, open=frame.open, high=frame.high, low=frame.low, close=frame.close, name=symbol), row=1, col=1)
    for key in ("sma_20", "sma_50", "sma_200", "bollinger_upper", "bollinger_lower"):
        fig.add_trace(go.Scatter(x=indicators.index, y=indicators[key], name=key), row=1, col=1)
    fig.add_trace(go.Bar(x=frame.index, y=frame.volume, name="Volume (shares)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=indicators.index, y=indicators.rsi_14, name="RSI"), row=3, col=1)
    for key in ("macd_line", "macd_signal", "macd_histogram"):
        fig.add_trace(go.Scatter(x=indicators.index, y=indicators[key], name=key), row=4, col=1)
    fig.update_layout(height=850, xaxis_rangeslider_visible=False, title=f"{symbol} — adjusted OHLC, {'USD' if ctx.country=='US' else 'INR'}")
    st.plotly_chart(fig)
    result = (ctx.get("technicals") or {}).get(symbol)
    if result:
        st.write(result["explanation"])
        st.json(result)
    st.caption("OHLC scaled by adjusted-close / close; volume is provider-reported shares. Daily bars, not live quotes.")


def correlations(ctx, frames):
    result = ctx.get("correlation")
    if not result:
        st.info("Correlation unavailable")
        return
    matrix = pd.DataFrame(result["matrix"]).astype(float)
    if len(ctx.symbols) == 1:
        st.info("One stock: pairwise diversification cannot be measured.")
    else:
        st.plotly_chart(go.Figure(go.Heatmap(z=matrix.values, x=matrix.columns, y=matrix.index, colorscale="RdBu", zmin=-1, zmax=1, zmid=0)))
    threshold = st.slider("Minimum absolute return correlation", 0.0, 1.0, .5, .05)
    pos = circular_layout(list(ctx.symbols))
    fig = go.Figure()
    for i, a in enumerate(ctx.symbols):
        for b in ctx.symbols[i+1:]:
            value = matrix.loc[a, b]
            if pd.notna(value) and abs(value)>=threshold:
                fig.add_trace(go.Scatter(x=[pos[a][0],pos[b][0]], y=[pos[a][1],pos[b][1]], mode="lines",
                    name=f"{a}/{b}: {value:.2f}", line={"color": "red" if value>0 else "blue", "dash": "solid" if value>0 else "dash"}))
    fig.add_trace(go.Scatter(x=[pos[s][0] for s in ctx.symbols],y=[pos[s][1] for s in ctx.symbols],text=ctx.symbols,mode="markers+text",textposition="top center",name="Selected stocks"))
    st.plotly_chart(fig)
    prices = pd.DataFrame({s: frames[s].adj_close for s in ctx.symbols}).dropna()
    if not prices.empty:
        st.line_chart(prices/prices.iloc[0]*100)
    st.caption("Normalized adjusted prices start at 100 on the first common date. Correlations use pairwise aligned daily returns with at least 60 observations; blanks mean insufficient evidence. Red solid = positive co-movement; blue dashed = negative. Correlations can change in market stress.")
    st.dataframe(pd.DataFrame(result["counts"]))


def _band_chart(frame, dates, centre, entry, name):
    fig = go.Figure(go.Scatter(x=frame.index[-120:], y=frame.adj_close.iloc[-120:], name="Historical adjusted close"))
    for level, opacity in ((95, 0.15), (80, 0.30)):
        low, high = entry[f"lower_{level}"], entry[f"upper_{level}"]
        fig.add_trace(go.Scatter(x=dates, y=high, line={"width": 0}, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=dates, y=low, name=f"{level}% interval", fill="tonexty", line={"width": 0},
                                 fillcolor=f"rgba(31,119,180,{opacity})"))
    fig.add_trace(go.Scatter(x=dates, y=centre, name=name))
    st.plotly_chart(fig)


def forecast_result(ctx, symbol, frame):
    result = (ctx.get("forecasting") or {}).get(symbol)
    if not result or "models" not in result:
        st.info("Forecast not computed for this stock in this run.")
        return
    if result.get("calendar_warning"):
        st.warning(result["calendar_warning"])
    if result.get("skipped"):
        st.info("Skipped: " + "; ".join(result["skipped"].values()))
    if result["failures"]:
        st.warning(str(result["failures"]))
    st.caption(f"Forecast origin: {frame.index[-1].date()}. Dates follow the exchange calendar after that data cutoff; delayed or deliberately historical inputs can produce dates that have already elapsed. Reselect with refreshed history for a current forecast.")
    returns, volatility, distribution = st.tabs(["Return", "Volatility", "Distribution"])

    with returns:
        st.write(f"Picked on earlier data: {result['selected_model']}")
        keys = ["selection_mae", "mae", "rmse", "mase", "directional_accuracy", "coverage"]
        st.dataframe(pd.DataFrame({m: {k: r[k] for k in keys} for m, r in result["models"].items()}).T.astype(float))
        st.caption("MAE/RMSE in price currency, on a final block no model was picked on; selection_mae is what they were picked on. MASE is relative to the in-training one-day naive error. Directional accuracy compares each day's change from the cutoff. It is empty for naive, which predicts no change. Coverage is the share of held-out days inside the 95% interval. One block is thin evidence: in this project's full study no return model reliably beat naive.")
        names = list(result["models"])
        name = st.selectbox("Model", names, index=names.index(result["selected_model"]), key=f"model_{ctx.run_id}_{symbol}")
        model = result["models"][name]
        _band_chart(frame, result["dates"], model["future"], model, name)
        st.caption(model["interval_method"])
        days = pd.to_datetime(result["holdout_dates"])
        fig = go.Figure([go.Scatter(x=days, y=model["actual"], name="Actual"), go.Scatter(x=days, y=model["predicted"], name="Predicted")])
        fig.update_layout(title="Held-out block: predicted and actual price", height=320)
        st.plotly_chart(fig)

    with volatility:
        group = result["volatility"]
        if not group["models"]:
            st.info("No volatility model was selected.")
        else:
            st.write(f"Picked on earlier data: {group['selected_model']}")
            keys = ["annualized_volatility", "selection_qlike", "qlike", "holdout_forecast_volatility", "holdout_realized_volatility"]
            st.dataframe(pd.DataFrame({m: {k: r[k] for k in keys} for m, r in group["models"].items()}).T)
            st.caption("annualized_volatility is the forecast for the coming horizon. QLIKE scores a variance forecast against what happened (lower is better). These say how much the price may move, not which way.")
            fig = go.Figure([go.Scatter(x=result["dates"], y=r["path"], name=m) for m, r in group["models"].items()])
            fig.update_layout(yaxis_title="Annualized volatility", yaxis_tickformat=".0%")
            st.plotly_chart(fig)

    with distribution:
        group = result["distribution"]
        if not group["models"]:
            st.info("No Monte Carlo model was selected.")
        else:
            st.write(f"Picked on earlier data: {group['selected_model']}")
            st.dataframe(pd.DataFrame({m: {**r["risk"], "selection_crps": r["selection_crps"], "crps": r["crps"]}
                                       for m, r in group["models"].items()}).T)
            st.caption("Losses are positive fractions of today's price at the end of the horizon. VaR 95% is the loss exceeded in 5% of simulated paths; CVaR is the average loss in those paths. CRPS scores the whole distribution (lower is better). The median path is the past average drift, not a price prediction.")
            names = list(group["models"])
            name = st.selectbox("Simulation", names, index=names.index(group["selected_model"]), key=f"mc_{ctx.run_id}_{symbol}")
            _band_chart(frame, result["dates"], group["models"][name]["median"], group["models"][name], f"{name} median")

    st.caption(result["note"])
    with st.expander("Reproducible evaluation settings"):
        st.json({"settings": result["settings"], "cutoffs": result["cutoffs"]})


def portfolio_study():
    """The saved walk-forward comparison of portfolio methods and RL policies; nothing is recomputed here."""
    path = Path(__file__).resolve().parents[1] / "research/results/strategy_comparison.json"
    if not path.exists():
        return
    study = json.loads(path.read_text(encoding="utf-8"))
    with st.expander("Portfolio methods and RL policies: locked test period"):
        for market, block in study["markets"].items():
            st.markdown(f"**{market}**, {block['period'][0]} to {block['period'][1]}, {len(block['stocks'])} stocks")
            rows = {name: {k: round(v, 3) for k, v in row.items() if not isinstance(v, list)} for name, row in block["strategies"].items()}
            st.dataframe(pd.DataFrame(rows).T)
        st.caption(study["note"])


def risk(ctx):
    portfolio, stocks = st.tabs(["Portfolio", "Each stock"])
    with portfolio:
        portfolio_risk(ctx.get("portfolio_risk"), (ctx.get("errors") or {}).get("portfolio_risk"))
    with stocks:
        stock_risk(ctx)


def portfolio_risk(report, error=None):
    if not report:
        st.info(f"Portfolio risk unavailable: {error or 'not computed in this run'}")
        return
    from risk.ewma_evt_var import METHOD_LABELS
    from risk.portfolio_risk import portfolio_objections

    light, headline = report["traffic_light"], report["headline"]
    cols = st.columns(4)
    cols[0].metric("Traffic light", f"{ {'green': '🟢', 'yellow': '🟡', 'red': '🔴'}[light['colour']]} {light['colour']}")
    cols[1].metric("1-day 99% VaR", f"{headline['var']:.2%}")
    cols[2].metric("Expected shortfall", f"{headline['es']:.2%}")
    cols[3].metric("Volatility, annualized", f"{report['sigma_annual']:.1%}")
    st.caption(f"As of {report['as_of']}, for the allocation in this run. On about 1 day in 100 the loss should be larger than the VaR; expected shortfall is the average loss on those days. {light['exceptions']} such days in the last {light['days']} (about {light['expected_exceptions']:.1f} expected). Today's VaR is higher than on {light['var_percentile']:.0%} of past days.")
    for note in portfolio_objections(report):
        if note["criterion"] != "too_few_breaches":  # the breach model section below already says so
            st.warning(f"{note['evidence'][0].upper()}{note['evidence'][1:]}. {note['explanation']}")

    chart, dates = report["chart"], pd.to_datetime(report["chart"]["dates"])
    fig = go.Figure(go.Bar(x=dates, y=chart["return"], name="Daily return", marker_color="lightgray"))
    for method, colour in (("historical", "#8c8c8c"), ("ewma_normal", "#ff7f0e"), ("fhs_evt", "#1f77b4")):
        fig.add_trace(go.Scatter(x=dates, y=[-v for v in chart[method]], name=f"{METHOD_LABELS[method]} VaR", line={"color": colour}))
    hits = [(d, r) for d, r, v in zip(dates, chart["return"], chart["fhs_evt"]) if r < -v]
    fig.add_trace(go.Scatter(x=[d for d, _ in hits], y=[r for _, r in hits], mode="markers", name="Exception",
                             marker={"color": "red", "size": 8, "symbol": "x"}))
    fig.update_layout(title="Daily returns against 99% VaR", yaxis_tickformat=".1%")
    st.plotly_chart(fig)
    vol = go.Figure(go.Scatter(x=dates, y=[v * 252 ** 0.5 for v in chart["sigma"]], name="EWMA volatility"))
    vol.update_layout(title="EWMA volatility, annualized", yaxis_tickformat=".0%", height=260)
    st.plotly_chart(vol)

    st.markdown("**Tomorrow's VaR and expected shortfall by method**")
    st.dataframe(pd.DataFrame([{"Method": METHOD_LABELS[m], **{f"{kind} {1 - float(a):.1%}": f"{e[key]:.2%}"
                                for a, e in levels.items() for kind, key in (("VaR", "var"), ("ES", "es"))}}
                               for m, levels in report["var"].items()]), hide_index=True)
    if report["evt"]["fallback"]:
        st.caption(f"EVT tail not used: {report['evt']['reason']}.")
    else:
        st.caption(f"EVT tail: xi {report['evt']['xi']:.2f}, beta {report['evt']['beta']:.2f}, fitted to {report['evt']['n_exceedances']} standardized losses beyond {report['evt']['u']:.2f}. xi above 0 means fatter tails than normal.")
    test = report["var_backtest"]
    st.caption(f"Backtest of the headline VaR: {test['breaches']} exceptions in {test['observations']} days ({test['breach_rate']:.2%}, target {test['nominal']:.0%}); Kupiec p = {test['kupiec_p']:.2f}. A p-value under 0.05 would mean the rate is wrong.")
    with st.expander("Recent exceptions"):
        st.dataframe(pd.DataFrame(report["exceptions"]), hide_index=True)

    st.markdown("**Breach model: chance of a large loss tomorrow**")
    breach = report["breach_model"]
    if breach["status"] != "ok":
        st.info(f"Skipped: {breach['reason']}")
        return
    exposure = report["exposure"]
    cols = st.columns(2)
    cols[0].metric(f"Chance of losing over {breach['loss']:.0%}", f"{breach['p_breach']:.1%}", help=f"Long-run rate {breach['base_rate']:.1%}")
    cols[1].metric("Suggested exposure", f"{exposure['exposure']:.0%}", help=f"Changes only above a {exposure['threshold']:.0%} chance. The rest would be cash; the stock mix stays the same.")
    st.caption(f"Trained on {breach['training_breaches']} such days, so treat it as a rough signal. Left out because the data wasn't available: {', '.join(breach['missing_features']) or 'nothing'}.")
    drivers = breach["drivers"]["latest"] or breach["drivers"]["overall"]
    if drivers:
        fig = go.Figure(go.Bar(x=[d["value"] for d in drivers][::-1], y=[d["feature"] for d in drivers][::-1], orientation="h"))
        fig.update_layout(title=f"What drives today's estimate ({breach['drivers']['method']})", height=300)
        st.plotly_chart(fig)
    test = breach["backtest"]
    if "skipped" in test:
        st.caption(f"No out-of-sample record: {test['skipped']}")
        return
    auc = "not measurable" if test["roc_auc"] is None else f"{test['roc_auc']:.2f}"
    st.caption(f"Out of sample since {test['from']}: {test['breaches']} breaches in {test['days']} days, ROC-AUC {auc} (0.5 is guessing), Brier score {test['brier']:.4f}.")
    c = test["confusion"]
    left, right = st.columns(2)
    left.dataframe(pd.DataFrame({"Breach": [c["true_positive"], c["false_negative"]], "No breach": [c["false_positive"], c["true_negative"]]},
                                index=[f"Flagged (over {c['threshold']:.0%})", "Not flagged"]))
    table = pd.DataFrame(test["reliability"])
    fig = go.Figure([go.Scatter(x=table["predicted"], y=table["observed"], mode="lines+markers", name="Model"),
                     go.Scatter(x=[0, table["predicted"].max()], y=[0, table["predicted"].max()], name="Perfect", line={"dash": "dash"})])
    fig.update_layout(title="Predicted against observed breach rate", height=300, xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    right.plotly_chart(fig)


def stock_risk(ctx):
    result = ctx.get("risk")
    if not result:
        st.info("Risk unavailable: insufficient overlapping observations")
        return
    st.markdown("**Current risk — latest available daily data**")
    st.dataframe(pd.DataFrame(result["current"]).T)
    st.markdown(f"**Forward scenarios — {result['horizon_sessions']} trading sessions**")
    st.dataframe(pd.DataFrame(result["scenarios"]).T)
    st.write("Concentration HHI", result["concentration_HHI"])
    st.write("Fractional contributions to portfolio variance", result["risk_contribution"])
    st.caption(result["assumptions"])
    st.caption(f"As of {result['as_of']}; {result['observations']} aligned observations; random seed {result['seed']}.")


def critics(ctx):
    symbol = st.selectbox("Selected stock", ctx.symbols, key="critic_symbol")
    result = (ctx.get("critics") or {}).get(symbol, {})
    for label, content in result.items():
        st.markdown(f"**{label}**")
        st.write(content)
