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
        st.dataframe(pd.DataFrame({m: {k: r[k] for k in keys} for m, r in result["models"].items()}).T)
        st.caption("MAE/RMSE in price currency, on a final block no model was picked on; selection_mae is what they were picked on. MASE is relative to the in-training one-day naive error. Directional accuracy compares each day's change from the cutoff. Coverage is the share of held-out days inside the 95% interval. One block is thin evidence: in this project's full study no return model reliably beat naive.")
        names = list(result["models"])
        name = st.selectbox("Model", names, index=names.index(result["selected_model"]), key=f"model_{ctx.run_id}_{symbol}")
        model = result["models"][name]
        _band_chart(frame, result["dates"], model["future"], model, name)
        st.caption(model["interval_method"])
        st.line_chart(pd.DataFrame({"Actual": model["actual"], "Predicted": model["predicted"]}, index=pd.to_datetime(result["holdout_dates"])))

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
            st.dataframe(pd.DataFrame(block["strategies"]).T)
        st.caption(study["note"])


def risk(ctx):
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
