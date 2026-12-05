"""Presentation helpers only: all computations live in services."""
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


def forecast_result(ctx, symbol, frame):
    result = (ctx.get("forecasting") or {}).get(symbol)
    if not result or "models" not in result:
        st.info("Forecast not computed for this stock in this run.")
        return
    st.write(f"Validation-selected model: {result['selected_model']}")
    if result.get("calendar_warning"):
        st.warning(result["calendar_warning"])
    st.caption(f"Forecast origin: {frame.index[-1].date()}. Dates follow the exchange calendar after that data cutoff; delayed or deliberately historical inputs can produce dates that have already elapsed. Reselect with refreshed history for a current forecast.")
    st.dataframe(pd.DataFrame({m: {k: v for k, v in r.items() if k in {"selection_mae", "mae", "rmse", "mase", "directional_accuracy", "coverage"}} for m,r in result["models"].items()}).T)
    st.caption("MAE/RMSE in price currency; MASE relative to in-training one-step naive error. Directional accuracy compares each horizon's change from the cutoff; coverage is the fraction of held-out points in that model's band.")
    if not result["models"]:
        st.warning("All final fits failed")
        return
    name = st.selectbox("Model and its own interval", list(result["models"]), key=f"model_{ctx.run_id}_{symbol}")
    model = result["models"][name]
    fig = go.Figure(go.Scatter(x=frame.index[-120:], y=frame.adj_close.iloc[-120:], name="Historical adjusted close"))
    fig.add_trace(go.Scatter(x=result["dates"], y=model["upper"], name=f"{name} upper", line={"width":0}))
    fig.add_trace(go.Scatter(x=result["dates"], y=model["lower"], name=f"{name} lower", fill="tonexty", line={"width":0}))
    fig.add_trace(go.Scatter(x=result["dates"], y=model["future"], name=name))
    st.plotly_chart(fig)
    st.caption(model["interval_method"])
    st.line_chart(pd.DataFrame({"Actual": model["actual"], "Predicted": model["predicted"]}, index=pd.to_datetime(result["holdout_dates"])))
    st.bar_chart(pd.DataFrame({"Prediction error":model["errors"]},index=pd.to_datetime(result["holdout_dates"])))
    st.caption(result["note"])
    if result["failures"]:
        st.warning(str(result["failures"]))
    with st.expander("Reproducible evaluation settings"):
        st.json({"settings": result["settings"], "cutoffs": result["cutoffs"]})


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
