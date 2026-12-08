"""Run: streamlit run dashboard/app.py"""
import sys
from pathlib import Path
from datetime import date, timedelta
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import snapshot
from analysis.serialization import dumps
from config.settings import settings as app_settings
from llm import active_provider, model_name
from config.market_universe import available_countries, sectors_for, MARKET_METADATA
from screening.selection import candidates, PERIODS
from universe.builder import UniverseBuilder
from portfolio.constrained import bounds
from analysis.context import AnalysisContext, fingerprint
from analysis.providers import collect_candidates
from analysis.workflow import analyze
from analysis.fundamentals import fetch_fundamentals
from database.run_store import persist
from forecasting import registry
from forecasting.workflow import DEFAULT_MODELS, evaluate
from news.scoped import fetch_news, score_articles
from critic.scoped import assess
from rag.context_assistant import ask, compare, SECTIONS
from dashboard import components

NAVIGATION = ["Stock Selection", "Fundamentals", "Technicals", "Correlation & Graph", "Forecasting", "Risk", "Critics", "News", "Ask"]


@st.cache_data(ttl=3600, max_entries=12, show_spinner=False)
def cached_prices(symbols, source, as_of):
    return collect_candidates(symbols, source, as_of)


@st.cache_data(ttl=900, max_entries=128, show_spinner=False)
def cached_news(run_id, symbol, company, start, end, target, refresh, provider="Auto"):
    return fetch_news(symbol, company, start, end, target, provider)


@st.cache_data(ttl=21600, max_entries=128, show_spinner=False)
def cached_financials(symbol, sector, source="Yahoo Finance"):
    if source != snapshot.SOURCE_LABEL:
        try:
            return fetch_fundamentals(symbol, sector)
        except Exception:
            pass  # Yahoo often rate-limits shared hosts; the snapshot is the fallback
    return fetch_fundamentals(symbol, sector, snapshot.SOURCE_LABEL)


def price_sources():
    sources = ["Yahoo Finance", "PostgreSQL", snapshot.SOURCE_LABEL]
    if app_settings.demo_mode:
        sources = [snapshot.SOURCE_LABEL, "Yahoo Finance"]
    return sources


def llm_label():
    provider = active_provider()
    return "off (LLM steps are skipped)" if provider == "none" else f"{provider} / {model_name(provider)}"


@st.cache_data(ttl=86400, max_entries=64, show_spinner=False)
def cached_evaluation(run_id, symbol, history, horizon, names, folds, country, _panel):
    return evaluate(history, horizon, names, folds, country, panel=_panel, symbol=symbol)


def save(ctx):
    try:
        persist(ctx)
    except Exception as exc:
        st.warning(f"Persistence incomplete ({type(exc).__name__}); current session remains available. Check database settings and filesystem permissions.")


def selection_controls():
    st.title("Stock Selection")
    st.caption("Choose from a curated US or India universe. This is not an exhaustive exchange listing.")
    countries = available_countries()
    country = st.selectbox("Country", countries, index=countries.index("US"))
    sectors = st.multiselect("Sectors", sectors_for(country), default=sectors_for(country), key=f"sectors_{country}")
    left, right = st.columns(2)
    with left:
        n = int(st.number_input("N — final stocks to select", min_value=1, max_value=50, value=5))
        periods = st.multiselect("Historical evaluation periods (choose several for combined assessment)", list(PERIODS), default=["1 year"])
        cap = st.slider("Maximum allocation per stock (%)", 1, 100, 30)/100
    with right:
        preference = st.selectbox("Risk preference", ["Conservative", "Balanced", "Growth"], index=1)
        horizon = st.slider("Future forecast horizon (trading sessions)", 1, 63, 20)
        source = st.selectbox("Historical data source", price_sources())
    benchmark = MARKET_METADATA[country]["benchmark"]
    latest = date.today()-timedelta(days=1)
    if source == snapshot.SOURCE_LABEL:
        try:
            latest = snapshot.end_date().date()
            st.caption(f"Bundled snapshot: daily prices through {latest}, frozen so results reproduce. Choose Yahoo Finance for current data.")
        except snapshot.SnapshotMissing as exc:
            st.error(str(exc))
    as_of = st.date_input("Historical data through (completed daily bars)", value=latest, max_value=latest)
    settings = {"country": country, "sectors": sorted(sectors), "periods": sorted(periods), "n": n, "cap": cap,
                "preference": preference, "horizon": horizon, "source": source, "as_of": str(as_of), "benchmark": benchmark}
    current = st.session_state.get("context")
    if current and fingerprint(settings) != fingerprint(current.settings):
        st.warning("Controls differ from the active run. Select and Analyze Stocks to replace it; all other sections still use the identified saved run.")
    valid = True
    try:
        bounds(n, cap)
        symbols = candidates(country, sectors)
        if not periods:
            raise ValueError("Choose at least one historical period")
        if n>len(symbols):
            raise ValueError(f"N is {n}, but only {len(symbols)} distinct curated candidates match these sectors")
    except ValueError as exc:
        valid = False
        st.error(str(exc))
    if st.button("Select and Analyze Stocks", type="primary", disabled=not valid):
        with st.status("Collecting candidate history and selecting stocks…", expanded=True) as status:
            try:
                frames, errors = cached_prices(tuple(symbols)+(benchmark,), source, as_of)
                prices = pd.DataFrame({s: f.adj_close for s, f in frames.items() if s in symbols})
                if prices.empty:
                    raise ValueError("No candidate history available. Check provider access or collect PostgreSQL price data.")
                result = UniverseBuilder.select_risk_aware(prices, country, sectors, periods, n, cap, preference, as_of)
                chosen = result["symbols"]
                selected_frames = {s: frames[s] for s in chosen}
                ctx = AnalysisContext(tuple(chosen), result["weights"], country, tuple(sectors), tuple(periods), horizon,
                    benchmark, settings, {s: str(frames[s].index[-1].date()) for s in chosen})
                ctx.put("selection", result, ctx.run_id, chosen)
                ctx.put("price_inputs", {s:{"dates":[str(d.date()) for d in frames[s].adj_close.dropna().index],
                        "adjusted_close":frames[s].adj_close.dropna().tolist(), "source":source} for s in chosen}, ctx.run_id, chosen)
                st.write("Selection complete. Calculating financials, technicals, correlations, current risk and joint scenarios…")
                benchmark_series = frames[benchmark].adj_close if benchmark in frames else None
                output = analyze(ctx, selected_frames, benchmark_series,
                                 lambda symbol, sector: cached_financials(symbol, sector, source))
                ctx = output["context"]
                ctx.put("errors", {**errors, **output["errors"]}, ctx.run_id, chosen)
                st.session_state["context"] = ctx
                st.session_state["frames"] = selected_frames
                st.session_state.pop("assistant_response", None)
                save(ctx)
                status.update(label="Selection and core analysis complete", state="complete")
            except Exception as exc:
                status.update(label="Selection failed; previous active run retained", state="error")
                st.error(str(exc) if isinstance(exc, ValueError) else f"Analysis failed ({type(exc).__name__}). Check provider availability and configuration.")
    if st.session_state.get("context"):
        components.selection_summary(st.session_state.context)


def forecasting(ctx, frames):
    st.title("Forecasting")
    st.caption("Models run only when requested. Return, volatility and distribution models are scored separately, because they forecast different things.")
    names = st.multiselect("Models to compare", [n for g in registry.TARGET_GROUPS for n in registry.enabled(g)],
                           default=list(DEFAULT_MODELS))
    folds = st.slider("Chronological evaluation origins", 4, 20, 8)
    saved = ctx.get("forecast_settings")
    requested = {"names": sorted(names), "folds": folds, "horizon": ctx.horizon}
    if saved and saved != requested:
        st.warning("Displayed forecasts use the previous saved model settings; run evaluation to apply these controls.")
    heavy = [n for n in names if registry.is_heavy(n)]
    blocked = {n: registry.unavailable_reason(n) for n in heavy if registry.unavailable_reason(n)}
    if blocked:
        st.info("; ".join(blocked.values()))
    elif heavy:
        st.warning(f"{', '.join(heavy)} retrain a network at every evaluation origin, so this can take a few minutes.")
    if st.button("Run forecasts and held-out evaluation", type="primary"):
        results = {}
        progress = st.progress(0, text="Starting chronological evaluation")
        for i, symbol in enumerate(ctx.symbols):
            progress.progress(i/len(ctx.symbols), text=f"Fitting {symbol} — models and cutoffs")
            try:
                results[symbol] = cached_evaluation(ctx.run_id, symbol, frames[symbol][["adj_close", "volume"]], ctx.horizon,
                                                    tuple(names), folds, ctx.country, frames)
            except Exception as exc:
                if isinstance(exc, ModuleNotFoundError):
                    message = f"Missing dependency: {exc.name}. Run python -m pip install -r requirements-core.txt in the same environment as Streamlit, then restart the app."
                else:
                    message = str(exc) if isinstance(exc, ValueError) else f"Evaluation failed ({type(exc).__name__})"
                results[symbol] = {"error": message}
        ctx.put("forecasting", results, ctx.run_id, ctx.symbols)
        ctx.put("forecast_settings", requested, ctx.run_id, ctx.symbols)
        ctx.put("critics", assess(ctx), ctx.run_id, ctx.symbols)
        st.session_state.pop("assistant_response", None)
        save(ctx)
        progress.progress(1.0, text="Evaluation complete; failed models listed individually")
    symbol = st.selectbox("Selected stock", ctx.symbols, key="forecast_symbol")
    error = (ctx.get("forecasting") or {}).get(symbol, {}).get("error")
    if error:
        st.warning(error)
    components.forecast_result(ctx, symbol, frames[symbol])
    components.portfolio_study()


def news(ctx):
    st.title("News")
    providers = ["Auto", "Yahoo Finance", "Finnhub", snapshot.SOURCE_LABEL]
    default_provider = providers.index(snapshot.SOURCE_LABEL) if app_settings.demo_mode else 0
    provider = st.selectbox("News provider", providers, index=default_provider)
    st.caption("Auto uses Finnhub when configured, otherwise Yahoo Finance recent news without an API key. Older date ranges may have no coverage.")
    target = st.slider("Target articles per stock", 1, 100, 10)
    sentiment = st.checkbox(f"Score news sentiment with the LLM ({llm_label()}; optional, slower)")
    news_end = date.today()
    if provider == snapshot.SOURCE_LABEL:
        try:
            news_end = snapshot.end_date().date()+timedelta(days=1)
        except snapshot.SnapshotMissing:
            pass
    start = st.date_input("News from", news_end-timedelta(days=30))
    end = st.date_input("News through", news_end)
    if start>end:
        st.error("Start must not be after end")
        return
    if st.button("Refresh news"):
        token = st.session_state.get("news_refresh", 0)+1
        st.session_state.news_refresh = token
        result = {}
        with st.spinner("Fetching selected-stock news with bounded retries…"):
            for symbol in ctx.symbols:
                company = (ctx.get("fundamentals") or {}).get(symbol, {}).get("company", symbol)
                try:
                    result[symbol] = cached_news(ctx.run_id, symbol, company, start, end, target, token, provider)
                except Exception as exc:
                    result[symbol] = {"requested": target, "actual": 0, "articles": [], "error": str(exc) if isinstance(exc, ValueError) else f"News unavailable ({type(exc).__name__})"}
        if sentiment:
            with st.spinner("Scoring news sentiment; uncertain model interpretation…"):
                result = score_articles(result)
        ctx.put("news", result, ctx.run_id, ctx.symbols)
        ctx.put("news_settings", {"start":str(start),"end":str(end),"target":target,"provider":provider}, ctx.run_id, ctx.symbols)
        ctx.put("critics", assess(ctx), ctx.run_id, ctx.symbols)
        st.session_state.pop("assistant_response", None)
        save(ctx)
    stored = ctx.get("news_settings")
    if stored and stored != {"start":str(start),"end":str(end),"target":target,"provider":provider}:
        st.warning("Displayed articles use previous saved filters; refresh to apply these controls.")
    for symbol, result in (ctx.get("news") or {}).items():
        st.subheader(f"{symbol}: {result['actual']} / {result['requested']} articles")
        if result.get("provider"):
            st.caption(f"Source: {result['provider']}")
        if result.get("notice"):
            st.info(result["notice"])
        if result.get("error"):
            st.warning(result["error"])
        if result.get("sentiment_status"):
            st.warning(result["sentiment_status"])
        for article in result["articles"]:
            st.link_button(article["headline"], article["url"])
            st.caption(f"{article['publisher']} · {article['published_at']} · {article['relevance']}")
            st.write(article["summary"])
            st.caption(f"Sentiment: {article['sentiment']}. {article['sentiment_uncertainty']}")
        st.caption(result.get("coverage", ""))


def assistant(ctx):
    st.title("Ask")
    st.caption(f"LLM: {llm_label()}. Numbers come from this run; the model only explains them.")
    symbols = st.multiselect("Stocks to retrieve", ctx.symbols, default=[ctx.symbols[0]])
    sections = st.multiselect("Analysis sections to retrieve", SECTIONS, default=["selection", "critics"])
    st.caption("Select structured evidence from any section. Missing analyses are reported; external articles are untrusted data.")
    vector_search = st.checkbox("Include vector retrieval of this run's news and critics (optional)",
                                disabled=app_settings.qdrant_mode == "off")
    if vector_search and st.button("Index current run documents"):
        from rag.run_documents import index_run
        try:
            with st.spinner("Indexing selected-stock documents…"):
                st.success(str(index_run(ctx)))
        except Exception as exc:
            st.warning(f"Couldn't index documents ({type(exc).__name__}): check QDRANT_MODE and EMBEDDING_PROVIDER. Structured retrieval still works.")
    comparison = None
    if st.checkbox("Include a deterministic numerical comparison"):
        section = st.selectbox("Comparison source", ["selection", "fundamentals", "risk"])
        metrics = {"selection":["allocation"], "fundamentals":["Revenue growth","Net profit margin","P/E","P/B","ROE","Debt/equity"],
                   "risk":["annualized_volatility","annualized_downside","max_drawdown","daily_VaR_95_loss","daily_CVaR_95_loss","beta"]}
        metric = st.selectbox("Metric", metrics[section])
        comparison = {"section":section,"metric":metric,"symbols":symbols}
        st.json(compare(ctx, **comparison))
    question = st.text_area("Question about this analysis")
    if st.button("Ask", disabled=not (question.strip() and symbols and sections)):
        with st.spinner("Waiting for the LLM…"):
            documents = None
            if vector_search:
                from rag.run_documents import search_run
                try:
                    documents = search_run(ctx, question, symbols)
                    if not documents:
                        st.warning("No indexed documents match this run revision; index current documents to include them.")
                except Exception:
                    st.warning("Qdrant retrieval unavailable; using selected structured results.")
            st.session_state.assistant_response = (ctx.run_id, ask(ctx, question, sections, symbols, comparison, documents))
    response = st.session_state.get("assistant_response")
    if response and response[0] == ctx.run_id:
        if response[1]["status"] != "ok":
            st.warning(response[1]["answer"])
        else:
            st.write(response[1]["answer"])


def main():
    st.set_page_config(page_title="Stock Selection & Analysis", layout="wide")
    section = st.sidebar.radio("Analysis", NAVIGATION)
    st.sidebar.caption("Research and learning tool. Not investment advice: forecasts are uncertain and past returns don't predict future ones.")
    st.sidebar.caption(f"LLM: {llm_label()}")
    ctx = st.session_state.get("context")
    if ctx:
        st.sidebar.caption(f"Active run {ctx.run_id}\n{ctx.country} · {', '.join(ctx.symbols)}\nCreated {ctx.created_at}")
        st.sidebar.write("Allocations", {s: f"{w:.2%}" for s,w in ctx.allocations.items()})
        st.sidebar.caption(f"Prices through {min(ctx.data_timestamps.values())}; daily close, not live.")
        errors = ctx.get("errors")
        if errors:
            with st.sidebar.expander("Unavailable data / incomplete sections"):
                st.json(errors)
        if (pd.Timestamp.today().normalize()-pd.Timestamp(min(ctx.data_timestamps.values()))).days>7:
            st.sidebar.warning("Stale data: last prices are more than seven days old.")
        missing = [s for s in SECTIONS if ctx.get(s) is None]
        if missing:
            st.sidebar.info("Not yet computed: "+", ".join(missing))
        st.sidebar.download_button("Download this run (JSON)", dumps(ctx.snapshot()), file_name=f"analysis-{ctx.run_id}.json")
    if section == "Stock Selection":
        selection_controls()
        return
    if not ctx:
        st.info("Start in Stock Selection and select stocks to create an analysis run.")
        return
    frames = st.session_state.frames
    try:
        if section == "Fundamentals":
            components.fundamentals(ctx)
        elif section == "Technicals":
            components.technicals(ctx, frames)
        elif section == "Correlation & Graph":
            components.correlations(ctx, frames)
        elif section == "Forecasting":
            forecasting(ctx, frames)
        elif section == "Risk":
            components.risk(ctx)
        elif section == "Critics":
            components.critics(ctx)
        elif section == "News":
            news(ctx)
        elif section == "Ask":
            assistant(ctx)
    except Exception as exc:
        st.error(f"This section is incomplete ({type(exc).__name__}); your active selection is preserved.")


if __name__ == "__main__":
    main()
