"""Evidence-linked assessments; selection does not imply a buy recommendation."""


def assess(context):
    selection = context.get("selection")
    fundamentals = context.get("fundamentals") or {}
    technicals = context.get("technicals") or {}
    forecasts = context.get("forecasting") or {}
    risk = context.get("risk") or {}
    news = context.get("news") or {}
    results = {}
    for symbol in context.symbols:
        buy, avoid, missing, invalidation = [], [], [], []
        sources = [f"run:{context.run_id}/selection/{symbol}"]
        periods = selection["metrics"][symbol]
        positives = [p for p, v in periods.items() if v["total_return"]>0]
        if positives:
            buy.append(f"Measured positive historical total return in {', '.join(positives)}; overlapping windows are not independent evidence.")
        drawdown = min(v["max_drawdown"] for v in periods.values())
        avoid.append(f"Measured worst requested-window drawdown: {drawdown:.1%}. Selection is relative to this curated candidate set.")
        fin = fundamentals.get(symbol, {})
        rows = {r["metric"]: r for r in fin.get("rows", [])}
        for label in ("Revenue growth", "Net profit margin", "Free cash flow"):
            row = rows.get(label)
            if row and row["value"] is not None:
                target = buy if row["value"]>0 else avoid
                target.append(f"Measured {label}: {row['value']:,.2f} {row['units']} ({row['reporting_period']}).")
                sources.append(row["source_url"])
            else:
                missing.append(f"{label} unavailable or inapplicable")
        if rows.get("P/E", {}).get("value") is not None:
            avoid.append(f"P/E is {rows['P/E']['value']:.1f}×; no sector-peer valuation baseline is available, so cheapness is unproven.")
        tech = technicals.get(symbol)
        if tech:
            sources.append(f"run:{context.run_id}/technicals/{symbol}")
            support = tech["levels"]["support_20"]
            invalidation.append(f"Reassess on a daily close below recent 20-session support {support:.2f}; this is a review trigger, not a stop-loss guarantee.")
            rsi = tech["indicators"].get("rsi_14")
            if rsi is not None and rsi>70:
                avoid.append(f"RSI {rsi:.1f} is elevated; momentum can persist but entry timing is uncertain.")
        fc = forecasts.get(symbol, {})
        winner = fc.get("models", {}).get(fc.get("selected_model"))
        if winner:
            sources.append(f"run:{context.run_id}/forecasting/{symbol}")
            baseline = fc["models"].get("naive")
            if baseline and winner["mae"] >= baseline["mae"]:
                avoid.append("Validation-selected model did not beat naive on held-out MAE; forecast evidence is weak.")
            else:
                buy.append("Model estimate: validation-selected model beat naive on the final held-out block; one block is limited evidence.")
            missing.append(f"{winner['coverage']:.1%} of one held-out block fell inside the 95% interval; one block can't show calibration.")
        else:
            missing.append("Forecast and held-out accuracy unavailable")
        current = risk.get("current", {}).get(symbol)
        if current:
            avoid.append(f"Measured annualized volatility {current['annualized_volatility']:.1%}; daily 95% historical CVaR loss {current['daily_CVaR_95_loss']:.1%}.")
            garch, tail = current.get("garch_annualized_volatility"), current.get("mc_CVaR_95_loss")
            if garch is not None and garch > 1.25 * current["annualized_volatility"]:
                avoid.append(f"GARCH forecasts volatility of {garch:.1%}, well above the past year's: recent risk measures understate it.")
            if tail is not None:
                avoid.append(f"Simulated average loss in the worst 5% of outcomes over the horizon: {tail:.1%} (Monte Carlo CVaR with GARCH shocks).")
            sources.append(f"run:{context.run_id}/risk/{symbol}")
        articles = news.get(symbol, {}).get("articles", [])
        if not articles:
            missing.append("No retrieved current news evidence")
        else:
            sources.extend(a["url"] for a in articles[:3])
            scored = [a for a in articles if a.get("sentiment_score") is not None]
            if scored:
                average = sum(a["sentiment_score"] for a in scored)/len(scored)
                (buy if average>0 else avoid).append(f"Generated news interpretation: mean sentiment {average:.2f} across {len(scored)} articles; not a calibrated signal.")
            else:
                missing.append(f"{len(articles)} news articles retrieved; sentiment is unscored and cannot establish a positive case.")
        invalidation.append("Reassess after earnings, material guidance changes, deteriorating cash generation, or new adverse disclosures.")
        results[symbol] = {"Reasons to consider buying": buy or ["No affirmative evidence sufficient for a buying case."],
            "Reasons to avoid or wait": avoid, "Conflicting signals and missing evidence": missing + ["Historical rank and future investment attractiveness may disagree."],
            "Conditions that would invalidate the investment case": invalidation,
            "Suggested review or holding horizon": f"Review over the configured {context.horizon}-session forecast window, sooner on material news. This is a monitoring window, not an evidence-backed profitable holding period; no precise sell date is inferred.",
            "Events or thresholds that should trigger reassessment": invalidation,
            "evidence": list(dict.fromkeys(sources)), "interpretation": "Deterministic rules applied to measured facts and model estimates; not a forced buy recommendation."}
    return results
