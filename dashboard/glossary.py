"""
Plain-language explanations for every ratio/metric/term the dashboard
displays, wired in as Streamlit's `help=` tooltip on each metric — hover
over any number in the app and see what it means, in one sentence, no
finance background assumed.

Deliberately short (one sentence each) and directional where it matters
("higher is generally better," "lower is generally better") — a glossary
that doesn't tell you which direction is good isn't actually helping
"everyone" understand it, which was the whole point of adding this.
"""

GLOSSARY: dict[str, str] = {
    # --- financial ratios (financial_metrics/formulas.py) ---
    "roe": "Return on Equity — how much profit the company generates per dollar of shareholder equity. Higher is generally better.",
    "roa": "Return on Assets — how efficiently the company turns its total assets into profit. Higher is generally better.",
    "gross_margin": "Gross Margin — the percentage of revenue left after direct production costs. Higher is generally better.",
    "operating_margin": "Operating Margin — profit left after running the core business, before interest/taxes. Higher is generally better.",
    "net_margin": "Net Margin — the percentage of revenue that becomes actual profit. Higher is generally better.",
    "debt_to_equity": "Debt-to-Equity — how much the company relies on borrowed money vs. shareholder money. Lower is generally safer.",
    "current_ratio": "Current Ratio — ability to cover short-term bills with short-term assets. Above 1.0 is generally healthy.",
    "free_cash_flow": "Free Cash Flow — actual cash left over after running and investing in the business. Higher is generally better.",
    "fcf_margin": "FCF Margin — free cash flow as a percentage of revenue. Higher is generally better.",
    "book_value_per_share": "Book Value per Share — the company's net worth (assets minus debts) divided across each share.",
    "eps_basic": "Earnings per Share — profit divided across each share outstanding. Higher is generally better.",
    "pe_ratio": "P/E Ratio — price per share divided by earnings per share. Lower generally means 'cheaper' relative to profit, but context matters (fast-growing companies often justify a higher P/E).",
    "pb_ratio": "P/B Ratio — price per share divided by book value per share. Lower generally means 'cheaper' relative to net worth.",

    # --- technical indicators ---
    "sma_20": "20-day Simple Moving Average — the average closing price over the last 20 trading days, smooths out day-to-day noise.",
    "ema_20": "20-day Exponential Moving Average — like SMA, but weights recent days more heavily.",
    "rsi_14": "14-day RSI — momentum gauge from 0-100. Above 70 is often read as 'overbought,' below 30 as 'oversold' — not a guarantee either way.",
    "macd": "MACD — difference between two moving averages, used to spot momentum shifts. Sign and direction matter more than the raw number.",
    "bollinger_upper": "Bollinger Upper Band — a statistical 'high' band around the price; touching it doesn't guarantee a reversal.",
    "bollinger_lower": "Bollinger Lower Band — a statistical 'low' band around the price; touching it doesn't guarantee a reversal.",
    "atr_14": "14-day Average True Range — a measure of how much the price typically moves per day. Higher means more volatile.",

    # --- risk metrics (risk/metrics.py) ---
    "volatility": "Annualized Volatility — how much the price swings around, scaled to a yearly figure. Higher means more unpredictable.",
    "max_drawdown": "Max Drawdown — the worst peak-to-trough decline seen in the measured window. Closer to 0% is better.",
    "var_95": "95% Value at Risk — the loss level you'd expect to exceed only 5% of the time, based on this history. Lower is generally safer.",
    "cvar_95": "95% Conditional VaR (Expected Shortfall) — the AVERAGE loss on the worst 5% of days, not just the threshold. Lower is generally safer.",
    "sharpe_ratio": "Sharpe Ratio — return earned per unit of risk taken. Higher is generally better; above 1.0 is often considered good.",
    "beta": "Beta — how much this stock tends to move relative to the overall market (SPY). 1.0 moves with the market, above 1.0 is more volatile than the market, below 1.0 is calmer, negative means it tends to move opposite the market.",

    # --- portfolio construction ---
    "expected_return": "Expected Return — the ANNUALIZED return this portfolio is projected to earn, based on stored forecasts. A projection, not a promise.",
    "portfolio_volatility": "Portfolio Volatility — how much the WHOLE portfolio's value is expected to swing, accounting for how the stocks move together.",
    "portfolio_sharpe": "Portfolio Sharpe Ratio — the whole portfolio's expected return per unit of risk. Higher is generally better.",
    "weight_concentration_hhi": "Concentration (HHI) — how spread out the portfolio is. 1/N (e.g. 0.20 for 5 stocks) means perfectly even; closer to 1.0 means concentrated in fewer positions.",

    # --- factor engine categories (factors/engine.py) ---
    "momentum": "Momentum — how strongly the stock's price has been trending upward recently, relative to the other stocks being compared.",
    "value": "Value — how 'cheap' the stock looks on P/E and P/B, relative to the other stocks being compared. Higher score means cheaper.",
    "quality": "Quality — profitability and balance-sheet strength (ROE, ROA, margins, low debt), relative to the other stocks being compared.",
    "growth": "Growth — how fast revenue and earnings have been growing, relative to the other stocks being compared.",
    "low_vol": "Low Volatility — how calm and low-risk the stock has been, relative to the other stocks being compared. Higher score means calmer.",
    "sentiment": "Sentiment — how positive or negative recent news coverage has been, relative to the other stocks being compared.",

    # --- critic ---
    "confidence_level": "Confidence Level — the critic's overall assessment after checking for red flags in the data. 'High' means no real objections were found; 'low' means multiple or serious concerns exist.",
}


def explain(key: str) -> str | None:
    """Case/format-insensitive lookup — dashboard code often has keys like
    'ROE' or 'Roe' from a .title()-formatted label, not the raw lowercase
    metric_name."""
    return GLOSSARY.get(key.lower().replace(" ", "_"))