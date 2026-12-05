# News and forecasting repair — 2026-09-30

The reported extracted project was missing `pandas_market_calendars` in its virtual environment and had no `.env` file. The forecast calendar import therefore failed, while the original Finnhub-only news path required a missing API key. The persistence writer also rejected non-finite values such as NaN; this is independently reproduced and covered by a regression test.

## Apply to the existing Windows installation

1. Stop the old Streamlit server with Ctrl+C in its terminal.
2. Extract `agentic-stock-forecaster-news-forecast-fix.zip` into `E:\agentic-stock-forecaster-upgraded`, accepting replacement of matching files. The archive contains an `agentic-stock-forecaster` directory, matching the existing project. It does not include or overwrite `.env` or virtual environments.
3. Open `E:\agentic-stock-forecaster-upgraded\agentic-stock-forecaster` and double-click `start-dashboard.cmd`. Python 3.12 and internet access are needed for dependency installation. The launcher creates `.dashboard-venv`; it does not reuse or delete the old copied `.venv`.
4. Create a selection again, run Forecasting, then open News with provider **Auto** or **Yahoo Finance** and click Refresh news. A server restart resets in-memory Streamlit state; old failed results are not reused.

## Changes

- Forecasts check exchange dates before fitting. If `pandas_market_calendars` is absent, verified bundled 2026 NYSE/NSE sessions are used, including the NSE special Sunday session. Requests outside that fallback coverage explain exactly how to install the dependency; no weekday-only approximation is used.
- News Auto uses Finnhub when configured, falling back to Yahoo's recent ticker news and RSS. No key is required for Yahoo. Articles still pass date, company relevance, deduplication and per-stock quota checks. Yahoo is a recent feed, not a historical news archive; fewer articles than requested is possible.
- JSON persistence and downloads normalize missing/NaN/infinite observations to null. They do not invent zero values. Existing in-memory results with these values can now be saved.
- `.env` is resolved relative to the repository, independent of the terminal's working directory, and supports a UTF-8 BOM. No `.env` is required for the default Yahoo workflow.
- The launcher installs requirements and starts Streamlit using the same interpreter. Missing-module messages now name the absent dependency.

## Verification

Focused regression/UI suite: **37 passed**. Repository lint: **passed**. Tests simulate a missing calendar package, exercise real forecast computation with the bundled sessions, check US/India holidays and unsupported-date rejection, reproduce non-finite persistence, and cover no-key news, API-to-RSS fallback and explicit Finnhub selection.

Live Yahoo fallback returned **10/10 AAPL articles** and **9/10 JNJ articles** within the requested 14-day range on this check. Coverage changes over time. No Finnhub key was used. The original Yahoo ticker endpoint returned no items, while its RSS feed supplied usable items.

The E: project was inspected read-only; filesystem write permission was not granted, so these files were not applied there automatically. The delivered update must be extracted and the app restarted as above.
