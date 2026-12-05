# Discovery: a small wealth-advisory firm

This is the discovery note I'd write before putting the forecaster in front of a real advisory team. The firm is fictional (`customers/sample-advisory/`). I haven't interviewed a real firm, so the workflow below is my understanding of how a small Indian advisory desk works, and the first real conversation should check it.

## Who uses it and what they do today

A two-to-five person advisory firm runs a model portfolio of 15 to 30 large caps for its clients, mostly NSE names plus a few US stocks. Every week a research analyst:

1. pulls prices and the latest ratios for the watchlist from a broker terminal or Yahoo,
2. updates a spreadsheet of volatility, drawdown and valuation per stock,
3. checks the news for each holding,
4. drafts a note for the investment committee with any changes to the model weights.

The committee approves or rejects changes. Nothing is traded until it does.

## The problem worth solving

Steps 1 to 3 are mechanical, repeat every week, and are where copy-paste mistakes happen. Step 4 is judgement, and it should stay with people. So the tool prepares the evidence and a draft. It doesn't make the decision.

## Success metric

Primary: the analyst's weekly preparation time for one market drops, and the committee gets the note at the same time every week.

How I'd measure it: the time to generate the report (measured, see `RESULTS.md`) against the analyst's own stopwatch time for the manual version over two weeks. I don't have that second number. `RESULTS.md` shows the calculation with a stated assumption that the firm should replace with its own figure.

Guardrail metric: no stock appears in a recommended portfolio without a named reviewer's approval. The API enforces this (`POST /v1/runs/{id}/approve`), and the agent eval checks that the graph itself only ever produces drafts.

## Constraints

- **Data licences.** Yahoo Finance data through `yfinance` is for personal and research use. A firm using it commercially needs a licensed feed (an NSE data vendor, or its broker's API). The data layer is one collector class per source (`data_collection/sources/`), so adding a licensed feed means one new class, not a rewrite. Finnhub's and Alpha Vantage's free tiers have their own terms and rate limits. The provider cache respects their rate limits.
- **Compliance.** In India, giving investment advice for a fee needs SEBI registration as an Investment Adviser or Research Analyst. This tool is research support for a registered firm's own staff. Every output says it's not investment advice, nothing is recommended until a person approves it, and the report keeps the evidence and the data date next to every number, so a reviewer can check it.
- **Point-in-time data.** Company ratios are today's provider snapshot, not what was known on the date of a past decision. That's fine for a weekly note and wrong for a backtest of fundamental screens. The quant report covers this limit.
- **Hosting.** A small firm won't run Postgres, Qdrant and Ollama. Light mode runs as one container with SQLite and an optional hosted LLM, or with no LLM at all.
- **Client data.** Holdings come in as the firm's own CSV export, and only symbol, quantity and price are read. No client names or account numbers go into the tool or any prompt. Prompts mask email addresses and phone numbers anyway.

## What's in scope for a first pilot

- A per-firm config: markets, universe, benchmark, weight cap, risk preference (`customers/<firm>/customer.toml`).
- The firm's holdings CSV read in its own column names.
- A weekly Markdown note: screening, risk and critic per stock, and a draft portfolio against current holdings with turnover.
- An approval step before anything is called recommended.

Out of scope for a pilot: order placement, client-level suitability, tax lots and real-time data.
