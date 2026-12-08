# Interview notes

Short answers in my own words. Numbers come from [RESULTS.md](../RESULTS.md). If someone asks whether I used AI tools on this project: yes, I did, and I can walk through every design decision and number.

**One trade-off I'd bring up anywhere:** the human approval step lives in the API and the database, not inside LangGraph as an interrupt. A LangGraph interrupt needs a durable checkpointer to survive a restart, and the free Hugging Face Space wipes its disk when it sleeps. I gave up the more "native" pattern in exchange for something that survives restarts as long as the database does, and is just one HTTP call.

**One thing that failed and how I fixed it:** my first agent eval showed chat mode picking the wrong tool for "How volatile is KO?". The routing was fine. The risk tool raised an error because KO had failed screening, so no risk numbers were stored. My retry then fed the error text back to the keyword router, and the word "screening" in that error sent it to the screen tool. I fixed it in two places: only an LLM router gets a retry with the error attached, and the risk tool now computes the numbers from prices when the run didn't store them. Tool accuracy went from 17 to 19 out of 20, on the same questions, so I treat 19 as optimistic.

## SDE

**How does a run go from the HTTP request to a result?**
The POST is validated by a Pydantic model: tickers must look like tickers, and there must be at least about 400 days of history. I hash the request together with the data version and LLM provider. If an identical run finished in the last six hours, I return that one. Otherwise I write a queued row through the repository and submit the run to a small thread pool. The worker marks it running, runs the graph, and stores the result or the error. The client polls `GET /v1/runs/{id}`. A crashed run is stored as failed with its error, never lost.

**Why SQLite in production?**
Only in light mode, for the free Space. The ADR has the details. Writers wait up to 30 seconds, and light mode runs one agent run at a time. The load test measures reads and reused runs, about 295 requests per second at p95 110 ms on one worker. I wouldn't use SQLite for many concurrent writers. The full stack runs TimescaleDB with the same Alembic migrations.

**What would break first under real load?**
Concurrent agent runs. Each one writes thousands of price rows, and SQLite serialises them. The fix is Postgres plus a real queue in place of the in-process pool, which also loses queued work on a restart. I'd also move rate limiting out of process memory, because with several workers each one has its own token bucket.

## AI/ML

**Did the neural networks beat the simple models?**
No. Over 36 locked test months, CNN-LSTM and GNN-LSTM were 0.1% to 2.1% better than naive, and nothing survived Holm. What I'd talk about is why they looked slightly better. They never forecast a fall, and they rank stocks by recent volatility (rank correlation 0.95 to 1.00). So they learned "prices drift up, volatile ones more", and prices happened to rise. The graph made no difference: the GNN matched the CNN almost exactly. I tuned them on a year of data before the test, 20 settings each, and not one beat naive there. My claim is still "these found nothing", not "deep learning can't work".

**How do you know there's no leakage?**
Every model sees history up to the forecast date and nothing after it. The scored dates are the next 20 sessions, and forecast dates are 21 sessions apart, so no two windows of the same stock overlap. Inside the networks, the last training label ends at least 5 sessions before validation starts. Tests change future prices and check that earlier features, graphs, weights and VaR don't move. In the portfolio backtest the selector only sees prices strictly before the decision day. A test multiplies a stock's later prices by 3 and checks that earlier decisions don't change.

**Why cluster the bootstrap by origin date?**
On the same date, all stocks share that week's market move, so their errors aren't independent. Resampling 864 individual errors would give intervals that look much tighter than they are, so I resample whole dates.

## GenAI

**How do you stop prompt injection from news headlines?**
Headlines and summaries are wrapped in `<untrusted>` tags, and the system prompt says never to follow instructions inside them. A fake closing tag inside a headline is stripped, so it can't break out. Emails and phone numbers are masked before anything reaches a prompt. Sentiment output must be strict JSON with known keys and a score range, or the article is just left unscored. That's tested, but I haven't red-teamed it against a live model.

**What happens when the LLM is down?**
Every call goes through one `chat()` function: a 30-second timeout, retry on 429 and 5xx, no retry on a bad key. It raises one error type with a reason a person can act on. The explainer, sentiment and Ask steps catch it, mark themselves skipped with that reason, and the run finishes. The agent eval covers server down, a rejected key, a missing key and a used-up budget.

**How good are the RAG answers?**
I don't have that number yet, and I won't guess. I built a 30-question gold set from stored facts, 8 of them deliberately unanswerable, and a scorer for groundedness, correct refusals and wrong numbers. Retrieval recall@8 is 22 of 22 with offline embeddings, after a fix I made having seen which questions failed, so I wouldn't quote it as 100% on new ones. The answer metrics need a live LLM run, which I haven't done.

## Agentic AI

**What makes this an agent and not a pipeline?**
In one sense it is a pipeline. The main run is a fixed graph with two decisions: stop if nothing passes screening, and skip the explainer if the LLM or vector store isn't there. The agent part is how it handles failure and budget, and the chat mode. There, follow-up questions are routed to one of four typed tools, the arguments are validated, and a stock that isn't in the run is refused. I'd rather describe it accurately than oversell it.

**How did you evaluate it?**
Twenty scripted runs of the real graph with faults injected: missing tickers, the price source down, a database lock, the LLM down or refusing or out of budget, every stock failing screening, conflicting forecasts, a stuck forecasting node, an impossible weight cap, bad input. For each I check that it completed, took the expected branch and showed a message with the right words. On real data all 20 pass all three checks. On the first pass one scenario "failed", and it turned out my expectation was wrong, not the agent.

**Why a human approval gate?**
The graph can only produce a draft. A portfolio becomes "recommended" only when someone calls approve with their name, and that's stored with a timestamp. For anything that looks like financial advice, a person has to own the decision.

## FDE

**How would you roll this out at a small advisory firm?**
First I'd check the discovery note against their real weekly workflow, and measure how long the analyst spends on the manual version, because my time-saved figure is only an assumption. Then: their universe, cap and risk preference in a config file, their holdings export read with their own column names, the weekly note on a schedule, and one reviewer approving drafts. No code changes per firm.

**What's the compliance story?**
In India, paid advice needs SEBI registration. This is research support for a registered firm's own staff, not advice to clients. Every output says so, nothing is recommended without a named approver, and each number in the note keeps its source and data date. The bigger practical issue is data licensing: Yahoo's data isn't for commercial use, so a real firm needs a licensed feed, which is one new collector class.

**What goes wrong in the field?**
Yahoo rate limits (the cache backs off and serves the last copy), expired keys (the error names the variable and how to fix it), and the NSE holiday calendar (a weekday fallback with a visible warning until the package updates). Each of those is in the runbook. A ticker can also disappear: Tata Motors' old listing stopped resolving after its demerger, and the snapshot run surfaced it.

## Quant

**Which VaR would you use, and why?**
Filtered historical simulation: divide returns by EWMA volatility, take the empirical quantile, scale back up to today's volatility. Over seven years its 99% VaR was breached on 1.00% of days, or 0.98% with an EVT tail, and it passed Kupiec and Christoffersen on all ten portfolios. Normal EWMA was breached twice as often as it should be. Plain historical simulation gets the count right but its breaches cluster: in March 2020 it had 8 to 10 in the US where the filtered version had 2 or 3. EVT only matters at 99.9%, and there I have under two expected breaches, so I wouldn't claim much.

**Does anything here have an edge?**
Not one I can show. No return model beats naive. Eleven strategies, including PPO and DQN, and none beats equal weight after costs. The deflated Sharpe ratio never reaches 0.95. I'd present the risk work as the useful part.

**Tell me about a result that fooled you.**
My first strategy run had max-Sharpe on neural forecasts as the best strategy in India. In half the months those networks forecast no move, so nothing was expected to beat cash, every Sharpe was negative, and maximizing a negative Sharpe picks the most volatile stocks, which happened to do well. Once fixed, the strategy went from 0.37 to -0.07. Also the breach model: AUC 0.76 against 0.35, significant after Holm, and I still don't believe it, because it's nine days and four of them are the same sell-off.

**What biases are in your backtest?**
- **Survivorship:** the universe is today's large caps applied back to 2019, which flatters equal weight most.
- **Flat risk-free rates:** 4% and 6.5%, not each year's.
- **India's benchmark** is a price index without dividends.
- **Flat costs:** 15 bps, ignoring Indian transaction taxes and market impact, which hurt a strategy turning over 29% to 39% a month.
- **Multiple testing:** six selector variants and thirty-one strategy runs, plus earlier experiments I haven't counted.

**Why Diebold-Mariano on averaged loss differences?**
Testing each of the 24 stocks separately gives 24 low-power tests and a multiple-testing problem. Averaging the loss difference across stocks at each date gives one series per model and horizon that respects the cross-sectional correlation. Then Holm across the 12 model-horizon tests. I treat the US and Indian dates of the same month as one observation, so it's 36 data points, not 864.
