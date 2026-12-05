# Agent eval (2026-12-06, synthetic prices)

| Measure | Result |
|---|---|
| Scenarios | 20 |
| Completed without crashing | 100% |
| Took the right branch | 100% |
| Clear user-facing message | 100% |
| Nodes per run (mean) | 8.89 |
| Seconds per run (median) | 16.37 |
| Chat tool selection (rules router) | 95% of 20 |

| Scenario | Category | Status | Branch | Message |
|---|---|---|---|---|
| baseline, LLM off | happy path | completed | yes | yes |
| LLM up and grounded | happy path | completed | yes | yes |
| unknown ticker in universe | missing data | completed | yes | yes |
| every ticker unknown | missing data | completed_no_candidates | yes | yes |
| benchmark missing | missing data | completed | yes | yes |
| fundamentals missing | missing data | completed | yes | yes |
| price provider down | provider down | completed_no_candidates | yes | yes |
| database locked once during screening | provider down | completed | yes | yes |
| LLM server down | LLM down | completed | yes | yes |
| hosted LLM key rejected | LLM down | completed | yes | yes |
| hosted LLM key missing | LLM down | completed | yes | yes |
| LLM budget of zero | LLM down | completed | yes | yes |
| vector store off | LLM down | completed | yes | yes |
| explanation not requested | happy path | completed | yes | yes |
| all stocks fail strict screening | all fail screening | completed_no_candidates | yes | yes |
| conflicting forecasts | conflicting forecasts | completed | yes | yes |
| forecasting stuck | timeout | stopped_timeout | yes | yes |
| weight cap too tight | portfolio | completed | yes | yes |
| invalid ticker in request | bad input | rejected | yes | yes |
| history window too short | bad input | rejected | yes | yes |

| Question | Expected | Chosen | Correct |
|---|---|---|---|
| What's the risk on JPM? | risk | risk | yes |
| How volatile is KO? | risk | risk | yes |
| What was XOM's worst drawdown? | risk | risk | yes |
| Is MSFT safe to hold? | risk | risk | yes |
| Show me Apple's VaR | risk | risk | yes |
| Forecast AAPL for the next 2 weeks | forecast | forecast | yes |
| Where will MSFT be next month? | forecast | forecast | yes |
| Predict KO over 15 trading days | forecast | forecast | yes |
| What's the price target for JPM next week? | forecast | forecast | yes |
| Give me a 5 day forecast for XOM | forecast | forecast | yes |
| Would KO pass if max debt to equity was 0.5? | screen | screen | yes |
| Which stocks pass the screen with ROE above 20%? | screen | screen | yes |
| Does JPM still qualify under the default thresholds? | screen | screen | yes |
| Filter out anything with debt above 1x | screen | screen | yes |
| Why was AAPL picked? | explain | explain | yes |
| Explain XOM's results in plain words | explain | explain | yes |
| What does the analysis say about MSFT's margins? | explain | screen | NO |
| Summarise what you know about KO | explain | explain | yes |
| Tell me about JPM | explain | explain | yes |
| Is NVDA in this run? | refuse | None | yes |
