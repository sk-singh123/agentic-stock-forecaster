# Onboarding a new firm

The target is first value in under 15 minutes: the firm's own universe, limits and holdings in a weekly note. No code changes are needed. You need Python 3.12 (or Docker) and the firm's holdings export as a CSV.

## 1. Install (3 minutes)

```bash
git clone https://github.com/sk-singh123/agentic-stock-forecaster
cd agentic-stock-forecaster
pip install -r requirements-lock.txt
```

## 2. Make the firm's folder (5 minutes)

```bash
cp -r customers/sample-advisory customers/<firm>
```

Edit `customers/<firm>/customer.toml`:

- `name`, and `reviewer_role` (who approves drafts)
- `[risk]`: `max_weight` (per-stock cap), `risk_preference` (`Conservative`, `Balanced` or `Growth`), and `flag_volatility_above`
- one `[[markets]]` block per market, with its `benchmark` (`^NSEI` or `SPY`) and `universe` (Yahoo tickers; NSE ones end in `.NS`)
- `[report] output_dir`

Copy the firm's holdings export into the folder, and set `[holdings]` to its column names. Only symbol, quantity and price are read. Remove client names or account numbers from the file first; the tool doesn't need them.

The config is checked when it loads. A cap that can't add up to 100% for the universe size, or a missing holdings column, gives an error saying what to change.

## 3. First report (3 to 5 minutes, mostly waiting)

Offline, from the bundled snapshot (good for checking the config):

```bash
DEMO_MODE=true python scripts/weekly_report.py customers/<firm>/customer.toml
```

Live data from Yahoo:

```bash
DATABASE_URL=sqlite:///data/runs/<firm>.db python scripts/weekly_report.py customers/<firm>/customer.toml
```

On Windows PowerShell, set variables first: `$env:DEMO_MODE="true"`.

The note lands in `output_dir/<date>.md`. In demo mode it can only use stocks that are in the snapshot (the 73 curated tickers).

## 4. Make it weekly (2 minutes)

- GitHub Actions: `.github/workflows/weekly-report.yml` already runs on Saturdays. Point it at the new folder.
- Windows Task Scheduler: a weekly task running `python scripts\weekly_report.py customers\<firm>\customer.toml` in the repository folder.

## 5. Approval

The note shows draft weights. To mark a run as approved, start the API (`uvicorn api.main:app`) and have the reviewer call:

```bash
curl -X POST localhost:8000/v1/runs/<run_id>/approve -H "content-type: application/json" \
     -d '{"reviewer": "<name>", "note": "checked caps and turnover"}'
```

The run ID is printed at the end of each market's section in the note.
