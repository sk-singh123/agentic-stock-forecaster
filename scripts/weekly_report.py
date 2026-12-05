"""
Weekly research report for one customer: runs the agent for each market in the
customer's config and writes a Markdown report a reviewer can read in a few minutes.

    python scripts/weekly_report.py customers/sample-advisory/customer.toml
    python scripts/weekly_report.py customers/sample-advisory/customer.toml --end 2026-12-04

The draft portfolios in the report are drafts. They become recommendations only
after the reviewer approves the run (POST /v1/runs/{id}/approve).
"""

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.runtime import run_agent  # noqa: E402
from config.settings import settings  # noqa: E402
from customers.config import load_customer, load_holdings  # noqa: E402


def fmt_pct(value):
    return "n/a" if value is None else f"{value:.1%}"


def market_section(country, request, outcome, config, holdings) -> list[str]:
    result, trace = outcome["result"], outcome["trace"]
    shortlist = result.get("shortlist") or []
    lines = [f"## {country}: {len(shortlist)} of {len(request.universe)} stocks passed screening", ""]
    failed = {s: v for s, v in (result.get("screening_summary") or {}).items() if not v["passed"]}
    if failed:
        lines.append("Did not pass screening: " + "; ".join(
            f"{s} ({', '.join(v['reasons']) or 'not enough data'})" for s, v in failed.items()) + ".")
        lines.append("")
    if not shortlist:
        return lines + ["Nothing to allocate this week.", ""]

    lines += ["| Stock | Volatility | Max drawdown | Critic confidence | Main objection |", "|---|---|---|---|---|"]
    for symbol in shortlist:
        risk = (result.get("risk_summary") or {}).get(symbol) or {}
        critique = (result.get("critiques") or {}).get(symbol) or {}
        objection = (critique.get("objections") or [{}])[0].get("evidence", "none")
        vol = risk.get("volatility")
        flag = " (above limit)" if vol and vol > config.risk.flag_volatility_above else ""
        lines.append(f"| {symbol} | {fmt_pct(vol)}{flag} | {fmt_pct(risk.get('max_drawdown'))} | "
                     f"{critique.get('confidence_level', 'n/a')} | {objection} |")
    lines.append("")

    portfolio = result.get("portfolio") or {}
    if portfolio.get("status") != "draft_awaiting_approval":
        lines += [f"No draft portfolio: {portfolio.get('reason', 'not built')}", ""]
    else:
        lines += [f"Draft portfolio ({portfolio['method']}, cap {config.risk.max_weight:.0%}), "
                  f"awaiting {config.reviewer_role.lower()} approval:", "",
                  "| Stock | Draft weight | Current weight | Change |", "|---|---|---|---|"]
        draft = portfolio["weights"]
        market_holdings = {s: w for s, w in holdings.items() if s in request.universe}
        scale = sum(market_holdings.values()) or 1.0
        for symbol in sorted(set(draft) | set(market_holdings)):
            current = market_holdings.get(symbol, 0.0) / scale
            lines.append(f"| {symbol} | {draft.get(symbol, 0.0):.1%} | {current:.1%} | "
                         f"{draft.get(symbol, 0.0) - current:+.1%} |")
        if market_holdings:
            turnover = sum(abs(draft.get(s, 0.0) - market_holdings.get(s, 0.0) / scale)
                           for s in set(draft) | set(market_holdings)) / 2
            lines.append(f"\nOne-way turnover to reach the draft: {turnover:.1%} of the {country} book.")
        lines.append("")
    if result.get("skipped_steps"):
        lines.append("Skipped: " + "; ".join(f"{k}: {v}" for k, v in result["skipped_steps"].items()) + ".")
    lines += [f"Run `{outcome['run_id']}`, {trace['total_ms'] / 1000:.0f} s, path: {' -> '.join(trace['path'])}.", ""]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("customer", help="path to customers/<name>/customer.toml")
    parser.add_argument("--end", help="last data date (default: snapshot end in demo mode, else yesterday)")
    args = parser.parse_args()

    config = load_customer(args.customer)
    if args.end:
        end = date.fromisoformat(args.end)
    elif settings.demo_mode:
        from analysis import snapshot
        end = snapshot.end_date().date()
    else:
        end = date.today() - timedelta(days=1)
    holdings = load_holdings(config)

    from database.migrate import upgrade_to_head
    from database.session import SessionLocal
    upgrade_to_head()

    started = time.perf_counter()
    sections, outcomes = [], {}
    for country, request in config.agent_requests(end).items():
        with SessionLocal() as db:
            outcomes[country] = run_agent(request, db)
        sections += market_section(country, request, outcomes[country], config, holdings)
    seconds = time.perf_counter() - started

    data_source = "bundled snapshot" if settings.demo_mode else "Yahoo Finance"
    header = [f"# Weekly research note: {config.name}", "",
              f"Data through {end} ({data_source}). Prepared {date.today()} for the {config.contact_role.lower()}; "
              f"generated in {seconds:.0f} s.", "",
              "Research support, not investment advice. Forecasts are uncertain, fundamentals are the latest "
              "provider snapshot rather than point-in-time data, and every draft portfolio needs a person's "
              "approval before anyone acts on it.", ""]
    out_dir = Path(config.report.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{end}.md"
    path.write_text("\n".join(header + sections), encoding="utf-8")
    summary = {"report": str(path), "seconds": round(seconds, 1),
               "runs": {c: {"run_id": o["run_id"], "status": o["status"]} for c, o in outcomes.items()}}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
