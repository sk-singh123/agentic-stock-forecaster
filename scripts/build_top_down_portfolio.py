"""
The top-down workflow: pick a country, get sector-diversified candidates,
choose how many stocks per sector you want, rank by multi-period
performance (10y/5y/3y/1y by default), and select the top N per sector.
Then hands off to every other script this project already has — screening,
forecasting, risk, portfolio construction, factor ranking, the critic — by
printing (and optionally running) the exact commands for the SELECTED
symbols only, not the whole candidate universe.

Usage:
    python scripts/build_top_down_portfolio.py --country US --stocks-per-sector 2
    python scripts/build_top_down_portfolio.py --country US --sector-count Technology=3 --sector-count Energy=1
    python scripts/build_top_down_portfolio.py --country India --stocks-per-sector 2 --auto-collect-prices
    python scripts/build_top_down_portfolio.py --country US --stocks-per-sector 2 --run-full-pipeline --start 2015-01-01 --end 2026-09-09
"""

import argparse
import logging
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.market_universe import all_candidates, available_countries, sectors_for
from database.session import SessionLocal
from universe.builder import InsufficientCandidateDataError, UniverseBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def parse_sector_count(s: str) -> tuple[str, int]:
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"--sector-count expects sector=N, e.g. Technology=3, got '{s}'")
    sector, count = s.split("=", 1)
    return sector.strip(), int(count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Top-down portfolio construction: country -> sector-diversified top stocks.")
    parser.add_argument("--country", required=True, choices=available_countries())
    parser.add_argument("--stocks-per-sector", type=int, default=None, help="Same count applied to every sector")
    parser.add_argument(
        "--sector-count", action="append", type=parse_sector_count, default=[],
        help="Per-sector override, e.g. --sector-count Technology=3. Repeatable. Sectors not mentioned get 0 "
             "unless --stocks-per-sector is also given as a fallback.",
    )
    parser.add_argument("--windows", type=int, nargs="+", default=[10, 5, 3, 1], help="Performance windows in years (default: 10 5 3 1)")
    parser.add_argument("--auto-collect-prices", action="store_true", help="Collect price history for every candidate before scoring")
    parser.add_argument("--collect-start", type=parse_date, default=None, help="Start date for --auto-collect-prices (default: 11 years back)")
    parser.add_argument("--run-full-pipeline", action="store_true", help="Actually invoke run_full_pipeline.py on the selected symbols, not just print the command")
    parser.add_argument("--start", type=parse_date, default=None, help="Pipeline start date (required if --run-full-pipeline)")
    parser.add_argument("--end", type=parse_date, default=None, help="Pipeline end date (required if --run-full-pipeline)")
    args = parser.parse_args()

    if not args.stocks_per_sector and not args.sector_count:
        parser.error("Provide --stocks-per-sector N (applied to all sectors) and/or --sector-count sector=N (per-sector overrides).")

    if args.stocks_per_sector is not None:
        stocks_per_sector: int | dict = {s: args.stocks_per_sector for s in sectors_for(args.country)}
        stocks_per_sector.update(dict(args.sector_count))
    else:
        stocks_per_sector = dict(args.sector_count)

    candidates = all_candidates(args.country)

    if args.auto_collect_prices:
        collect_start = args.collect_start or date(date.today().year - 11, date.today().month, date.today().day)
        collect_end = date.today()
        logger.info("Collecting price history for %d candidate(s) in %s (%s to %s)...", len(candidates), args.country, collect_start, collect_end)
        result = subprocess.run(
            [sys.executable, "scripts/collect_prices.py", *candidates, "--start", str(collect_start), "--end", str(collect_end)],
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        if result.returncode != 0:
            print("\nPrice collection failed — see output above.")
            return

    db = SessionLocal()
    try:
        try:
            result = UniverseBuilder(db).select_top_per_sector(
                args.country, stocks_per_sector, windows_years=args.windows
            )
        except InsufficientCandidateDataError as e:
            print(f"\n{e}")
            print("Tip: run with --auto-collect-prices, or run scripts/collect_prices.py for these symbols first:")
            print(f"  {' '.join(candidates)}")
            return
        except ValueError as e:
            print(f"\n{e}")
            return

        print(f"\n{'=' * 70}")
        print(f"TOP-DOWN SELECTION — {args.country}, windows={args.windows}")
        print(f"{'=' * 70}")
        for sector, symbols in result["selected"].items():
            print(f"\n  {sector}:")
            for symbol in symbols:
                score = result["scores"][symbol]
                windows_str = ", ".join(f"{w}:{v:+.1%}" for w, v in score["returns_by_window"].items())
                composite = score["composite_score"]
                print(f"    {symbol:<14} composite={composite:+.1%}   ({windows_str})")
        if result["warnings"]:
            print("\n  WARNINGS:")
            for w in result["warnings"]:
                print(f"    - {w}")

        flat_list = result["flat_list"]
        print(f"\n{'=' * 70}")
        print(f"SELECTED PORTFOLIO ({len(flat_list)} symbols): {flat_list}")
        print(f"{'=' * 70}")

        pipeline_start = args.start or date(date.today().year - 2, date.today().month, date.today().day)
        pipeline_end = args.end or date.today()
        symbols_str = " ".join(flat_list)

        print("\nNext steps — run the rest of this project's pipeline on JUST these symbols:\n")
        print(f"  python scripts/run_full_pipeline.py {symbols_str} --start {pipeline_start} --end {pipeline_end}")
        print(f"  python scripts/run_factor_ranking.py {symbols_str}")
        print(f"  python scripts/run_critic.py {symbols_str}")
        print(f"  python scripts/run_portfolio.py {symbols_str} --method max_sharpe --max-weight 0.4")
        print(f"  python scripts/run_portfolio_backtest.py {symbols_str} --method max_sharpe")

        if args.run_full_pipeline:
            if not (args.start and args.end):
                print("\n--run-full-pipeline requires --start and --end. Not running automatically.")
                return
            print(f"\nRunning run_full_pipeline.py on the selected {len(flat_list)} symbols now...\n")
            subprocess.run(
                [sys.executable, "scripts/run_full_pipeline.py", *flat_list, "--start", str(args.start), "--end", str(args.end)],
                cwd=str(Path(__file__).resolve().parents[1]),
            )
        print()
    finally:
        db.close()


if __name__ == "__main__":
    main()