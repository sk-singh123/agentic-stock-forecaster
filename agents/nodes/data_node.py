"""Data node: makes sure prices, indicators and (offline) screening ratios exist before screening runs."""


def make_data_node(db):
    def data_node(state: dict) -> dict:
        from config.settings import settings
        from technical_indicators.engine import IndicatorEngine

        if settings.demo_mode:
            from data_collection.sources.snapshot_source import SnapshotCollector, seed_metrics_from_snapshot
            collector = SnapshotCollector()
        else:
            from data_collection.sources.yfinance_source import YFinanceCollector
            collector = YFinanceCollector()
        symbols = list(dict.fromkeys([*state["universe"], state["benchmark"]]))
        log = list(state.get("log", []))
        errors = list(state.get("errors", []))
        total = 0
        for symbol in symbols:
            try:
                total += collector.collect_and_store(symbol, state["start_date"], state["end_date"], db)
                if symbol == state["benchmark"]:
                    continue
                # Screening reads RSI from the indicator table; nothing upstream filled it in.
                IndicatorEngine(db).compute_and_store(symbol)
                if settings.demo_mode:
                    seed_metrics_from_snapshot(db, symbol)
            except Exception as e:  # noqa: BLE001 - one symbol's collection failure shouldn't halt the graph
                errors.append(f"data_node/{symbol}: {e}")

        source = "bundled snapshot" if settings.demo_mode else "Yahoo"
        log.append(f"data_node: collected {total} price rows across {len(symbols)} symbols from {source}")
        return {"log": log, "errors": errors}

    return data_node
