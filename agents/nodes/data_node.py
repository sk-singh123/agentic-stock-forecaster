"""Data node: ensures price history exists for every symbol + the benchmark before anything downstream runs."""


def make_data_node(db):
    def data_node(state: dict) -> dict:
        from data_collection.sources.yfinance_source import YFinanceCollector

        collector = YFinanceCollector()
        symbols = list(dict.fromkeys([*state["universe"], state["benchmark"]]))
        log = list(state.get("log", []))
        errors = list(state.get("errors", []))
        total = 0
        for symbol in symbols:
            try:
                total += collector.collect_and_store(symbol, state["start_date"], state["end_date"], db)
            except Exception as e:  # noqa: BLE001 — one symbol's collection failure shouldn't halt the graph
                errors.append(f"data_node/{symbol}: {e}")

        log.append(f"data_node: collected {total} price rows across {len(symbols)} symbols")
        return {"log": log, "errors": errors}

    return data_node