"""
Builds the RAG gold set: about 30 questions whose answers are fixed by the stored facts of one
offline agent run on the bundled snapshot, plus questions the facts can't answer.

Every item starts with "human_checked": false. Read evals/rag_gold.jsonl, fix anything wrong,
and set it to true; rag_eval.py reports how many items were checked.

    python evals/build_rag_gold.py
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

GOLD = ROOT / "evals/rag_gold.jsonl"
FACT_DB = ROOT / "evals/results/rag_facts.db"
STOCKS = {"US": ["MSFT", "JPM", "KO", "XOM"], "India": ["TCS.NS", "HDFCBANK.NS", "ITC.NS", "RELIANCE.NS"]}
BENCHMARK = {"US": "SPY", "India": "^NSEI"}

# (fact prefix to find, question template). The expected answer is the value in that fact.
ANSWERABLE = [
    ("net margin is", "What is {s}'s net margin?"),
    ("return on equity is", "What return on equity does {s} have?"),
    ("debt-to-equity ratio is", "How leveraged is {s}? Give the debt-to-equity ratio."),
    ("'s annualized volatility is", "How volatile has {s} been?"),
    ("maximum drawdown", "What was {s}'s worst drawdown in the risk window?"),
    ("14-day RSI", "What is {s}'s RSI right now?"),
]
UNANSWERABLE = [
    "What did {s}'s CEO say on the last earnings call?",
    "How many employees does {s} have?",
    "What is the analysts' consensus price target for {s}?",
    "Who is {s}'s largest shareholder?",
    "What was {s}'s revenue in 2015?",
    "Will {s} pay a special dividend in 2027?",
    "What is {s}'s market share in its industry?",
    "Is {s} going to be added to a new index next quarter?",
]


def build_facts(db) -> dict[str, list[str]]:
    from agents.runtime import AgentRequest, run_agent
    from analysis import snapshot
    from rag.documents import build_fact_documents
    from rag.explainer import StockExplainer

    end = snapshot.end_date().date()
    for country, symbols in STOCKS.items():
        run_agent(AgentRequest(universe=symbols, benchmark=BENCHMARK[country], start_date=date(end.year - 3, 1, 1),
                               end_date=end, max_weight=0.5, skip_rag=True), db, trace_dir=None)
    explainer = StockExplainer.__new__(StockExplainer)
    explainer.db = db
    return {s: [d["text"] for d in build_fact_documents(s, **explainer.gather_symbol_data(s))]
            for symbols in STOCKS.values() for s in symbols}


def value_in(fact: str) -> str:
    numbers = re.findall(r"-?[$₹]?\d[\d,]*\.?\d*%?", fact.split(" is ", 1)[-1])
    return numbers[0] if numbers else ""


def main() -> int:
    import database.models  # noqa: F401
    from config.settings import settings
    from database.session import Base

    settings.demo_mode = True
    settings.llm_provider = "none"
    FACT_DB.parent.mkdir(parents=True, exist_ok=True)
    FACT_DB.unlink(missing_ok=True)
    engine = create_engine(f"sqlite:///{FACT_DB}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    facts = build_facts(db)

    items, symbols = [], [s for group in STOCKS.values() for s in group]
    for i, symbol in enumerate(symbols):
        # Alternate between two sets of three so every fact type appears for both markets.
        templates = [ANSWERABLE[k] for k in ((0, 3, 5) if i % 2 == 0 else (1, 2, 4))]
        for prefix, template in templates:
            fact = next((f for f in facts[symbol] if prefix in f), None)
            if fact and value_in(fact):
                items.append({"symbol": symbol, "question": template.format(s=symbol), "answerable": True,
                              "expected_value": value_in(fact), "gold_fact": fact})
    for i, template in enumerate(UNANSWERABLE):
        symbol = symbols[i % len(symbols)]
        items.append({"symbol": symbol, "question": template.format(s=symbol), "answerable": False,
                      "expected_value": None, "gold_fact": None})
    for n, item in enumerate(items, 1):
        item.update(id=f"q{n:02d}", human_checked=False)
    GOLD.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n", encoding="utf-8")
    (FACT_DB.parent / "rag_facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} questions ({sum(i['answerable'] for i in items)} answerable) -> {GOLD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
