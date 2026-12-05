"""
Sentiment check, step 1: the LLM pre-labels up to 150 headlines from the bundled snapshot.
Step 2 is you: open evals/results/sentiment_labels.csv, fill `my_label` with positive,
neutral or negative for each row (ignore the LLM's column while you do it), and save.
Step 3: python evals/sentiment_agreement.py

    LLM_PROVIDER=ollama python evals/sentiment_prelabel.py
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import snapshot  # noqa: E402
from llm import LLMUnavailable, active_provider, model_name  # noqa: E402
from news.sentiment import NewsSentimentClient  # noqa: E402

OUT = ROOT / "evals/results/sentiment_labels.csv"
TARGET = 150


def main() -> int:
    news = snapshot.load()["news"]
    pool = [(s, a) for s, articles in sorted(news.items()) for a in articles[:4]]
    random.Random(7).shuffle(pool)
    sample = pool[:TARGET]
    client = NewsSentimentClient()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (symbol, article) in enumerate(sample, 1):
        try:
            scored = client.score(article["headline"], article.get("summary") or "")
        except LLMUnavailable as exc:
            print(f"Stopped at {i}: {exc}")
            break
        rows.append({"id": i, "symbol": symbol, "headline": article["headline"],
                     "llm_label": scored["sentiment_label"] if scored else "unparsed",
                     "llm_score": round(scored["sentiment_score"], 2) if scored else "", "my_label": ""})
        if i % 25 == 0:
            print(f"{i}/{len(sample)}")
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} headlines labelled by {active_provider()}/{model_name()} -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
