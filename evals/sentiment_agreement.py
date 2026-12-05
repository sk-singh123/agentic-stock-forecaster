"""Sentiment check, step 3: agreement between your labels and the LLM's, with Cohen's kappa."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("positive", "neutral", "negative")


def main() -> int:
    path = ROOT / "evals/results/sentiment_labels.csv"
    with path.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["my_label"].strip().lower() in LABELS]
    if not rows:
        print("No rows have my_label filled in yet.")
        return 1
    pairs = [(r["my_label"].strip().lower(), r["llm_label"]) for r in rows]
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    mine, theirs = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(mine[label] * theirs[label] for label in LABELS) / (n * n)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else float("nan")
    confusion = {m: {t: sum(1 for a, b in pairs if a == m and b == t) for t in (*LABELS, "unparsed")} for m in LABELS}
    result = {"labelled": n, "agreement": round(observed, 3), "cohens_kappa": round(kappa, 3), "confusion": confusion}
    (ROOT / "evals/results/sentiment_agreement.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
