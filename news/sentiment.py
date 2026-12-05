"""
LLM news sentiment and notability scoring.

The model must answer with strict JSON. A reply that doesn't parse or misses a
field leaves that one article unscored; it never crashes a batch.
"""

import json
import re

from llm import chat
from llm import prompts
from llm.guards import as_untrusted

SENTIMENT_SYSTEM_PROMPT = prompts.load("news_sentiment")


class NewsSentimentClient:
    """Scores one article with whichever LLM provider is configured (see llm/client.py)."""

    def score(self, headline: str, summary: str) -> dict | None:
        """Returns the validated JSON fields, or None if the reply wasn't valid JSON.

        Raises llm.LLMUnavailable when the provider is off or down; retries and the
        30 s timeout live in llm.chat so every provider behaves the same.
        """
        user_prompt = (f"Headline: {as_untrusted(headline, 1000)}\n"
                       f"Summary: {as_untrusted(summary or '(no summary provided)', 4000)}")
        response = chat(
            [{"role": "system", "content": SENTIMENT_SYSTEM_PROMPT},
             {"role": "user", "content": user_prompt}],
            purpose=prompts.tag("news_sentiment"), json_mode=True, num_ctx=2048,
        )
        return self._parse_response(response.text)

    @staticmethod
    def _parse_response(text: str) -> dict | None:
        """
        Pure function: extracts and validates the JSON object from the
        LLM's raw text response. Tolerant of the model wrapping JSON in
        markdown code fences or adding stray text around it — extracts
        the first {...} block found rather than requiring an exact match.
        No network calls here — this is what unit tests exercise directly.
        """
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

        required = {"sentiment_score", "sentiment_label", "is_notable_statement", "notable_reason"}
        if not required.issubset(data.keys()):
            return None

        try:
            score = float(data["sentiment_score"])
        except (TypeError, ValueError):
            return None
        score = max(-1.0, min(1.0, score))  # clamp in case the LLM drifts outside the documented range

        label = str(data["sentiment_label"]).lower()
        if label not in ("positive", "neutral", "negative"):
            label = "neutral"

        return {
            "sentiment_score": score,
            "sentiment_label": label,
            "is_notable_statement": bool(data["is_notable_statement"]),
            "notable_reason": str(data.get("notable_reason") or ""),
        }
