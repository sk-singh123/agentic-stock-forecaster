"""Per-stock counts, date filters and deterministic deduplication."""
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit
import re
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree
from urllib.parse import urlparse
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def curate(raw, symbol, company, start, end, target):
    if not 1 <= target <= 100 or start > end:
        raise ValueError("Invalid news target or date range")
    seen_urls, seen_titles, articles = set(), set(), []
    company_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", company) if w.lower() not in {"incorporated", "limited", "corporation", "company", "bank", "group", "holdings", "financial", "services"}]
    for item in sorted(raw, key=lambda x: x.get("datetime", 0), reverse=True):
        if not item.get("datetime") or not item.get("headline"):
            continue
        published = datetime.fromtimestamp(item["datetime"], timezone.utc)
        if not start <= published.date() <= end:
            continue
        url = urlsplit(item.get("url", ""))
        if url.scheme not in {"http", "https"} or not url.netloc:
            continue
        canonical = urlunsplit((url.scheme, url.netloc.lower(), url.path.rstrip("/"), "", ""))
        title = re.sub(r"\W+", " ", item["headline"].lower()).strip()
        related = {s.strip().upper() for s in str(item.get("related", "")).split(",")}
        content = (item["headline"]+" "+item.get("summary", "")).lower()
        exact = symbol.upper() in related
        company_match = any(re.search(r"\b"+re.escape(word)+r"\b", content) for word in company_words)
        if not exact and not company_match:
            continue
        if canonical in seen_urls or title in seen_titles:
            continue
        seen_urls.add(canonical)
        seen_titles.add(title)
        articles.append({"symbol": symbol, "headline": item["headline"], "publisher": item.get("source") or "Unknown",
                         "published_at": published.isoformat(), "url": canonical,
                         "summary": item.get("summary") or "Provider supplied no summary",
                         "relevance": "Provider ticker association" if exact else "Company-name match; may be ambiguous",
                         "sentiment": "Not scored", "sentiment_uncertainty": "No validated sentiment probability available"})
        if len(articles) == target:
            break
    return {"requested": target, "actual": len(articles), "articles": articles,
            "coverage": "Finnhub company-news coverage is limited; target is not a guarantee. This endpoint has no pagination."}


def fetch_finnhub(symbol, company, start, end, target):
    from config.settings import settings
    if not settings.finnhub_api_key:
        raise ValueError("FINNHUB_API_KEY is missing; news unavailable")
    from data_collection.provider_cache import RateLimited, cached

    def download():
        session = requests.Session()
        retry = Retry(total=2, backoff_factor=1, status_forcelist=[500, 502, 503], respect_retry_after_header=False)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        try:
            response = session.get("https://finnhub.io/api/v1/company-news", params={"symbol": symbol, "from": str(start), "to": str(end)},
                                   headers={"X-Finnhub-Token": settings.finnhub_api_key}, timeout=15)
            if response.status_code == 429:
                raise RateLimited("Finnhub returned HTTP 429")
            if response.status_code != 200:
                raise RuntimeError(f"News provider status {response.status_code}; coverage or rate limit may apply")
            raw = response.json()
            if not isinstance(raw, list):
                raise ValueError("Unexpected news provider response")
            return raw
        finally:
            session.close()

    return curate(cached("finnhub", f"company-news:{symbol}:{start}:{end}", download), symbol, company, start, end, target)


def fetch_yahoo(symbol, company, start, end, target):
    """Key-free recent news; Yahoo's ticker feed is not a historical news archive."""
    import yfinance as yf
    from data_collection.provider_cache import cached
    count = min(100, max(30, target*3))
    try:
        articles = cached("yahoo", f"news:{symbol}:{count}", lambda: yf.Ticker(symbol).get_news(count=count), ttl=15 * 60)
    except Exception:
        articles = []
    raw = []
    for article in articles:
        content = article.get("content") or article
        published = content.get("pubDate") or content.get("displayTime")
        try:
            stamp = datetime.fromisoformat(published.replace("Z", "+00:00")).timestamp() if published else content.get("providerPublishTime")
        except (ValueError, AttributeError):
            continue
        canonical = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
        provider = content.get("provider") or {}
        # A ticker feed may include broad market stories: retain explicit ticker
        # associations when provided; otherwise require a company-name match.
        tickers = content.get("relatedTickers") or article.get("relatedTickers") or []
        raw.append({"datetime":stamp, "headline":content.get("title", ""),
            "url":canonical.get("url", "") or content.get("link", ""),
            "source":provider.get("displayName", "") or content.get("publisher", ""),
            "summary":content.get("summary", ""), "related":",".join(tickers)})
    result = curate(raw, symbol, company, start, end, target)
    if result["actual"] < target:
        try:
            raw.extend(yahoo_rss(symbol))
            result = curate(raw, symbol, company, start, end, target)
        except (requests.RequestException, ValueError, ElementTree.ParseError):
            result["notice"] = "Yahoo RSS unavailable; showing any matching articles from the ticker feed."
    result["provider"] = "Yahoo Finance"
    result["coverage"] = "Yahoo Finance recent ticker news, no API key. Date filtering applies only to the available recent feed; historical coverage and target counts are not guaranteed. No pagination is available."
    return result


def yahoo_rss(symbol):
    response = requests.get("https://finance.yahoo.com/rss/headline", params={"s":symbol},
                            headers={"User-Agent":"Mozilla/5.0"}, timeout=15)
    response.raise_for_status()
    if len(response.content)>5_000_000:
        raise ValueError("News feed exceeds response size limit")
    root = ElementTree.fromstring(response.content)
    rows = []
    for item in root.findall("./channel/item")[:100]:
        try:
            published = parsedate_to_datetime(item.findtext("pubDate", ""))
        except (ValueError, TypeError):
            continue
        link = item.findtext("link", "")
        source = item.findtext("source") or urlparse(link).hostname or "Yahoo Finance RSS"
        rows.append({"headline":item.findtext("title", ""), "summary":item.findtext("description", ""),
                     "datetime":published.timestamp(), "url":link, "source":source, "related":""})
    return rows


def fetch_news(symbol, company, start, end, target, provider="Auto"):
    from config.settings import settings
    if not 1 <= target <= 100 or start > end:
        raise ValueError("Invalid news target or date range")
    if provider not in {"Auto", "Yahoo Finance", "Finnhub", "Bundled snapshot"}:
        raise ValueError("Unknown news provider")
    if provider == "Bundled snapshot":
        return fetch_snapshot(symbol, start, end, target)
    if provider == "Finnhub" or (provider == "Auto" and settings.finnhub_api_key):
        try:
            result = fetch_finnhub(symbol, company, start, end, target)
            result["provider"] = "Finnhub"
            if result["actual"] or provider == "Finnhub":
                return result
        except Exception:
            if provider == "Finnhub":
                raise
        result = fetch_yahoo(symbol, company, start, end, target)
        result["notice"] = "Finnhub failed or returned no matching articles; used Yahoo Finance recent news instead."
        return result
    return fetch_yahoo(symbol, company, start, end, target)


def fetch_snapshot(symbol, start, end, target):
    """Headlines frozen in the bundled snapshot; works offline but never newer than the snapshot."""
    from analysis import snapshot
    articles = []
    for item in snapshot.headlines(symbol):
        published = datetime.fromisoformat(item["published_at"])
        if start <= published.date() <= end:
            articles.append({"symbol": symbol, "headline": item["headline"], "publisher": item.get("publisher") or "Unknown",
                             "published_at": item["published_at"], "url": item["url"],
                             "summary": item.get("summary") or "Provider supplied no summary",
                             "relevance": "Collected for this ticker when the snapshot was made",
                             "sentiment": "Not scored", "sentiment_uncertainty": "No validated sentiment probability available"})
    articles = articles[:target]
    frozen = snapshot.manifest().get("end", "unknown date")
    return {"requested": target, "actual": len(articles), "articles": articles, "provider": "Bundled snapshot",
            "coverage": f"Yahoo headlines frozen when the snapshot was made (prices through {frozen}). Pick dates "
                        "inside that window; nothing newer is available offline."}


def score_articles(results, client=None):
    """Optional LLM sentiment. If the provider is off or fails, articles are kept and marked unscored."""
    from llm import LLMUnavailable, active_provider, model_name
    from news.sentiment import NewsSentimentClient
    client = client or NewsSentimentClient()
    skipped_reason = None
    for result in results.values():
        for article in result["articles"]:
            if skipped_reason:
                break
            try:
                score = client.score(article["headline"][:1000], article["summary"][:4000])
            except LLMUnavailable as exc:
                skipped_reason = str(exc)
                break
            except Exception as exc:  # noqa: BLE001 - a broken client must not lose the fetched articles
                skipped_reason = f"Sentiment model unavailable ({type(exc).__name__})."
                break
            if score:
                article["sentiment"] = score["sentiment_label"]
                article["sentiment_score"] = score["sentiment_score"]
                article["sentiment_uncertainty"] = (f"Generated by {active_provider()}/{model_name()}; "
                                                    "not a calibrated probability and may be wrong")
        if skipped_reason:
            result["sentiment_status"] = f"Sentiment skipped: {skipped_reason} Articles are kept, unscored."
    if skipped_reason:
        for result in results.values():
            result.setdefault("sentiment_status", f"Sentiment skipped: {skipped_reason} Articles are kept, unscored.")
    return results
