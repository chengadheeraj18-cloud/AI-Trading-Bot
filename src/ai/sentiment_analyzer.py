# =============================================================
# NEWS SENTIMENT ANALYZER
# Reads news headlines and figures out if they're positive or negative.
# Think of it like a robot that reads the news and takes notes.
# =============================================================

import requests
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime
import sys
sys.path.append("C:/TradingBot")
from config.config import FINNHUB_API_KEY, OLLAMA_MODEL, OLLAMA_BASE_URL
from src.data.data_collector import DataCollector
from src.utils.database import save_news_sentiment
from loguru import logger


class SentimentAnalyzer:
    """
    Analyzes news sentiment using multiple methods:
    1. VADER — Rule-based, very fast, great for short text
    2. TextBlob — Simple polarity scoring
    3. Ollama (Llama 3) — Local AI for deep understanding

    IMPORTANT FIX: VADER and TextBlob were both built for general
    English (product reviews, tweets, etc.), not financial news.
    Words like "surges," "rallies," or "beats expectations" mean
    nothing to them by default, so a clearly positive financial
    headline can incorrectly score as "neutral" (0.0). We fix this
    by teaching VADER a small custom dictionary of finance-specific
    words below, so financial language is understood correctly.
    """

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

        # ── FIX: teach VADER finance-specific vocabulary ───────
        # VADER lets us add custom words with our own scores, roughly
        # on a scale from -4 (extremely negative) to +4 (extremely
        # positive). This single fix makes financial headlines score
        # correctly instead of landing on a false "neutral" reading.
        financial_terms = {
            "surge": 2.5, "surges": 2.5, "surged": 2.5, "surging": 2.5,
            "soar": 2.5, "soars": 2.5, "soared": 2.5, "soaring": 2.5,
            "rally": 2.0, "rallies": 2.0, "rallied": 2.0, "rallying": 2.0,
            "jump": 1.8, "jumps": 1.8, "jumped": 1.8,
            "spike": 1.8, "spikes": 1.8, "spiked": 1.8,
            "climb": 1.5, "climbs": 1.5, "climbed": 1.5,
            "beat": 1.5, "beats": 1.5, "beating": 1.5,
            "outperform": 1.5, "outperforms": 1.5, "outperformed": 1.5,
            "upgrade": 1.8, "upgrades": 1.8, "upgraded": 1.8,
            "bullish": 2.0, "record-breaking": 2.0, "all-time high": 2.0,
            "breakthrough": 1.8, "strong demand": 1.5,
            "plunge": -2.5, "plunges": -2.5, "plunged": -2.5, "plunging": -2.5,
            "tumble": -2.0, "tumbles": -2.0, "tumbled": -2.0,
            "slump": -2.0, "slumps": -2.0, "slumped": -2.0,
            "sink": -1.8, "sinks": -1.8, "sank": -1.8,
            "plummet": -2.5, "plummets": -2.5, "plummeted": -2.5,
            "miss": -1.5, "misses": -1.5, "missed": -1.5,
            "downgrade": -1.8, "downgrades": -1.8, "downgraded": -1.8,
            "bearish": -2.0, "underperform": -1.5, "underperformed": -1.5,
            "bankruptcy": -3.0, "lawsuit": -1.5, "fraud": -2.5,
            "investigation": -1.2, "layoffs": -1.8, "recall": -1.5,
            "warning": -1.3, "cuts guidance": -2.0, "missed estimates": -1.8,
        }
        self.vader.lexicon.update(financial_terms)

        self.collector = DataCollector()
        logger.info("📰 SentimentAnalyzer initialized (with financial vocabulary)")

    def analyze_text(self, text: str) -> dict:
        """
        Analyze a single piece of text.
        Returns score from -1.0 (very negative) to +1.0 (very positive)
        """
        if not text or len(text) < 3:
            return {"score": 0, "label": "neutral", "confidence": 0}

        # VADER analysis (best for short headlines, now finance-aware)
        vader_scores = self.vader.polarity_scores(text)
        vader_compound = vader_scores["compound"]

        # TextBlob analysis
        blob = TextBlob(text)
        textblob_score = blob.sentiment.polarity

        # Combine scores (VADER weighted higher since it's finance-aware now)
        combined = (vader_compound * 0.7) + (textblob_score * 0.3)

        if combined >= 0.05:
            label = "positive"
        elif combined <= -0.05:
            label = "negative"
        else:
            label = "neutral"

        confidence = abs(combined)

        return {
            "score": round(combined, 4),
            "label": label,
            "confidence": round(confidence, 4),
            "vader": vader_compound,
            "textblob": textblob_score,
        }

    def analyze_with_ollama(self, text: str, symbol: str) -> dict:
        """
        Use local Llama 3 AI for deeper sentiment analysis.
        This sends the headline to Ollama running on your computer.
        """
        try:
            prompt = f"""You are a financial analyst. Analyze this news headline for {symbol} stock.
Respond in JSON format only, like: {{"sentiment": "positive/negative/neutral", "score": 0.7, "reason": "brief explanation"}}

Headline: {text}"""

            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1}
                },
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                raw_text = result.get("response", "{}")

                import json, re
                json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
                if json_match:
                    data = json.loads(json_match.group())
                    return {
                        "score": float(data.get("score", 0)),
                        "label": data.get("sentiment", "neutral"),
                        "reason": data.get("reason", ""),
                        "source": "ollama_llama3"
                    }
        except Exception as e:
            logger.debug(f"Ollama not available: {e}")

        return self.analyze_text(text)

    def analyze_symbol_news(self, symbol: str, use_ollama: bool = False) -> dict:
        """
        Analyze all recent news for a stock symbol.
        Returns overall sentiment summary.
        """
        news = self.collector.get_news_finnhub(symbol)

        if not news:
            return {"symbol": symbol, "overall_score": 0, "label": "neutral", "articles": 0}

        scores = []
        analyzed = []

        for article in news:
            headline = article.get("headline", "")
            if not headline:
                continue

            if use_ollama:
                result = self.analyze_with_ollama(headline, symbol)
            else:
                result = self.analyze_text(headline)

            result["headline"] = headline
            result["source"] = article.get("source", "")
            result["published_at"] = article.get("datetime", "")
            analyzed.append(result)
            scores.append(result["score"])

            # Save to database
            save_news_sentiment({
                "symbol": symbol,
                "headline": headline,
                "source": result.get("source", ""),
                "sentiment_score": result["score"],
                "sentiment_label": result["label"],
                "published_at": result.get("published_at", ""),
                "url": article.get("url", "")
            })

        if not scores:
            return {"symbol": symbol, "overall_score": 0, "label": "neutral", "articles": 0}

        overall_score = sum(scores) / len(scores)
        label = "positive" if overall_score > 0.05 else "negative" if overall_score < -0.05 else "neutral"

        logger.info(
            f"📰 {symbol} sentiment: {label.upper()} "
            f"(score: {overall_score:.3f}, articles: {len(scores)})"
        )

        return {
            "symbol": symbol,
            "overall_score": round(overall_score, 4),
            "label": label,
            "articles": len(scores),
            "articles_data": analyzed[:5],  # Return top 5
            "positive_count": sum(1 for s in scores if s > 0.05),
            "negative_count": sum(1 for s in scores if s < -0.05),
            "neutral_count": sum(1 for s in scores if -0.05 <= s <= 0.05),
        }


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    analyzer = SentimentAnalyzer()

    print("📰 Testing single headline analysis (positive)...")
    result = analyzer.analyze_text("Apple stock surges after record-breaking earnings report")
    print(f"   Score: {result['score']}")
    print(f"   Label: {result['label']}")

    print("\n📰 Testing negative headline...")
    result2 = analyzer.analyze_text("Company shares plunge amid fraud investigation")
    print(f"   Score: {result2['score']}")
    print(f"   Label: {result2['label']}")

    print("\n📰 Testing a few more financial headlines...")
    more_tests = [
        "Stock price jumps higher on strong demand",
        "Revenue beats expectations, stock rallies",
        "Company issues warning, shares tumble",
        "Analysts upgrade stock to buy rating",
    ]
    for headline in more_tests:
        r = analyzer.analyze_text(headline)
        print(f"   [{r['label']:>8}] ({r['score']:+.3f})  {headline}")

    print("\n📰 Fetching and analyzing real news for AAPL...")
    summary = analyzer.analyze_symbol_news("AAPL")
    print(f"\n   Symbol: {summary['symbol']}")
    print(f"   Overall sentiment: {summary['label']} (score: {summary['overall_score']})")
    print(f"   Articles analyzed: {summary['articles']}")
    print(f"   Positive: {summary.get('positive_count', 0)} | "
          f"Negative: {summary.get('negative_count', 0)} | "
          f"Neutral: {summary.get('neutral_count', 0)}")