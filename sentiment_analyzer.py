"""
Lexicon + rule-based sentiment analyzer tuned for news articles, financial commentary,
and social media comments (positive / negative / neutral).
Works out-of-the-box with zero external downloads; uses vaderSentiment if installed
and augments it with financial & business domain signals.
"""

import math
import re
from typing import Dict

# Domain + general sentiment lexicon (scores roughly in [-3.5, +3.5])
LEXICON: Dict[str, float] = {
    # Strong positive
    "bullish": 2.6,
    "outperform": 2.4,
    "upgrade": 2.3,
    "upgraded": 2.3,
    "soar": 2.5,
    "soared": 2.5,
    "soaring": 2.5,
    "surge": 2.4,
    "surged": 2.4,
    "surging": 2.4,
    "rally": 2.2,
    "rallied": 2.2,
    "breakout": 2.1,
    "multibagger": 2.5,
    "record": 1.6,
    "excellent": 2.7,
    "outstanding": 2.8,
    "awesome": 2.7,
    "amazing": 2.6,
    "great": 2.3,
    "best": 2.4,
    "brilliant": 2.5,
    "superb": 2.6,
    "fantastic": 2.6,
    "impressive": 2.2,
    "stellar": 2.5,
    "boom": 2.2,
    "booming": 2.2,
    # Moderate positive
    "positive": 1.8,
    "profit": 1.8,
    "profits": 1.8,
    "profitable": 2.0,
    "profitability": 1.6,
    "gain": 1.6,
    "gains": 1.6,
    "gained": 1.6,
    "growth": 1.8,
    "grow": 1.5,
    "growing": 1.6,
    "grew": 1.6,
    "strong": 1.8,
    "stronger": 1.9,
    "strongest": 2.1,
    "strength": 1.7,
    "strengthen": 1.7,
    "strengthens": 1.7,
    "robust": 1.9,
    "healthy": 1.7,
    "resilient": 1.7,
    "expansion": 1.6,
    "expand": 1.5,
    "expanding": 1.5,
    "expanded": 1.5,
    "commissioning": 1.2,
    "commissioned": 1.3,
    "commissions": 1.2,
    "approve": 1.3,
    "approved": 1.4,
    "approves": 1.4,
    "award": 1.6,
    "awards": 1.4,
    "awarded": 1.6,
    "win": 1.8,
    "wins": 1.8,
    "won": 1.8,
    "beat": 1.8,
    "beats": 1.8,
    "rise": 1.5,
    "rises": 1.5,
    "rising": 1.5,
    "rose": 1.5,
    "jump": 1.8,
    "jumped": 1.8,
    "jumps": 1.8,
    "increase": 1.4,
    "increased": 1.4,
    "increases": 1.4,
    "increasing": 1.4,
    "higher": 1.3,
    "high": 1.0,
    "upside": 1.8,
    "boost": 1.8,
    "boosted": 1.8,
    "boosts": 1.8,
    "optimistic": 2.0,
    "optimism": 1.9,
    "confidence": 1.6,
    "confident": 1.7,
    "momentum": 1.5,
    "recovery": 1.6,
    "recover": 1.5,
    "recovered": 1.5,
    "rebound": 1.6,
    "rebounded": 1.6,
    "dividend": 1.5,
    "buy": 1.4,
    "accumulate": 1.4,
    "hold": 0.4,
    "good": 1.8,
    "better": 1.7,
    "success": 2.0,
    "successful": 2.0,
    "successfully": 2.0,
    "benefit": 1.5,
    "benefits": 1.5,
    "benefited": 1.5,
    "opportunity": 1.4,
    "opportunities": 1.4,
    "innovation": 1.5,
    "innovative": 1.5,
    "sustainable": 1.4,
    "sustainability": 1.3,
    "renewable": 1.2,
    "green": 0.9,
    "clean": 1.1,
    "efficient": 1.4,
    "efficiency": 1.3,
    "leader": 1.5,
    "leading": 1.4,
    "top": 1.2,
    "improve": 1.6,
    "improved": 1.6,
    "improves": 1.6,
    "improving": 1.6,
    "improvement": 1.6,
    "up": 0.8,
    "support": 1.0,
    "supported": 1.0,
    "supports": 1.0,
    "love": 2.5,
    "like": 1.2,
    "happy": 2.1,
    "glad": 1.9,
    "trust": 1.6,
    "reliable": 1.7,
    "quality": 1.4,
    "solid": 1.6,
    "steady": 1.3,
    "stable": 1.3,
    "intact": 1.1,
    "track": 0.8,
    "achieve": 1.4,
    "achieved": 1.4,
    "progress": 1.4,
    "milestone": 1.6,
    "partnership": 1.4,
    "collaborate": 1.2,
    "collaboration": 1.2,
    "invest": 0.9,
    "investment": 1.0,
    # Strong negative
    "bearish": -2.6,
    "crash": -2.8,
    "crashed": -2.8,
    "crashing": -2.8,
    "plunge": -2.6,
    "plunged": -2.6,
    "plunging": -2.6,
    "slump": -2.4,
    "slumped": -2.4,
    "slumping": -2.4,
    "collapse": -2.8,
    "collapsed": -2.8,
    "fraud": -3.2,
    "scam": -3.2,
    "bankrupt": -3.2,
    "bankruptcy": -3.2,
    "default": -2.6,
    "defaulted": -2.6,
    "downgrade": -2.4,
    "downgraded": -2.4,
    "underperform": -2.2,
    "worst": -2.7,
    "terrible": -2.7,
    "horrible": -2.7,
    "awful": -2.6,
    "disaster": -2.8,
    "catastrophe": -2.9,
    "pathetic": -2.5,
    "trash": -2.5,
    "useless": -2.4,
    "avoid": -1.8,
    # Moderate negative
    "negative": -1.9,
    "loss": -2.0,
    "losses": -2.1,
    "lose": -1.8,
    "losing": -1.9,
    "lost": -1.7,
    "decline": -1.8,
    "declined": -1.8,
    "declines": -1.8,
    "declining": -1.8,
    "drop": -1.6,
    "dropped": -1.6,
    "drops": -1.6,
    "dropping": -1.6,
    "fall": -1.6,
    "falls": -1.6,
    "falling": -1.6,
    "fell": -1.6,
    "dip": -1.2,
    "dipped": -1.2,
    "slip": -1.3,
    "slipped": -1.3,
    "slide": -1.5,
    "slid": -1.5,
    "tumble": -2.1,
    "tumbled": -2.1,
    "weak": -1.9,
    "weaker": -2.0,
    "weakness": -1.9,
    "weakened": -1.9,
    "contracted": -1.6,
    "contraction": -1.7,
    "shrink": -1.6,
    "shrank": -1.6,
    "slowdown": -1.8,
    "slower": -1.4,
    "slow": -1.2,
    "lower": -1.3,
    "down": -0.9,
    "downside": -1.8,
    "miss": -1.6,
    "missed": -1.7,
    "misses": -1.6,
    "disappoint": -1.9,
    "disappointed": -2.0,
    "disappointing": -2.1,
    "disappointment": -2.1,
    "concern": -1.5,
    "concerns": -1.5,
    "concerned": -1.5,
    "worried": -1.6,
    "worry": -1.6,
    "risk": -1.4,
    "risks": -1.4,
    "risky": -1.6,
    "headwind": -1.7,
    "headwinds": -1.7,
    "pressure": -1.3,
    "pressured": -1.4,
    "drag": -1.4,
    "dragged": -1.4,
    "hurt": -1.7,
    "hurts": -1.7,
    "hit": -0.9,
    "penalty": -2.1,
    "penalties": -2.1,
    "fine": -1.4,
    "fined": -2.0,
    "lawsuit": -2.1,
    "litigation": -1.8,
    "probe": -1.6,
    "investigation": -1.5,
    "violation": -2.1,
    "notice": -0.7,
    "debt": -1.3,
    "deficit": -1.7,
    "delay": -1.6,
    "delayed": -1.7,
    "delays": -1.6,
    "halt": -1.7,
    "halted": -1.7,
    "shutdown": -1.9,
    "shut": -1.4,
    "cut": -1.3,
    "cuts": -1.3,
    "cutting": -1.2,
    "sell": -1.4,
    "selling": -1.3,
    "sold": -0.8,
    "exit": -1.0,
    "bad": -2.0,
    "poor": -2.0,
    "poorly": -2.0,
    "fail": -2.1,
    "failed": -2.1,
    "failure": -2.2,
    "problem": -1.6,
    "problems": -1.6,
    "issue": -1.1,
    "issues": -1.2,
    "crisis": -2.3,
    "volatile": -1.2,
    "volatility": -1.1,
    "uncertainty": -1.4,
    "uncertain": -1.4,
    "overvalued": -1.7,
    "expensive": -1.2,
    "hate": -2.5,
    "complaint": -1.8,
    "complaints": -1.8,
    "expensive": -1.2,
    "shortage": -1.6,
    "stagnant": -1.5,
    "struggle": -1.7,
    "struggling": -1.7,
    "struggled": -1.7,
    "damage": -1.9,
    "damaged": -1.9,
    "adverse": -1.8,
    "cheap": -1.3,
    "cheaper": -0.8,
    "cheaply": -1.3,
    "suicide": -3.2,
    "suicides": -3.2,
    "crime": -2.8,
    "crimes": -2.8,
    "criminal": -2.8,
}

EMOJI_LEXICON: Dict[str, float] = {
    "📈": 1.8,
    "🚀": 2.2,
    "✅": 1.1,
    "👍": 1.6,
    "🔥": 1.6,
    "💪": 1.6,
    "🎉": 1.8,
    "💰": 1.4,
    "📉": -1.8,
    "❌": -1.5,
    "👎": -1.8,
    "💔": -2.0,
    "⚠️": -1.1,
    "🔻": -1.6,
    "🚨": -1.3,
}

NEGATIONS = {
    "not",
    "no",
    "never",
    "none",
    "nobody",
    "nothing",
    "neither",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "without",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "wont",
    "won't",
    "cant",
    "can't",
    "cannot",
    "isnt",
    "isn't",
    "arent",
    "aren't",
    "wasnt",
    "wasn't",
    "werent",
    "weren't",
    "shouldnt",
    "shouldn't",
    "wouldnt",
    "wouldn't",
    "couldnt",
    "couldn't",
}

BOOSTERS: Dict[str, float] = {
    "very": 0.293,
    "extremely": 0.293,
    "highly": 0.293,
    "strongly": 0.293,
    "sharply": 0.293,
    "significantly": 0.293,
    "substantially": 0.293,
    "remarkably": 0.293,
    "hugely": 0.293,
    "massively": 0.293,
    "deeply": 0.293,
    "severely": 0.293,
    "heavily": 0.293,
    "major": 0.2,
    "greatly": 0.293,
    "really": 0.25,
    "so": 0.2,
    "much": 0.2,
    "more": 0.15,
    "slightly": -0.293,
    "marginally": -0.293,
    "somewhat": -0.293,
    "moderately": -0.2,
    "barely": -0.293,
    "less": -0.2,
}

CONTRAST_WORDS = {"but", "however", "yet", "although", "though", "whereas"}

RISK_TERMS_MAP: Dict[str, str] = {
    "cheap": "cheap",
    "cheaper": "cheap",
    "cheaply": "cheap",
    "suicide": "suicide",
    "suicides": "suicide",
    "crime": "crime",
    "crimes": "crime",
    "criminal": "crime",
    "default": "default",
    "defaulted": "default",
    "defaults": "default",
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of", "by", "with",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "shall", "should", "may", "might",
    "must", "can", "could", "this", "that", "these", "those", "it", "its", "they",
    "them", "their", "he", "she", "his", "her", "we", "our", "you", "your", "i",
    "me", "my", "who", "whom", "which", "what", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "into", "over", "after", "before", "about", "between", "through", "during",
    "under", "above", "out", "off", "than", "then", "also", "very", "just", "only",
    "so", "if", "while", "because", "until", "against", "per", "via", "rs", "inr",
}

_OPTIONAL_VADER = None
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore

    _OPTIONAL_VADER = SentimentIntensityAnalyzer()
except Exception:
    _OPTIONAL_VADER = None


def count_words(text: str) -> int:
    if not text:
        return 0
    return len(re.findall(r"\b\w+\b", text))


def _normalize_score(score: float, alpha: float = 15.0) -> float:
    return score / math.sqrt((score * score) + alpha)


_PUBLISHER_SUFFIX_RE = re.compile(
    r"\s*(?:[-|]|&nbsp;)+\s*(?:"
    r"NDTV Profit|BQ Prime|Economic Times|The Economic Times|ET\s+\w+|"
    r"Moneycontrol(?:\.com)?|Business Standard|Livemint|Mint|"
    r"The Financial Express|Financial Express|BusinessLine|Hindu BusinessLine|"
    r"CNBC-TV18|CNBC TV18|Business Today|Zee Business|Times of India"
    r")\s*$",
    re.I,
)


def _strip_publisher_suffix(s: str) -> str:
    prev = None
    cur = (s or "").strip()
    while cur and cur != prev:
        prev = cur
        cur = _PUBLISHER_SUFFIX_RE.sub("", cur).strip()
    return cur


def analyze_sentiment(text: str, title: str = "", native_hint: str = "") -> Dict[str, object]:
    """
    Analyze sentiment of an article, post, or comment.

    Returns dict with:
      - sentiment: 'positive' | 'negative' | 'neutral'
      - sentiment_score: float in [-1.0, 1.0]
      - sentiment_pos: float in [0.0, 1.0]
      - sentiment_neg: float in [0.0, 1.0]
      - sentiment_neu: float in [0.0, 1.0]
      - word_count: int
    """
    body_raw = (text or "").strip()
    head_raw = (title or "").strip()
    wc = count_words(body_raw or head_raw)

    body = _strip_publisher_suffix(body_raw)
    head = _strip_publisher_suffix(head_raw)
    combined = f"{head}. {body}".strip(". ") if head and head.lower() not in body.lower()[: len(head) + 20] else (body or head)
    if not combined:
        return {
            "sentiment": "neutral",
            "sentiment_score": 0.0,
            "sentiment_pos": 0.0,
            "sentiment_neg": 0.0,
            "sentiment_neu": 1.0,
            "word_count": 0,
            "positive_words": "",
            "negative_words": "",
            "neutral_words": "",
            "positive_word_count": 0,
            "negative_word_count": 0,
            "neutral_word_count": 0,
            "risk_tags": "",
        }

    # Tokenize words (keeping apostrophes) and check emojis
    tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", combined.lower())

    pos_sum = 0.0
    neg_sum = 0.0
    neu_count = 0
    sentiments = []
    pos_words = []
    neg_words = []
    neu_words = []
    risk_tags = []
    seen_pos = set()
    seen_neg = set()
    seen_neu = set()
    seen_risk = set()

    after_contrast = False
    for idx, tok in enumerate(tokens):
        rtag = RISK_TERMS_MAP.get(tok)
        if rtag and rtag not in seen_risk:
            seen_risk.add(rtag)
            risk_tags.append(rtag)
        if tok in CONTRAST_WORDS:
            after_contrast = True
            # VADER-like downweight before 'but'/'however'
            sentiments = [s * 0.5 for s in sentiments]
            neu_count += 1
            continue

        val = LEXICON.get(tok)
        if val is None:
            neu_count += 1
            sentiments.append(0.0)
            if len(tok) >= 2 and tok not in STOPWORDS and tok not in NEGATIONS and tok not in BOOSTERS:
                if tok not in seen_neu:
                    seen_neu.add(tok)
                    neu_words.append(tok)
            continue

        # Check up to 3 preceding tokens for boosters and negations
        window = tokens[max(0, idx - 3) : idx]
        scalar = 0.0
        for dist, prev in enumerate(reversed(window), start=1):
            if prev in BOOSTERS:
                damp = 1.0 if dist == 1 else (0.95 if dist == 2 else 0.9)
                scalar += BOOSTERS[prev] * damp
        if val >= 0:
            val += scalar
        else:
            val -= scalar

        neg_match = next((prev for prev in reversed(window) if prev in NEGATIONS), None)
        if neg_match:
            val *= -0.74

        if after_contrast:
            val *= 1.25

        sentiments.append(val)
        label_tok = f"{neg_match} {tok}" if neg_match else tok
        if val > 0:
            if label_tok not in seen_pos:
                seen_pos.add(label_tok)
                pos_words.append(label_tok)
        elif val < 0:
            if label_tok not in seen_neg:
                seen_neg.add(label_tok)
                neg_words.append(label_tok)

    # Add emoji contributions
    for ch in combined:
        if ch in EMOJI_LEXICON:
            sentiments.append(EMOJI_LEXICON[ch])

    # Native hint (e.g., StockTwits Bullish/Bearish badge) adds light prior if present
    hint = (native_hint or "").strip().lower()
    if hint == "bullish":
        sentiments.append(1.5)
    elif hint == "bearish":
        sentiments.append(-1.5)

    for s in sentiments:
        if s > 0:
            pos_sum += s + 1.0
        elif s < 0:
            neg_sum += abs(s) + 1.0

    raw_sum = sum(sentiments)
    lex_compound = _normalize_score(raw_sum)

    # Blend with vaderSentiment if installed in user's environment
    if _OPTIONAL_VADER is not None:
        v = _OPTIONAL_VADER.polarity_scores(combined[:4000])
        compound = 0.55 * lex_compound + 0.45 * v["compound"]
    else:
        compound = lex_compound

    compound = max(-1.0, min(1.0, compound))

    total = pos_sum + neg_sum + neu_count
    if total > 0:
        pos_ratio = pos_sum / total
        neg_ratio = neg_sum / total
        neu_ratio = neu_count / total
    else:
        pos_ratio, neg_ratio, neu_ratio = 0.0, 0.0, 1.0

    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    return {
        "sentiment": label,
        "sentiment_score": round(compound, 4),
        "sentiment_pos": round(pos_ratio, 4),
        "sentiment_neg": round(neg_ratio, 4),
        "sentiment_neu": round(neu_ratio, 4),
        "word_count": wc,
        "positive_words": ", ".join(pos_words),
        "negative_words": ", ".join(neg_words),
        "neutral_words": ", ".join(neu_words[:60]),
        "positive_word_count": len(pos_words),
        "negative_word_count": len(neg_words),
        "neutral_word_count": len(neu_words),
        "risk_tags": ", ".join(risk_tags),
    }
