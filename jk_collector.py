"""
JK Cement sentiment data collector & analyzer (Direct Website & Social Collection).

Collects news articles, social posts, and user comments directly from:
  - Direct Newspaper & Industry Websites (Economic Times, Moneycontrol, Business Standard,
    Mint, Financial Express, Hindu BusinessLine, Times of India, Business Today,
    Outlook Business, Indian Express, News18, Global Cement, etc.)
  - StockTwits (messages + conversation replies)
  - ValuePickr (forum posts + user comments)
  - YouTube (public video search; comments + replies when YOUTUBE_KEY is set)
  - Reddit (PRAW when REDDIT_ID/REDDIT_SECRET set)
  - Twitter / X (posts + replies when X_BEARER is set)
  - Instagram / LinkedIn (when IG_TOKEN+IG_USER_ID / LINKEDIN_TOKEN are set)

Performs sentiment analysis (positive / negative / neutral + word lists),
stores deduplicated records in SQLite (`jk_sentiment.db`), and exports:
  - `jk_sentiment_dashboard.csv`
  - `jk_sentiment_person_authors.csv`
  - `jk_sentiment_raw.csv`
  - `jk_sentiment_summary.csv`

Usage:
    python jk_collector.py                 # Collect direct websites + social, analyze & export (no RSS)
    python jk_collector.py --social-only   # Collect social sources only and export CSVs
    python jk_collector.py --analyze-only  # Offline: re-score sentiment & export CSVs from DB
    python jk_collector.py --purge-rss     # Remove unresolved Google News RSS rows from DB
"""

import argparse
import datetime as dt
import email.utils
import hashlib
import html as html_lib
import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse

import feedparser
import pandas as pd
import requests

from article_extractor import (
    fetch_and_parse_article,
    is_google_news_url,
    is_real_person_name,
    is_valid_direct_article_url,
    resolve_google_news_url,
)
from sentiment_analyzer import analyze_sentiment, count_words


def load_dotenv_local(env_path: str = ".env") -> None:
    """Load key=value pairs from a local .env file into os.environ if not already set."""
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and v and k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass

# ---------- Config ----------
ENTITY_KEYWORDS = {
    "JK Cement (parent)": ["JK Cement", "JKCEMENT", "JK Cement Ltd", "JK Super Cement","JKC"],
    "JK White Cement": ["JK White Cement", "JK Wall Putty"],
    "Toshali Cements": ["Toshali Cements"],
    "Acro Paints": ["Acro Paints", "JK Maxx Paints"],
    "JK Cement Fujairah": ["JK Cement Works Fujairah"],
}

RISK_KEYWORDS = ["cheap", "suicide", "crime", "default"]

NEWS_SITES = {
    "Economic Times": "economictimes.indiatimes.com",
    "Moneycontrol": "moneycontrol.com",
    "Business Standard": "business-standard.com",
    "Mint": "livemint.com",
    "NDTV Profit": "ndtvprofit.com",
    "Financial Express": "financialexpress.com",
    "Hindu BusinessLine": "thehindubusinessline.com",
    "CNBC-TV18": "cnbctv18.com",
    "Business Today": "businesstoday.in",
    "Zee Business": "zeebiz.com",
    "Times of India": "timesofindia.indiatimes.com",
    "Indian Express": "indianexpress.com",
    "The Hindu": "thehindu.com",
    "Hindustan Times": "hindustantimes.com",
    "News18": "news18.com",
    "Forbes India": "forbesindia.com",
    "Fortune India": "fortuneindia.com",
    "Equitymaster": "equitymaster.com",
    "Construction World": "constructionworld.in",
    "Global Cement": "globalcement.com",
    "Deccan Herald": "deccanherald.com",
    "Outlook Business": "outlookbusiness.com",
    "Goodreturns": "goodreturns.in",
    "Upstox": "upstox.com",
    "5paisa": "5paisa.com",
}

PRIMARY_NEWS_SITES = {
    "Economic Times",
    "Moneycontrol",
    "Business Standard",
    "Mint",
    "NDTV Profit",
    "Financial Express",
    "Hindu BusinessLine",
    "CNBC-TV18",
    "Business Today",
    "Zee Business",
    "Times of India",
}

SUBREDDITS = ["IndianStockMarket", "IndiaInvestments", "DalalStreetTalks", "indianstreetbets"]
DB = "jk_sentiment.db"
RAW_CSV = "jk_sentiment_raw.csv"
PERSON_CSV = "jk_sentiment_person_authors.csv"
DASHBOARD_CSV = "jk_sentiment_dashboard.csv"
SUMMARY_CSV = "jk_sentiment_summary.csv"

SOURCE_ALIASES = {
    "the financial express": "Financial Express",
    "cnbctv18": "CNBC-TV18",
    "moneycontrol.com": "Moneycontrol",
    "ndtvprofit": "NDTV Profit",
    "business line": "Hindu BusinessLine",
    "manufacturing.economictimes.indiatimes": "Economic Times",
    "etbrandequity": "ETBrandEquity",
    "etrealty": "ETRealty",
    "indiatimes": "Times of India",
    "investywise": "Investywise",
    "scanx": "ScanX",
    "x (twitter)": "Twitter (X)",
    "twitter": "Twitter (X)",
}


def normalize_source_name(name: Optional[str]) -> str:
    s = (name or "").strip()
    if not s:
        return "Unknown"
    return SOURCE_ALIASES.get(s.lower(), s)


def detect_entity_and_keyword(
    text: str,
    title: str = "",
    default_entity: str = "JK Cement (parent)",
    default_kw: str = "JK Cement",
) -> Tuple[str, str]:
    """Match specific subsidiary/brand keywords first, then parent keywords."""
    hay = f"{title} {text}".lower()
    ordered_entities = [
        "JK White Cement",
        "Toshali Cements",
        "Acro Paints",
        "JK Cement Fujairah",
        "JK Cement (parent)",
    ]
    for ent in ordered_entities:
        for kw in ENTITY_KEYWORDS.get(ent, []):
            if len(kw) <= 3:
                if re.search(rf"\b{re.escape(kw.lower())}\b", hay):
                    return ent, kw
            elif kw.lower() in hay:
                return ent, kw
    return default_entity, default_kw

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36 jk-sentiment-research/2.0"
    )
}

COLUMNS = [
    "id",
    "source_name",
    "username",
    "author_handle",
    "source_type",
    "record_type",
    "parent_id",
    "title",
    "text",
    "word_count",
    "sentiment",
    "sentiment_score",
    "sentiment_pos",
    "sentiment_neg",
    "sentiment_neu",
    "positive_words",
    "negative_words",
    "neutral_words",
    "positive_word_count",
    "negative_word_count",
    "neutral_word_count",
    "risk_tags",
    "url",
    "article_url",
    "published_at",
    "language",
    "matched_keyword",
    "entity",
    "likes",
    "shares",
    "comments_count",
    "collected_at",
]


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat()


def make_id(source_name: str, url: str, key_text: str) -> str:
    return hashlib.sha1(f"{source_name}|{url}|{key_text[:80]}".encode("utf-8", errors="ignore")).hexdigest()


def clean(html: Optional[str]) -> str:
    return clean_csv_text(re.sub(r"<[^>]+>", " ", html or ""))


def clean_csv_text(val: Any) -> str:
    """Decode HTML entities and collapse newlines/tabs so every CSV row stays on a single line."""
    if val is None:
        return ""
    s = str(val)
    if s.lower() in ("nan", "none"):
        return ""
    s = html_lib.unescape(html_lib.unescape(s))
    s = s.replace("\xa0", " ")
    s = re.sub(r"[\r\n\t]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_RELEVANT_PATTERN = re.compile(
    r"j\.?\s*k\.?\s*cement|jk\s*cement|jkcement|jk\s*super|jk\s*white|jk\s*wall|"
    r"jk\s*protomax|jk\s*maxx|jk\s*paint|toshali|acro\s*paint|fujairah|"
    r"singhania|gamebadalde|outkaro|whitemaxx|maxxhaina|jkcementindia|ndtvcreatorsmanch",
    re.I,
)
_NOISE_TITLE_PATTERN = re.compile(
    r"^(?:stock price quotes|cement industry stocks|top companies in india|best cement stocks|"
    r"list of .* stocks|nifty 500|corporate news, company updates|stocks to watch)\b|"
    r"\b(?:mutual fund|hybrid fund|mid cap fund|large and mid cap|multi asset allocation)\b",
    re.I,
)


def is_relevant_to_jk_cement(title: Any, text: Any, url: Any = "") -> bool:
    """Return True if the record is genuinely about JK Cement or its brands/subsidiaries."""
    t_str = clean_csv_text(title)
    b_str = clean_csv_text(text)
    u_str = str(url or "")
    if _NOISE_TITLE_PATTERN.search(t_str):
        return False
    combined = f"{t_str} {b_str} {u_str}"
    if not _RELEVANT_PATTERN.search(combined):
        return False
    # Reject pages solely about peer JK Lakshmi Cement unless JK Cement is also mentioned
    if "jk lakshmi" in combined.lower() and not re.search(r"j\.?\s*k\.?\s*cement(?!\s*lakshmi)|jkcement|acro\s*paint|toshali", combined, re.I):
        return False
    return True


def rec(
    source_name: str,
    source_type: str,
    kw: str,
    entity: str,
    native_hint: str = "",
    **k: Any,
) -> Dict[str, Any]:
    r: Dict[str, Any] = {c: None for c in COLUMNS}
    r["record_type"] = "post"  # article | post | comment | reply
    r.update(
        source_name=source_name,
        source_type=source_type,
        matched_keyword=kw,
        entity=entity,
        collected_at=now(),
        **k,
    )
    title_str = clean_csv_text(r.get("title"))
    text_str = clean_csv_text(r.get("text"))
    r["title"] = title_str or None
    r["text"] = text_str or title_str
    sent = analyze_sentiment(text=r["text"] or "", title=title_str, native_hint=native_hint)
    r.update(sent)
    if not r.get("id"):
        r["id"] = make_id(source_name, r.get("url") or "", title_str + text_str)
    return r


# ---------- Schema & Migration ----------
def ensure_schema(con: sqlite3.Connection) -> None:
    cur = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='posts'")
    exists = cur.fetchone() is not None
    if not exists:
        cols_ddl = ", ".join(c + (" PRIMARY KEY" if c == "id" else "") for c in COLUMNS)
        con.execute(f"CREATE TABLE posts ({cols_ddl})")
        con.commit()
        return

    existing_cols = [row[1] for row in con.execute("PRAGMA table_info(posts)").fetchall()]
    if "source_name" in existing_cols and "sentiment" in existing_cols:
        # Add any newly introduced columns safely
        for col in COLUMNS:
            if col not in existing_cols:
                con.execute(f"ALTER TABLE posts ADD COLUMN {col}")
        con.commit()
        return

    # Migrate legacy schema (source -> source_name, author -> username, comments -> comments_count)
    old_df = pd.read_sql("SELECT * FROM posts", con)
    migrated_rows: List[Dict[str, Any]] = []
    for _, row in old_df.iterrows():
        src = row.get("source") or row.get("source_name")
        stype = row.get("source_type")
        rtype = row.get("record_type") or "post"
        if stype == "news" and rtype == "post":
            rtype = "article"

        old_author = row.get("author")
        handle = row.get("author_handle")
        if stype == "news" and not handle and old_author:
            handle = old_author

        title_str = row.get("title") or ""
        text_str = row.get("text") or ""
        sent = analyze_sentiment(text=text_str, title=title_str)

        new_r: Dict[str, Any] = {c: None for c in COLUMNS}
        new_r.update(
            id=row.get("id"),
            source_name=src,
            username=old_author,
            author_handle=handle,
            source_type=stype,
            record_type=rtype,
            parent_id=row.get("parent_id"),
            title=row.get("title"),
            text=row.get("text"),
            word_count=sent["word_count"],
            sentiment=sent["sentiment"],
            sentiment_score=sent["sentiment_score"],
            sentiment_pos=sent["sentiment_pos"],
            sentiment_neg=sent["sentiment_neg"],
            sentiment_neu=sent["sentiment_neu"],
            url=row.get("url"),
            article_url=row.get("article_url") if "article_url" in old_df.columns else None,
            published_at=row.get("published_at"),
            language=row.get("language"),
            matched_keyword=row.get("matched_keyword"),
            entity=row.get("entity"),
            likes=row.get("likes"),
            shares=row.get("shares"),
            comments_count=row.get("comments") if "comments" in old_df.columns else row.get("comments_count"),
            collected_at=row.get("collected_at"),
        )
        migrated_rows.append(new_r)

    con.execute("ALTER TABLE posts RENAME TO posts_legacy_backup")
    cols_ddl = ", ".join(c + (" PRIMARY KEY" if c == "id" else "") for c in COLUMNS)
    con.execute(f"CREATE TABLE posts ({cols_ddl})")
    if migrated_rows:
        con.executemany(
            f"INSERT OR IGNORE INTO posts ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})",
            [[r[c] for c in COLUMNS] for r in migrated_rows],
        )
    con.execute("DROP TABLE posts_legacy_backup")
    con.commit()


def get_existing_urls(con: sqlite3.Connection) -> set:
    ensure_schema(con)
    rows = con.execute("SELECT url, article_url FROM posts").fetchall()
    urls = set()
    for u, au in rows:
        if u:
            urls.add(u)
        if au:
            urls.add(au)
    return urls


# ---------- Article Enrichment ----------
def _enrich_single_record(row_dict: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Fetch full article text and real person author name for a single news record."""
    source_name = normalize_source_name(row_dict.get("source_name"))
    url = row_dict.get("article_url") or row_dict.get("url") or ""
    title_str = row_dict.get("title") or ""
    fallback_text = row_dict.get("text") or title_str

    parsed = fetch_and_parse_article(
        url=url,
        source_name=source_name,
        fallback_title=title_str,
        fallback_text=fallback_text,
    )

    updated = dict(row_dict)
    updated["source_name"] = source_name
    updated["article_url"] = parsed["article_url"]

    extracted_author = parsed.get("author")
    existing_user = row_dict.get("username")
    if extracted_author and is_real_person_name(extracted_author, source_name):
        updated["username"] = extracted_author
    elif existing_user and is_real_person_name(existing_user, source_name):
        updated["username"] = existing_user
    else:
        # Never store a company/outlet/bureau name as username
        if existing_user and not updated.get("author_handle"):
            updated["author_handle"] = existing_user
        updated["username"] = None

    if parsed.get("text"):
        updated["text"] = parsed["text"]
    if parsed.get("published_at") and not updated.get("published_at"):
        updated["published_at"] = parsed["published_at"]

    sent = analyze_sentiment(text=updated.get("text") or "", title=title_str)
    updated.update(sent)

    comment_records: List[Dict[str, Any]] = []
    for idx, c in enumerate(parsed.get("page_comments") or []):
        comment_records.append(
            rec(
                source_name=source_name,
                source_type="news",
                kw=row_dict.get("matched_keyword") or "",
                entity=row_dict.get("entity") or "",
                record_type="comment",
                parent_id=row_dict["id"],
                url=f"{parsed['article_url']}#comment-{idx + 1}",
                article_url=parsed["article_url"],
                published_at=c.get("published_at") or updated.get("published_at"),
                username=c.get("username") or "anonymous",
                title=title_str,
                text=c.get("text") or "",
                language=row_dict.get("language") or "en",
            )
        )

    return updated, comment_records


def enrich_news_records(
    records: List[Dict[str, Any]], max_workers: int = 2, limit: Optional[int] = None
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Resolve URLs and extract real authors + article words concurrently."""
    targets = records[:limit] if limit else records
    if not targets:
        return [], []

    enriched: List[Dict[str, Any]] = []
    extracted_comments: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_enrich_single_record, r): r for r in targets}
        done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                upd, comms = fut.result()
                enriched.append(upd)
                extracted_comments.extend(comms)
            except Exception:
                enriched.append(futures[fut])
            if done % 25 == 0 or done == len(targets):
                print(f"[enrich] processed {done}/{len(targets)} articles")

    return enriched, extracted_comments


def enrich_existing_db(limit: Optional[int] = None) -> int:
    """Enrich news rows already stored in SQLite that still lack article body or real author."""
    con = sqlite3.connect(DB)
    ensure_schema(con)
    df = pd.read_sql(
        """
        SELECT * FROM posts
        WHERE source_type = 'news'
          AND record_type = 'article'
          AND (
              article_url IS NULL
              OR article_url LIKE '%news.google.com%'
              OR COALESCE(word_count, 0) < 40
          )
        ORDER BY
          CASE
            WHEN article_url IS NOT NULL AND article_url NOT LIKE '%news.google.com%' AND COALESCE(word_count, 0) < 40 THEN 0
            WHEN article_url IS NULL OR article_url LIKE '%news.google.com%' THEN 1
            ELSE 2
          END
        """,
        con,
    )
    con.close()

    if df.empty:
        print("[enrich] All existing news articles are already enriched.")
        return 0

    # Round-robin by source_name within each priority tier so every outlet gets enriched evenly
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for r in df.to_dict(orient="records"):
        buckets.setdefault(r.get("source_name") or "", []).append(r)
    rows = []
    while buckets:
        for key in list(buckets.keys()):
            rows.append(buckets[key].pop(0))
            if not buckets[key]:
                del buckets[key]
    print(f"[enrich] Found {len(rows)} un-enriched news articles in {DB}...")
    # Resolve Google News links politely one-by-one first to avoid 429 rate-limits
    gnews_sess = requests.Session()
    gnews_blocked = False
    resolved_rows: List[Dict[str, Any]] = []
    for r in rows[:limit] if limit else rows:
        item = dict(r)
        cur_url = item.get("article_url") or item.get("url") or ""
        if is_google_news_url(cur_url) and not gnews_blocked:
            dec = resolve_google_news_url(cur_url, session=gnews_sess, timeout=12)
            if dec != cur_url and is_valid_direct_article_url(dec):
                item["article_url"] = dec
            elif "google.com/sorry" in (dec or "").lower():
                gnews_blocked = True
                print("[enrich] Google News rate-limit hit; continuing with direct URLs only.")
            time.sleep(0.5)
        resolved_rows.append(item)

    enriched, page_comments = enrich_news_records(resolved_rows, max_workers=4, limit=None)

    con = sqlite3.connect(DB)
    ensure_schema(con)
    update_cols = [
        "username",
        "text",
        "word_count",
        "sentiment",
        "sentiment_score",
        "sentiment_pos",
        "sentiment_neg",
        "sentiment_neu",
        "positive_words",
        "negative_words",
        "neutral_words",
        "positive_word_count",
        "negative_word_count",
        "neutral_word_count",
        "risk_tags",
        "article_url",
        "published_at",
    ]
    sql = f"UPDATE posts SET {', '.join(f'{c} = ?' for c in update_cols)} WHERE id = ?"
    con.executemany(sql, [[r[c] for c in update_cols] + [r["id"]] for r in enriched])
    con.commit()
    con.close()

    new_comments = save(page_comments) if page_comments else 0
    print(f"[enrich] Updated {len(enriched)} articles, added {new_comments} on-page comments.")
    return len(enriched)


# ---------- Collectors ----------
def collect_direct_websites(known_urls: Optional[set] = None, limit: Optional[int] = 120) -> List[Dict[str, Any]]:
    """
    Crawl direct newspaper topic/tag pages on their own websites (no Google News redirect)
    and extract full article bodies + real author names.
    """
    from bs4 import BeautifulSoup

    known = known_urls or set()
    direct_pages = [
        ("Economic Times", "economictimes.indiatimes.com", "https://economictimes.indiatimes.com/topic/jk-cement", "JK Cement (parent)", "JK Cement"),
        ("Economic Times", "economictimes.indiatimes.com", "https://economictimes.indiatimes.com/topic/jk-cement/news", "JK Cement (parent)", "JK Cement"),
        ("Economic Times", "economictimes.indiatimes.com", "https://economictimes.indiatimes.com/topic/jk-white-cement", "JK White Cement", "JK White Cement"),
        ("Economic Times", "economictimes.indiatimes.com", "https://economictimes.indiatimes.com/topic/acro-paints", "Acro Paints", "Acro Paints"),
        ("Economic Times", "economictimes.indiatimes.com", "https://economictimes.indiatimes.com/topic/jk-super-cement", "JK Cement (parent)", "JK Super Cement"),
        ("Moneycontrol", "moneycontrol.com", "https://www.moneycontrol.com/news/tags/jk-cement.html", "JK Cement (parent)", "JK Cement"),
        ("Moneycontrol", "moneycontrol.com", "https://www.moneycontrol.com/news/tags/jk-cement/page-2/", "JK Cement (parent)", "JK Cement"),
        ("Moneycontrol", "moneycontrol.com", "https://www.moneycontrol.com/news/tags/jk-white-cement.html", "JK White Cement", "JK White Cement"),
        ("Moneycontrol", "moneycontrol.com", "https://www.moneycontrol.com/news/tags/acro-paints.html", "Acro Paints", "Acro Paints"),
        ("Business Standard", "business-standard.com", "https://www.business-standard.com/topic/jk-cement", "JK Cement (parent)", "JK Cement"),
        ("Business Standard", "business-standard.com", "https://www.business-standard.com/topic/jk-cement/page-2", "JK Cement (parent)", "JK Cement"),
        ("Business Standard", "business-standard.com", "https://www.business-standard.com/topic/jk-white-cement", "JK White Cement", "JK White Cement"),
        ("Mint", "livemint.com", "https://www.livemint.com/topic/jk-cement", "JK Cement (parent)", "JK Cement"),
        ("Mint", "livemint.com", "https://www.livemint.com/topic/jk-cement/page-2", "JK Cement (parent)", "JK Cement"),
        ("Mint", "livemint.com", "https://www.livemint.com/topic/jk-white-cement", "JK White Cement", "JK White Cement"),
        ("Financial Express", "financialexpress.com", "https://www.financialexpress.com/about/jk-cement/", "JK Cement (parent)", "JK Cement"),
        ("Financial Express", "financialexpress.com", "https://www.financialexpress.com/about/jk-cement/page/2/", "JK Cement (parent)", "JK Cement"),
        ("Hindu BusinessLine", "thehindubusinessline.com", "https://www.thehindubusinessline.com/topic/jk-cement/", "JK Cement (parent)", "JK Cement"),
        ("Times of India", "timesofindia.indiatimes.com", "https://timesofindia.indiatimes.com/topic/jk-cement", "JK Cement (parent)", "JK Cement"),
        ("Times of India", "timesofindia.indiatimes.com", "https://timesofindia.indiatimes.com/topic/jk-cement/2", "JK Cement (parent)", "JK Cement"),
        ("Times of India", "timesofindia.indiatimes.com", "https://timesofindia.indiatimes.com/topic/jk-white-cement", "JK White Cement", "JK White Cement"),
        ("Business Today", "businesstoday.in", "https://www.businesstoday.in/topic/jk-cement", "JK Cement (parent)", "JK Cement"),
        ("News18", "news18.com", "https://www.news18.com/news/tag/jk-cement/", "JK Cement (parent)", "JK Cement"),
        ("Outlook Business", "outlookbusiness.com", "https://www.outlookbusiness.com/search?q=JK+Cement", "JK Cement (parent)", "JK Cement"),
        ("Indian Express", "indianexpress.com", "https://indianexpress.com/about/jk-cement/", "JK Cement (parent)", "JK Cement"),
        ("Global Cement", "globalcement.com", "https://www.globalcement.com/news/tags/gcw787", "JK Cement (parent)", "JK Cement"),
    ]
    for ent, kws in ENTITY_KEYWORDS.items():
        for rk in RISK_KEYWORDS:
            direct_pages.append(
                (
                    "Outlook Business",
                    "outlookbusiness.com",
                    f"https://www.outlookbusiness.com/search?q={quote_plus(f'{kws[0]} {rk}')}",
                    ent,
                    f"{kws[0]} {rk}",
                )
            )

    exclude_parts = (
        "/topic/",
        "/topics/",
        "/tag/",
        "/tags/",
        "/about/",
        "/author/",
        "/authors/",
        "/stockiq/",
        "/market-stats/",
        "/share-price",
        "/stocks/",
        "/company-factsheet/",
        "whatsapp://",
        "facebook.com/",
        "twitter.com/",
        "linkedin.com/",
    )
    article_markers = (
        "/news/",
        "/companies/",
        "/markets/",
        "/market/",
        "/business/",
        "/industry/",
        "/corporate/",
        "/story/",
        "/articleshow/",
        ".ece",
        ".html",
    )

    staged: List[Dict[str, Any]] = []
    seen = set()
    sess = requests.Session()
    for src_name, domain, page_url, entity, kw in direct_pages:
        try:
            resp = sess.get(page_url, headers=HEADERS, timeout=15)
            if not resp.ok:
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = urljoin(page_url, a["href"].strip()).split("#")[0]
                if not is_valid_direct_article_url(href):
                    continue
                low = href.lower()
                if domain not in urlparse(low).netloc:
                    continue
                if any(ex in low for ex in exclude_parts):
                    continue
                if not any(mk in low for mk in article_markers):
                    continue
                anchor_txt = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
                if not (
                    "jk-cement" in low
                    or "j-k-cement" in low
                    or "jkcement" in low
                    or "jk-white" in low
                    or "jk cement" in anchor_txt.lower()
                    or "j.k. cement" in anchor_txt.lower()
                    or "jk white" in anchor_txt.lower()
                ):
                    continue
                if href in known or href in seen:
                    continue
                seen.add(href)
                staged.append(
                    rec(
                        source_name=src_name,
                        source_type="news",
                        kw=kw,
                        entity=entity,
                        record_type="article",
                        url=href,
                        article_url=href,
                        username=None,
                        author_handle=src_name,
                        title=anchor_txt or kw,
                        text=anchor_txt or kw,
                        language="en",
                    )
                )
        except Exception:
            continue

    if not staged:
        return []
    print(f"[direct_web] Found {len(staged)} direct website articles; extracting authors & full text...")
    enriched, page_comments = enrich_news_records(staged, max_workers=4, limit=limit)
    return enriched + page_comments


def collect_news(known_urls: Optional[set] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    known = known_urls or set()
    staged: List[Dict[str, Any]] = []
    seen_rss_urls = set()

    for entity, kws in ENTITY_KEYWORDS.items():
        for kw_idx, kw in enumerate(kws):
            for name, domain in NEWS_SITES.items():
                if name not in PRIMARY_NEWS_SITES and kw_idx > 0:
                    continue
                q = quote_plus(f'"{kw}" site:{domain}')
                rss_url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
                try:
                    feed = feedparser.parse(rss_url)
                except Exception:
                    continue
                for e in feed.entries:
                    link = getattr(e, "link", "")
                    if not link or link in known or link in seen_rss_urls:
                        continue
                    seen_rss_urls.add(link)
                    section_source = e.get("source", {}).get("title", name)
                    staged.append(
                        rec(
                            source_name=normalize_source_name(name),
                            source_type="news",
                            kw=kw,
                            entity=entity,
                            record_type="article",
                            url=link,
                            published_at=e.get("published"),
                            username=None,
                            author_handle=section_source,
                            title=e.title,
                            text=clean(e.get("summary")),
                            language="en",
                        )
                    )
                time.sleep(0.25)

    if not staged:
        return []

    print(f"[news] Found {len(staged)} new RSS articles; resolving URLs, authors & full text...")
    enriched, page_comments = enrich_news_records(staged, limit=limit)
    return enriched + page_comments


def _collect_reddit_praw() -> List[Dict[str, Any]]:
    import praw  # type: ignore

    r = praw.Reddit(
        client_id=os.environ["REDDIT_ID"],
        client_secret=os.environ["REDDIT_SECRET"],
        user_agent="jk-sentiment-collector/2.0",
    )
    out: List[Dict[str, Any]] = []
    for entity, kws in ENTITY_KEYWORDS.items():
        for kw in kws:
            for sub in SUBREDDITS:
                for p in r.subreddit(sub).search(f'"{kw}"', sort="new", time_filter="year", limit=100):
                    pa = p.author.name if p.author else "[deleted]"
                    out.append(
                        rec(
                            source_name="Reddit",
                            source_type="social",
                            kw=kw,
                            entity=entity,
                            record_type="post",
                            parent_id=None,
                            url="https://reddit.com" + p.permalink,
                            published_at=dt.datetime.fromtimestamp(p.created_utc, dt.timezone.utc)
                            .replace(tzinfo=None)
                            .isoformat(),
                            username=pa,
                            author_handle=f"u/{pa}",
                            title=p.title,
                            text=p.selftext or p.title,
                            language="en",
                            likes=p.score,
                            comments_count=p.num_comments,
                        )
                    )
                    if p.num_comments:
                        p.comments.replace_more(limit=0)
                        for c in p.comments.list()[:300]:
                            ca = c.author.name if c.author else "[deleted]"
                            out.append(
                                rec(
                                    source_name="Reddit",
                                    source_type="social",
                                    kw=kw,
                                    entity=entity,
                                    record_type="comment",
                                    parent_id=p.id,
                                    url="https://reddit.com" + c.permalink,
                                    published_at=dt.datetime.fromtimestamp(c.created_utc, dt.timezone.utc)
                                    .replace(tzinfo=None)
                                    .isoformat(),
                                    username=ca,
                                    author_handle=f"u/{ca}",
                                    title=p.title,
                                    text=c.body,
                                    language="en",
                                    likes=c.score,
                                )
                            )
    return out


def _walk_reddit_comment_tree(
    children: List[Dict[str, Any]],
    kw: str,
    entity: str,
    post_title: str,
    parent_id: str,
    out: List[Dict[str, Any]],
    depth: int = 0,
) -> None:
    for item in children:
        if item.get("kind") != "t1":
            continue
        d = item.get("data", {})
        body = (d.get("body") or "").strip()
        if not body or body in ("[deleted]", "[removed]"):
            continue
        author = d.get("author") or "[deleted]"
        permalink = d.get("permalink") or ""
        created_utc = d.get("created_utc") or 0
        out.append(
            rec(
                source_name="Reddit",
                source_type="social",
                kw=kw,
                entity=entity,
                record_type="reply" if depth > 0 else "comment",
                parent_id=parent_id,
                url=f"https://www.reddit.com{permalink}" if permalink else "",
                published_at=dt.datetime.fromtimestamp(created_utc, dt.timezone.utc)
                .replace(tzinfo=None)
                .isoformat()
                if created_utc
                else None,
                username=author,
                author_handle=f"u/{author}",
                title=post_title,
                text=body,
                language="en",
                likes=d.get("score"),
            )
        )
        replies = d.get("replies")
        if isinstance(replies, dict):
            sub_children = replies.get("data", {}).get("children", [])
            _walk_reddit_comment_tree(
                sub_children, kw, entity, post_title, d.get("id") or parent_id, out, depth + 1
            )


def _safe_to_csv(df: pd.DataFrame, path: str) -> str:
    """Write CSV safely even if Windows/Excel briefly locks the target file."""
    for attempt in range(3):
        try:
            df.to_csv(path, index=False, encoding="utf-8-sig")
            return path
        except PermissionError:
            if attempt < 2:
                time.sleep(0.6)
    base, ext = os.path.splitext(path)
    fallback = f"{base}_updated{ext}"
    df.to_csv(fallback, index=False, encoding="utf-8-sig")
    print(f"[export] Warning: {path} was locked; wrote to {fallback} instead.")
    return fallback


def _collect_reddit_public_json() -> List[Dict[str, Any]]:
    """Fetch Reddit posts and comments via public JSON/RSS endpoints (no API key required)."""
    sess = requests.Session()
    sess.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/html, application/xml;q=0.9, */*;q=0.8",
        }
    )
    out: List[Dict[str, Any]] = []
    seen_post_ids = set()

    search_targets: List[Tuple[str, str, Optional[str]]] = []
    for entity, kws in ENTITY_KEYWORDS.items():
        for kw in kws[:2]:
            for sub in SUBREDDITS:
                search_targets.append((entity, kw, sub))
        # Also global Reddit search for primary keyword
        search_targets.append((entity, kws[0], None))

    blocked_json = False
    rss_failures = 0
    for entity, kw, sub in search_targets:
        if sub:
            url = f"https://old.reddit.com/r/{sub}/search.json"
            rss_url = f"https://old.reddit.com/r/{sub}/search.rss"
            params = {"q": f'"{kw}"', "restrict_sr": "1", "sort": "new", "t": "year", "limit": 25}
        else:
            url = "https://old.reddit.com/search.json"
            rss_url = "https://old.reddit.com/search.rss"
            params = {"q": f'"{kw}"', "sort": "new", "t": "year", "limit": 25}

        children = []
        if not blocked_json:
            try:
                resp = sess.get(url, params=params, timeout=15)
                if resp.status_code in (403, 429):
                    blocked_json = True
                elif resp.ok:
                    children = resp.json().get("data", {}).get("children", [])
            except Exception:
                pass

        if blocked_json and not children:
            # RSS fallback for Reddit posts
            try:
                r_rss = sess.get(rss_url, params=params, timeout=15)
                if r_rss.status_code in (403, 404, 429):
                    rss_failures += 1
                    if rss_failures >= 2:
                        print("[reddit] public endpoints blocked/rate-limited; set REDDIT_ID & REDDIT_SECRET for full access.")
                        break
                elif r_rss.ok:
                    rss_failures = 0
                    feed = feedparser.parse(r_rss.text)
                    for e in feed.entries:
                        link = getattr(e, "link", "")
                        if not link or link in seen_post_ids:
                            continue
                        seen_post_ids.add(link)
                        author = getattr(e, "author", "") or "unknown"
                        author_clean = author.replace("/u/", "").strip()
                        title_str = getattr(e, "title", "")
                        body_str = clean(getattr(e, "summary", "")) or title_str
                        out.append(
                            rec(
                                source_name="Reddit",
                                source_type="social",
                                kw=kw,
                                entity=entity,
                                record_type="post",
                                parent_id=None,
                                url=link,
                                published_at=getattr(e, "published", None) or getattr(e, "updated", None),
                                username=author_clean,
                                author_handle=author if author.startswith("/u/") else f"u/{author_clean}",
                                title=title_str,
                                text=body_str,
                                language="en",
                            )
                        )
            except Exception:
                rss_failures += 1
                if rss_failures >= 2:
                    break
            time.sleep(0.5)
            continue

        for item in children:
            d = item.get("data", {})
            pid = d.get("id")
            if not pid or pid in seen_post_ids:
                continue
            seen_post_ids.add(pid)
            author = d.get("author") or "[deleted]"
            permalink = d.get("permalink") or ""
            created_utc = d.get("created_utc") or 0
            title_str = d.get("title") or ""
            body_str = (d.get("selftext") or "").strip() or title_str
            num_comments = d.get("num_comments") or 0

            out.append(
                rec(
                    source_name="Reddit",
                    source_type="social",
                    kw=kw,
                    entity=entity,
                    record_type="post",
                    parent_id=None,
                    url=f"https://www.reddit.com{permalink}",
                    published_at=dt.datetime.fromtimestamp(created_utc, dt.timezone.utc)
                    .replace(tzinfo=None)
                    .isoformat()
                    if created_utc
                    else None,
                    username=author,
                    author_handle=f"u/{author}",
                    title=title_str,
                    text=body_str,
                    language="en",
                    likes=d.get("score"),
                    comments_count=num_comments,
                )
            )

            if num_comments > 0 and permalink:
                try:
                    c_resp = sess.get(
                        f"https://www.reddit.com{permalink}.json",
                        params={"limit": 200},
                        timeout=15,
                    )
                    if c_resp.ok:
                        c_data = c_resp.json()
                        if isinstance(c_data, list) and len(c_data) > 1:
                            c_children = c_data[1].get("data", {}).get("children", [])
                            _walk_reddit_comment_tree(c_children, kw, entity, title_str, pid, out)
                    time.sleep(0.8)
                except Exception:
                    pass
        time.sleep(1.0)
    return out


def collect_reddit() -> List[Dict[str, Any]]:
    if os.environ.get("REDDIT_ID") and os.environ.get("REDDIT_SECRET"):
        return _collect_reddit_praw()
    print("[reddit] REDDIT_ID not set; using public Reddit JSON fallback for posts & comments...")
    return _collect_reddit_public_json()


def _parse_youtube_initial_data(html: str, kw: str, entity: str) -> List[Dict[str, Any]]:
    """Extract YouTube video posts and creator names from public ytInitialData HTML."""
    m = re.search(r"var ytInitialData = (\{.*?\});</script>", html or "")
    if not m:
        return []
    try:
        data = json.loads(m.group(1))
    except Exception:
        return []

    out: List[Dict[str, Any]] = []
    seen_vids = set()
    stack: List[Any] = [data]
    while stack:
        cur = stack.pop(0)
        if isinstance(cur, dict):
            if "videoRenderer" in cur:
                v = cur["videoRenderer"]
                vid = v.get("videoId")
                if not vid or vid in seen_vids:
                    continue
                seen_vids.add(vid)
                title = "".join(t.get("text", "") for t in v.get("title", {}).get("runs", []))
                owner = "".join(t.get("text", "") for t in v.get("ownerText", {}).get("runs", []))
                chan_url = ""
                for r in v.get("ownerText", {}).get("runs", []):
                    ep = r.get("navigationEndpoint", {}).get("commandMetadata", {}).get("webCommandMetadata", {})
                    if ep.get("url"):
                        chan_url = ep["url"]
                        break
                snip = "".join(
                    t.get("text", "")
                    for s in v.get("detailedMetadataSnippets", [])
                    for t in s.get("snippetText", {}).get("runs", [])
                )
                pub = (v.get("publishedTimeText") or {}).get("simpleText")
                body = f"{title}. {snip}".strip(". ") if snip else title
                out.append(
                    rec(
                        source_name="YouTube",
                        source_type="social",
                        kw=kw,
                        entity=entity,
                        record_type="post",
                        parent_id=None,
                        url=f"https://www.youtube.com/watch?v={vid}",
                        published_at=pub,
                        username=owner or None,
                        author_handle=chan_url or owner or None,
                        title=title,
                        text=body,
                        language="en",
                    )
                )
            else:
                stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return out


def _collect_youtube_public() -> List[Dict[str, Any]]:
    """Collect YouTube video posts & channel creators from public search when YOUTUBE_KEY is not set."""
    sess = requests.Session()
    sess.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-IN,en;q=0.9",
        }
    )
    out: List[Dict[str, Any]] = []
    seen_urls = set()
    queries: List[Tuple[str, str, str]] = []
    for entity, kws in ENTITY_KEYWORDS.items():
        for kw in kws[:2]:
            queries.append((entity, kw, f'"{kw}"'))
        for rk in RISK_KEYWORDS:
            queries.append((entity, f"{kws[0]} {rk}", f'"{kws[0]}" {rk}'))
    for extra_ent, extra_kw, extra_q in [
        ("JK Cement (parent)", "JK Cement stock", '"JK Cement" stock'),
        ("JK Cement (parent)", "JK Cement results", '"JK Cement" results'),
        ("JK Cement (parent)", "JK Cement plant", '"JK Cement" plant'),
        ("JK White Cement", "JK White Cement putty", '"JK White Cement" putty'),
        ("Acro Paints", "Acro Paints JK", '"Acro Paints"'),
    ]:
        queries.append((extra_ent, extra_kw, extra_q))

    for entity, kw, search_q in queries:
        try:
            r = sess.get(
                "https://www.youtube.com/results",
                params={"search_query": search_q},
                timeout=15,
            )
            if not r.ok:
                continue
            for item in _parse_youtube_initial_data(r.text, kw, entity):
                if item["url"] not in seen_urls and is_relevant_to_jk_cement(item.get("title"), item.get("text"), item.get("url")):
                    seen_urls.add(item["url"])
                    out.append(item)
            time.sleep(0.5)
        except Exception:
            continue
    return out


def collect_youtube() -> List[Dict[str, Any]]:
    key = os.environ.get("YOUTUBE_KEY")
    if not key:
        print("[youtube] YOUTUBE_KEY not set; using public YouTube search (set YOUTUBE_KEY for comments/replies)...")
        return _collect_youtube_public()

    out: List[Dict[str, Any]] = []
    yt_queries: List[Tuple[str, str]] = []
    for entity, kws in ENTITY_KEYWORDS.items():
        for kw in kws[:2]:
            yt_queries.append((entity, kw))
        for rk in RISK_KEYWORDS:
            yt_queries.append((entity, f"{kws[0]} {rk}"))

    for entity, kw in yt_queries:
        s = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params=dict(
                part="snippet",
                q=kw,
                type="video",
                maxResults=10,
                key=key,
                regionCode="IN",
                order="date",
            ),
            timeout=20,
        ).json()
        for item in s.get("items", []):
            vid = item["id"]["videoId"]
            vsn = item["snippet"]
            out.append(
                rec(
                    source_name="YouTube",
                    source_type="social",
                    kw=kw,
                    entity=entity,
                    record_type="post",
                    parent_id=None,
                    url=f"https://youtube.com/watch?v={vid}",
                    published_at=vsn.get("publishedAt"),
                    username=vsn.get("channelTitle"),
                    author_handle=vsn.get("channelId"),
                    title=vsn.get("title"),
                    text=vsn.get("description") or vsn.get("title"),
                )
            )
            c = requests.get(
                "https://www.googleapis.com/youtube/v3/commentThreads",
                params=dict(part="snippet,replies", videoId=vid, maxResults=100, key=key),
                timeout=20,
            ).json()
            for t in c.get("items", []):
                sn = t["snippet"]["topLevelComment"]["snippet"]
                out.append(
                    rec(
                        source_name="YouTube",
                        source_type="social",
                        kw=kw,
                        entity=entity,
                        record_type="comment",
                        parent_id=vid,
                        url=f"https://youtube.com/watch?v={vid}&lc={t['id']}",
                        published_at=sn["publishedAt"],
                        username=sn["authorDisplayName"],
                        author_handle=sn.get("authorChannelUrl"),
                        title=vsn.get("title"),
                        text=sn["textOriginal"],
                        likes=sn["likeCount"],
                        comments_count=t["snippet"]["totalReplyCount"],
                    )
                )
                for rp in t.get("replies", {}).get("comments", []):
                    rs = rp["snippet"]
                    out.append(
                        rec(
                            source_name="YouTube",
                            source_type="social",
                            kw=kw,
                            entity=entity,
                            record_type="reply",
                            parent_id=t["id"],
                            url=f"https://youtube.com/watch?v={vid}&lc={rp['id']}",
                            published_at=rs["publishedAt"],
                            username=rs["authorDisplayName"],
                            author_handle=rs.get("authorChannelUrl"),
                            title=vsn.get("title"),
                            text=rs["textOriginal"],
                            likes=rs["likeCount"],
                        )
                    )
    return out


def collect_x() -> List[Dict[str, Any]]:
    """Collect tweets & replies via official X (Twitter) API v2 recent search."""
    bearer = os.environ["X_BEARER"]
    out: List[Dict[str, Any]] = []
    seen_ids = set()
    x_queries: List[Tuple[str, str, str]] = []
    risk_or = " OR ".join(RISK_KEYWORDS)
    for entity, kws in ENTITY_KEYWORDS.items():
        for kw in kws[:2]:
            x_queries.append((entity, kw, f'"{kw}" -is:retweet'))
        x_queries.append((entity, f"{kws[0]} risk", f'"{kws[0]}" ({risk_or}) -is:retweet'))

    for entity, kw, x_query in x_queries:
        next_token: Optional[str] = None
        for _page in range(3):
            params = dict(
                query=x_query,
                max_results=100,
                **{
                    "tweet.fields": "created_at,public_metrics,lang,author_id,referenced_tweets,conversation_id",
                    "expansions": "author_id",
                    "user.fields": "username,name",
                },
            )
            if next_token:
                params["next_token"] = next_token
            resp = requests.get(
                "https://api.twitter.com/2/tweets/search/recent",
                headers={"Authorization": f"Bearer {bearer}"},
                params=params,
                timeout=20,
            )
            if not resp.ok:
                print(f"[twitter] API status {resp.status_code}: {resp.text[:160]}")
                break
            r = resp.json()
            users = {u["id"]: u for u in r.get("includes", {}).get("users", [])}
            for t in r.get("data", []):
                tid = t.get("id")
                if not tid or tid in seen_ids:
                    continue
                seen_ids.add(tid)
                u = users.get(t["author_id"], {})
                m = t.get("public_metrics", {})
                ref_reply = next((x.get("id") for x in t.get("referenced_tweets", []) if x.get("type") == "replied_to"), None)
                uname = u.get("username") or "i"
                out.append(
                    rec(
                        source_name="Twitter (X)",
                        source_type="social",
                        kw=kw,
                        entity=entity,
                        record_type="reply" if ref_reply else "post",
                        parent_id=ref_reply or t.get("conversation_id"),
                        url=f"https://x.com/{uname}/status/{tid}",
                        published_at=t.get("created_at"),
                        username=u.get("name") or uname,
                        author_handle=f"@{uname}" if uname != "i" else None,
                        text=t.get("text") or "",
                        language=t.get("lang"),
                        likes=m.get("like_count", 0),
                        shares=m.get("retweet_count", 0),
                        comments_count=m.get("reply_count", 0),
                    )
                )
            next_token = r.get("meta", {}).get("next_token")
            if not next_token:
                break
    return out


def _tweets_from_apify_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert Apify Tweet Scraper JSON/CSV items into normalized Twitter (X) records."""
    out: List[Dict[str, Any]] = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        text_val = str(
            item.get("fullText")
            or item.get("text")
            or item.get("full_text")
            or item.get("content")
            or item.get("tweet")
            or ""
        ).strip()
        if not text_val:
            continue

        author_obj = item.get("author") if isinstance(item.get("author"), dict) else {}
        uname = str(
            author_obj.get("name")
            or item.get("author/name")
            or item.get("username")
            or item.get("name")
            or ""
        ).strip()
        handle_raw = str(
            author_obj.get("userName")
            or author_obj.get("screen_name")
            or item.get("author/userName")
            or item.get("author_handle")
            or item.get("screen_name")
            or item.get("handle")
            or ""
        ).strip()
        handle = f"@{handle_raw.lstrip('@')}" if handle_raw else None
        if not uname and handle_raw:
            uname = handle_raw.lstrip("@")

        tid = str(item.get("id") or item.get("tweet_id") or "").strip()
        tweet_url = str(
            item.get("url")
            or item.get("twitterUrl")
            or item.get("tweet_url")
            or item.get("link")
            or ""
        ).strip()
        if not tweet_url and tid:
            clean_h = handle_raw.lstrip("@") if handle_raw else "i"
            tweet_url = f"https://x.com/{clean_h}/status/{tid}"
        if not tweet_url or tweet_url in seen:
            continue
        seen.add(tweet_url)

        low_txt = text_val.lower()
        det_entity, det_kw = detect_entity_and_keyword(
            text=text_val,
            title="",
            default_entity=str(item.get("entity") or "JK Cement (parent)"),
            default_kw=str(item.get("matched_keyword") or "JK Cement"),
        )
        matched_risk = next((rk for rk in RISK_KEYWORDS if rk in low_txt), None)
        kw_label = f"{det_kw} {matched_risk}" if matched_risk else det_kw
        is_reply = bool(item.get("isReply")) or bool(item.get("inReplyToId")) or str(item.get("record_type") or "").lower() == "reply"

        out.append(
            rec(
                source_name="Twitter (X)",
                source_type="social",
                kw=kw_label,
                entity=det_entity,
                record_type="reply" if is_reply else "post",
                parent_id=item.get("inReplyToId") or item.get("conversationId") or item.get("parent_id"),
                url=tweet_url,
                published_at=item.get("createdAt") or item.get("published_at") or item.get("created_at") or item.get("date"),
                username=uname or None,
                author_handle=handle,
                text=text_val,
                language=str(item.get("lang") or item.get("language") or "en"),
                likes=item.get("likeCount") if item.get("likeCount") is not None else (item.get("likes") or item.get("favorite_count")),
                shares=item.get("retweetCount") if item.get("retweetCount") is not None else item.get("shares"),
                comments_count=item.get("replyCount") if item.get("replyCount") is not None else item.get("comments_count"),
            )
        )
    return out


def collect_x_apify() -> List[Dict[str, Any]]:
    """Collect tweets & replies via Apify Tweet Scraper Actor using APIFY_TOKEN."""
    token = os.environ["APIFY_TOKEN"]
    actor = os.environ.get(
        "APIFY_TWITTER_ACTOR",
        "kaitoeasyapi~twitter-x-data-tweet-scraper-pay-per-result-cheapest",
    ).replace("/", "~")
    search_terms = [
        '"JK Cement"',
        '"J.K. Cement"',
        '@JKCementIndia',
        '#JKCement',
        '#JKSuperCement',
        '#JKWhiteCement',
        '#AcroPaints',
        '"JKCEMENT"',
        '"JK Cement Ltd"',
        '"JK Super Cement"',
        '"JK White Cement"',
        '"JK Wall Putty"',
        '"Toshali Cements"',
        '"Toshali Cement"',
        '"Acro Paints"',
        '"JK Maxx Paints"',
        '"JK Cement Works Fujairah"',
        '"JK Cement" (cheap OR suicide OR crime OR default)',
        '"JK White Cement" (cheap OR suicide OR crime OR default)',
        '"Acro Paints" (cheap OR suicide OR crime OR default)',
        '"JK Cement" (results OR profit OR expansion OR dividend OR stock)',
    ]
    endpoint = f"https://api.apify.com/v2/actors/{actor}/run-sync-get-dataset-items"
    all_items: List[Dict[str, Any]] = []
    for qtype in ("Latest", "Top"):
        resp = requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            params={"format": "json", "clean": "true", "timeout": "240"},
            json={"searchTerms": search_terms, "maxItems": 50, "queryType": qtype, "sort": qtype},
            timeout=260,
        )
        if not resp.ok:
            print(f"[twitter/apify:{qtype}] API status {resp.status_code}: {resp.text[:200]}")
            continue
        data = resp.json()
        if isinstance(data, list):
            if not data:
                print(f"[twitter/apify:{qtype}] 0 items returned (Apify free-plan fair-use limit may be active; resets in ~1 hour).")
            all_items.extend(data)
    return _tweets_from_apify_items(all_items)


def import_twitter_file(file_path: str) -> int:
    """Import an authorized Twitter/X CSV or JSON export (including Apify exports) into DB."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Twitter file not found: {file_path}")
    if file_path.lower().endswith(".json"):
        with open(file_path, "r", encoding="utf-8") as fh:
            raw_data = json.load(fh)
        rows = raw_data.get("data", raw_data) if isinstance(raw_data, dict) else raw_data
        out = _tweets_from_apify_items(rows if isinstance(rows, list) else [])
    else:
        df = pd.read_csv(file_path)
        out = _tweets_from_apify_items(df.where(pd.notna(df), None).to_dict(orient="records"))

    added = save(out)
    print(f"[import_twitter] Loaded {len(out)} tweets from {file_path}, new rows saved: {added}")
    return added


def collect_instagram() -> List[Dict[str, Any]]:
    """
    Collect Instagram posts & comments via official Meta Instagram Graph API.
    Requires IG_TOKEN and IG_USER_ID (Instagram Business/Creator account ID).
    """
    token = os.environ["IG_TOKEN"]
    ig_user_id = os.environ["IG_USER_ID"]
    out: List[Dict[str, Any]] = []
    seen_media = set()

    hashtags = {
        "JK Cement (parent)": ["jkcement", "jksupercement"],
        "JK White Cement": ["jkwhitecement", "jkwallputty"],
        "Toshali Cements": ["toshalicements"],
        "Acro Paints": ["acropaints", "jkmaxxpaints"],
        "JK Cement Fujairah": ["jkcementfujairah"],
    }

    for entity, tags in hashtags.items():
        for tag in tags:
            hs = requests.get(
                "https://graph.facebook.com/v21.0/ig_hashtag_search",
                params={"user_id": ig_user_id, "q": tag, "access_token": token},
                timeout=20,
            ).json()
            for item in hs.get("data", []):
                hid = item.get("id")
                if not hid:
                    continue
                media = requests.get(
                    f"https://graph.facebook.com/v21.0/{hid}/recent_media",
                    params={
                        "user_id": ig_user_id,
                        "fields": "id,caption,permalink,timestamp,like_count,comments_count,username",
                        "access_token": token,
                    },
                    timeout=20,
                ).json()
                for m in media.get("data", []):
                    mid = m.get("id")
                    if not mid or mid in seen_media:
                        continue
                    seen_media.add(mid)
                    uname = m.get("username")
                    out.append(
                        rec(
                            source_name="Instagram",
                            source_type="social",
                            kw=f"#{tag}",
                            entity=entity,
                            record_type="post",
                            parent_id=None,
                            url=m.get("permalink"),
                            published_at=m.get("timestamp"),
                            username=uname,
                            author_handle=f"@{uname}" if uname else None,
                            text=m.get("caption") or "",
                            language="en",
                            likes=m.get("like_count"),
                            comments_count=m.get("comments_count"),
                        )
                    )
                    if m.get("comments_count"):
                        cm = requests.get(
                            f"https://graph.facebook.com/v21.0/{mid}/comments",
                            params={"fields": "id,text,username,timestamp,like_count", "access_token": token},
                            timeout=20,
                        ).json()
                        for c in cm.get("data", []):
                            cu = c.get("username")
                            out.append(
                                rec(
                                    source_name="Instagram",
                                    source_type="social",
                                    kw=f"#{tag}",
                                    entity=entity,
                                    record_type="comment",
                                    parent_id=mid,
                                    url=m.get("permalink"),
                                    published_at=c.get("timestamp"),
                                    username=cu,
                                    author_handle=f"@{cu}" if cu else None,
                                    text=c.get("text") or "",
                                    language="en",
                                    likes=c.get("like_count"),
                                )
                            )
    return out


def collect_linkedin() -> List[Dict[str, Any]]:
    """
    Collect LinkedIn posts & comments via official LinkedIn REST API.
    Requires LINKEDIN_TOKEN (and optionally LINKEDIN_ORG_URN, e.g. 'urn:li:organization:12345').
    """
    token = os.environ["LINKEDIN_TOKEN"]
    org_urn = os.environ.get("LINKEDIN_ORG_URN", "")
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Restli-Protocol-Version": "2.0.0",
        "LinkedIn-Version": "202405",
    }
    out: List[Dict[str, Any]] = []
    if not org_urn:
        return out

    resp = requests.get(
        "https://api.linkedin.com/rest/posts",
        headers=headers,
        params={"q": "author", "author": org_urn, "count": 50},
        timeout=20,
    ).json()
    for p in resp.get("elements", []):
        post_urn = p.get("id") or ""
        text_val = p.get("commentary") or ""
        if not text_val:
            continue
        created_ms = p.get("createdAt")
        pub_at = (
            dt.datetime.fromtimestamp(created_ms / 1000.0, dt.timezone.utc).replace(tzinfo=None).isoformat()
            if created_ms
            else None
        )
        out.append(
            rec(
                source_name="LinkedIn",
                source_type="social",
                kw="JK Cement",
                entity="JK Cement (parent)",
                record_type="post",
                parent_id=None,
                url=f"https://www.linkedin.com/feed/update/{post_urn}",
                published_at=pub_at,
                username=p.get("author"),
                author_handle=org_urn,
                text=text_val,
                language="en",
            )
        )
        if post_urn:
            try:
                cm = requests.get(
                    f"https://api.linkedin.com/rest/socialActions/{quote_plus(post_urn)}/comments",
                    headers=headers,
                    timeout=20,
                ).json()
                for c in cm.get("elements", []):
                    msg = (c.get("message") or {}).get("text") or ""
                    if not msg:
                        continue
                    actor = c.get("actor") or ""
                    c_ms = (c.get("created") or {}).get("time")
                    c_pub = (
                        dt.datetime.fromtimestamp(c_ms / 1000.0, dt.timezone.utc).replace(tzinfo=None).isoformat()
                        if c_ms
                        else None
                    )
                    out.append(
                        rec(
                            source_name="LinkedIn",
                            source_type="social",
                            kw="JK Cement",
                            entity="JK Cement (parent)",
                            record_type="comment",
                            parent_id=post_urn,
                            url=f"https://www.linkedin.com/feed/update/{post_urn}",
                            published_at=c_pub,
                            username=actor,
                            author_handle=actor,
                            text=msg,
                            language="en",
                        )
                    )
            except Exception:
                pass
    return out


def collect_stocktwits() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen_ids = set()
    max_cursor = None
    try:
        for _page in range(5):
            params = {"max": max_cursor} if max_cursor else None
            r = requests.get(
                "https://api.stocktwits.com/api/2/streams/symbol/JKCEMENT.NSE.json",
                headers=HEADERS,
                params=params,
                timeout=20,
            ).json()
            msgs = r.get("messages", [])
            if not msgs:
                break
            for m in msgs:
                msg_id = m["id"]
                if msg_id in seen_ids:
                    continue
                seen_ids.add(msg_id)
                native_sent = (m.get("entities", {}).get("sentiment") or {}).get("basic") or ""
                conv = m.get("conversation") or {}
                reply_cnt = conv.get("replies") or 0
                uname = m["user"]["username"]
                out.append(
                    rec(
                        source_name="StockTwits",
                        source_type="social",
                        kw="JKCEMENT",
                        entity="JK Cement (parent)",
                        native_hint=native_sent,
                        record_type="post",
                        url=f"https://stocktwits.com/{uname}/message/{msg_id}",
                        published_at=m["created_at"],
                        username=m["user"].get("name") or uname,
                        author_handle=uname,
                        text=m["body"],
                        language="en",
                        likes=m.get("likes", {}).get("total"),
                        comments_count=reply_cnt,
                    )
                )
                if reply_cnt > 0:
                    try:
                        cr = requests.get(
                            f"https://api.stocktwits.com/api/2/conversations/show/{msg_id}.json",
                            headers=HEADERS,
                            timeout=15,
                        ).json()
                        for rp in cr.get("messages", []):
                            if rp.get("id") == msg_id:
                                continue
                            rp_user = rp.get("user", {})
                            rp_uname = rp_user.get("username") or "unknown"
                            rp_sent = (rp.get("entities", {}).get("sentiment") or {}).get("basic") or ""
                            out.append(
                                rec(
                                    source_name="StockTwits",
                                    source_type="social",
                                    kw="JKCEMENT",
                                    entity="JK Cement (parent)",
                                    native_hint=rp_sent,
                                    record_type="reply",
                                    parent_id=str(msg_id),
                                    url=f"https://stocktwits.com/{rp_uname}/message/{rp['id']}",
                                    published_at=rp.get("created_at"),
                                    username=rp_user.get("name") or rp_uname,
                                    author_handle=rp_uname,
                                    text=rp.get("body") or "",
                                    language="en",
                                    likes=(rp.get("likes") or {}).get("total"),
                                )
                            )
                    except Exception:
                        pass
            cursor = r.get("cursor") or {}
            if not cursor.get("more") or not cursor.get("max"):
                break
            max_cursor = cursor["max"]
            time.sleep(0.3)
    except Exception as e:
        print("StockTwits skipped:", e)
    return out


def collect_valuepickr() -> List[Dict[str, Any]]:
    """Collect investor posts and comments from ValuePickr (Discourse public JSON API)."""
    out: List[Dict[str, Any]] = []
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
    seen_topics = set()

    vp_queries: List[Tuple[str, str, List[str]]] = []
    for entity, kws in ENTITY_KEYWORDS.items():
        for kw in kws:
            vp_queries.append((entity, kw, kws))
        for rk in RISK_KEYWORDS:
            vp_queries.append((entity, f"{kws[0]} {rk}", [kws[0], rk]))

    for entity, kw, match_kws in vp_queries:
        try:
            r = sess.get("https://forum.valuepickr.com/search.json", params={"q": kw}, timeout=15)
            if not r.ok:
                continue
            data = r.json()
        except Exception:
            continue

        topics = {t["id"]: t for t in data.get("topics", []) if "id" in t}
        for p in data.get("posts", []):
            tid = p.get("topic_id")
            if not tid or tid in seen_topics:
                continue
            seen_topics.add(tid)
            tinfo = topics.get(tid, {})
            topic_title = tinfo.get("title") or kw
            slug = tinfo.get("slug") or "topic"

            # Fetch full topic thread to gather posts & user comments
            try:
                tr = sess.get(f"https://forum.valuepickr.com/t/{tid}.json", timeout=15)
                if not tr.ok:
                    continue
                tdata = tr.json()
                posts = list(tdata.get("post_stream", {}).get("posts", []))
                is_dedicated_topic = any(k.lower() in topic_title.lower() for k in match_kws[:2])
                if is_dedicated_topic:
                    stream_ids = tdata.get("post_stream", {}).get("stream", [])
                    loaded_ids = {pst.get("id") for pst in posts}
                    extra_ids = [pid for pid in stream_ids if pid not in loaded_ids][:40]
                    if extra_ids:
                        try:
                            pr = sess.get(
                                f"https://forum.valuepickr.com/t/{tid}/posts.json",
                                params=[("post_ids[]", pid) for pid in extra_ids],
                                timeout=15,
                            )
                            if pr.ok:
                                posts.extend(pr.json().get("post_stream", {}).get("posts", []))
                        except Exception:
                            pass
                for post in posts:
                    raw_html = post.get("cooked") or ""
                    body = clean(raw_html)
                    if not body:
                        continue
                    if not is_dedicated_topic and not any(k.lower() in body.lower() for k in match_kws):
                        continue
                    pnum = post.get("post_number", 1)
                    uname = post.get("username") or "unknown"
                    display_name = post.get("name") or uname
                    likes = 0
                    for act in post.get("actions_summary", []):
                        if act.get("id") == 2:
                            likes = act.get("count", 0)
                    out.append(
                        rec(
                            source_name="ValuePickr",
                            source_type="social",
                            kw=kw,
                            entity=entity,
                            record_type="post" if pnum == 1 else "comment",
                            parent_id=None if pnum == 1 else str(tid),
                            url=f"https://forum.valuepickr.com/t/{slug}/{tid}/{pnum}",
                            published_at=post.get("created_at"),
                            username=display_name,
                            author_handle=uname,
                            title=topic_title,
                            text=body,
                            language="en",
                            likes=likes,
                            comments_count=tdata.get("posts_count", 1) - 1 if pnum == 1 else None,
                        )
                    )
                time.sleep(0.4)
            except Exception:
                continue
    return out


def collect_yahoo_finance(known_urls: Optional[set] = None) -> List[Dict[str, Any]]:
    """Collect news articles from Yahoo Finance RSS for JKCEMENT.NS."""
    known = known_urls or set()
    staged: List[Dict[str, Any]] = []
    rss_url = "https://feeds.finance.yahoo.com/rss/2.0/headline?s=JKCEMENT.NS&region=IN&lang=en-IN"
    try:
        resp = requests.get(rss_url, headers=HEADERS, timeout=15)
        feed = feedparser.parse(resp.text if resp.ok else rss_url)
    except Exception:
        return []

    for e in feed.entries:
        link = getattr(e, "link", "")
        if not link or link in known:
            continue
        staged.append(
            rec(
                source_name="Yahoo Finance",
                source_type="news",
                kw="JKCEMENT.NS",
                entity="JK Cement (parent)",
                record_type="article",
                url=link,
                article_url=link,
                published_at=getattr(e, "published", None),
                username=None,
                author_handle="Yahoo Finance",
                title=getattr(e, "title", ""),
                text=clean(getattr(e, "summary", "")) or getattr(e, "title", ""),
                language="en",
            )
        )
    if not staged:
        return []
    enriched, page_comments = enrich_news_records(staged, max_workers=3, limit=25)
    return enriched + page_comments


def collect_bing_news(known_urls: Optional[set] = None, limit: Optional[int] = 150) -> List[Dict[str, Any]]:
    """Collect news articles via Bing News RSS (direct publisher URLs & outlet names)."""
    known = known_urls or set()
    staged: List[Dict[str, Any]] = []
    seen_urls = set()

    queries: List[Tuple[str, str, str, Optional[str]]] = []
    for entity, kws in ENTITY_KEYWORDS.items():
        queries.append((entity, kws[0], kws[0], None))
    for site_name, domain in NEWS_SITES.items():
        queries.append(("JK Cement (parent)", "JK Cement", f'"JK Cement" site:{domain}', site_name))

    for entity, kw, q_str, forced_source in queries:
        rss_url = f"https://www.bing.com/news/search?q={quote_plus(q_str)}&format=rss&setlang=en-IN"
        try:
            resp = requests.get(rss_url, headers=HEADERS, timeout=15)
            feed = feedparser.parse(resp.text if resp.ok else rss_url)
        except Exception:
            continue

        for e in feed.entries:
            raw_link = getattr(e, "link", "")
            if not raw_link:
                continue
            qs = parse_qs(urlparse(raw_link).query)
            direct_url = qs.get("url", [raw_link])[0]
            if not direct_url or direct_url in known or direct_url in seen_urls:
                continue
            seen_urls.add(direct_url)

            src_name = forced_source or getattr(e, "news_source", None) or (e.get("source", {}) or {}).get("title")
            if not src_name:
                host = urlparse(direct_url).netloc.lower().replace("www.", "")
                src_name = host.split(".")[0].title() if host else "Bing News"
            staged.append(
                rec(
                    source_name=normalize_source_name(src_name),
                    source_type="news",
                    kw=kw,
                    entity=entity,
                    record_type="article",
                    url=direct_url,
                    article_url=direct_url,
                    published_at=getattr(e, "published", None),
                    username=None,
                    author_handle=src_name,
                    title=getattr(e, "title", ""),
                    text=clean(getattr(e, "summary", "")) or getattr(e, "title", ""),
                    language="en",
                )
            )
        time.sleep(0.2)

    if not staged:
        return []
    print(f"[bing_news] Found {len(staged)} direct publisher articles; extracting authors & full text...")
    enriched, page_comments = enrich_news_records(staged, max_workers=4, limit=limit)
    return enriched + page_comments


# ---------- Storage & Sentiment Analysis Export ----------
def save(records: List[Dict[str, Any]]) -> int:
    con = sqlite3.connect(DB)
    ensure_schema(con)
    if not records:
        con.close()
        return 0
    before = con.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    con.executemany(
        f"INSERT OR IGNORE INTO posts ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})",
        [[r[c] for c in COLUMNS] for r in records],
    )
    con.commit()
    after = con.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    con.close()
    return after - before


def _normalize_published_date(published_at: Any, collected_at: Any = None) -> Optional[str]:
    """Normalize RFC-2822, ISO-8601, and relative dates (e.g. '11 mo ago') into YYYY-MM-DD."""
    raw = str(published_at or "").strip()
    if not raw or raw.lower() == "nan":
        return None

    # 1. Relative date (e.g., YouTube '23 hr ago', '11 mo ago', '1 yr ago')
    rel = re.search(r"(\d+)\s+(sec|min|hr|hour|day|wk|week|mo|month|yr|year)s?\s+ago", raw, re.I)
    if rel:
        qty = int(rel.group(1))
        unit = rel.group(2).lower()
        base = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        if collected_at and str(collected_at).strip() not in ("", "nan", "None"):
            try:
                base = dt.datetime.fromisoformat(str(collected_at).replace("Z", "").split("+")[0])
            except Exception:
                pass
        days_map = {
            "sec": qty / 86400,
            "min": qty / 1440,
            "hr": qty / 24,
            "hour": qty / 24,
            "day": qty,
            "wk": qty * 7,
            "week": qty * 7,
            "mo": qty * 30,
            "month": qty * 30,
            "yr": qty * 365,
            "year": qty * 365,
        }
        return (base - dt.timedelta(days=days_map[unit])).strftime("%Y-%m-%d")

    # 2. ISO-8601
    try:
        iso_clean = raw.replace("Z", "+00:00")
        return dt.datetime.fromisoformat(iso_clean).strftime("%Y-%m-%d")
    except Exception:
        pass

    # 3. RFC-2822 / Twitter timestamp (e.g. 'Thu Dec 03 10:00:00 +0000 2026')
    try:
        parsed = email.utils.parsedate_to_datetime(raw)
        if parsed is not None:
            return parsed.strftime("%Y-%m-%d")
    except Exception:
        pass
    try:
        return dt.datetime.strptime(raw, "%a %b %d %H:%M:%S %z %Y").strftime("%Y-%m-%d")
    except Exception:
        pass

    return None


def build_dashboard_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Produce a single, clean, single-line-per-row dashboard-ready DataFrame."""
    dash = df.copy()
    for txt_col in ("title", "text", "username", "author_handle", "matched_keyword", "entity", "positive_words", "negative_words", "neutral_words", "risk_tags"):
        if txt_col in dash.columns:
            dash[txt_col] = dash[txt_col].apply(clean_csv_text)

    # Ensure title and text are never blank/NaN
    dash["text"] = dash.apply(lambda r: r["text"] if r.get("text") else r.get("title", ""), axis=1)
    dash["title"] = dash.apply(
        lambda r: r["title"] if r.get("title") else (r["text"][:100].rstrip() + ("..." if len(r["text"]) > 100 else "")),
        axis=1,
    )

    dash["has_person_author"] = dash["username"].astype(str).str.strip() != ""
    dash["author_display"] = dash.apply(
        lambda r: r["username"]
        if str(r.get("username") or "").strip()
        else (r["author_handle"] if str(r.get("author_handle") or "").strip() else r["source_name"]),
        axis=1,
    )
    dash["published_date"] = dash.apply(
        lambda r: _normalize_published_date(r.get("published_at"), r.get("collected_at"))
        or (str(r.get("collected_at") or "")[:10] if pd.notna(r.get("collected_at")) and str(r.get("collected_at") or "").strip() else None),
        axis=1,
    )
    dash["published_year_month"] = dash["published_date"].apply(lambda d: d[:7] if isinstance(d, str) and len(d) >= 7 else None)
    dash["published_year"] = dash["published_date"].apply(lambda d: d[:4] if isinstance(d, str) and len(d) >= 4 else None)
    dash["final_url"] = dash.apply(
        lambda r: r["article_url"]
        if pd.notna(r.get("article_url")) and str(r.get("article_url")).strip()
        else r.get("url"),
        axis=1,
    )
    dash["is_direct_url"] = dash["final_url"].apply(is_valid_direct_article_url)
    dash["is_relevant"] = dash.apply(
        lambda r: is_relevant_to_jk_cement(r.get("title"), r.get("text"), r.get("final_url")),
        axis=1,
    )
    if "risk_tags" not in dash.columns:
        dash["risk_tags"] = ""
    dash["has_risk_keyword"] = dash["risk_tags"].astype(str).str.strip() != ""

    # Keep only valid direct URLs and genuinely relevant JK Cement / subsidiary records
    dash = dash[dash["is_direct_url"] & dash["is_relevant"]].copy()

    for num_col in ("likes", "shares", "comments_count", "word_count", "positive_word_count", "negative_word_count", "neutral_word_count"):
        if num_col in dash.columns:
            dash[num_col] = pd.to_numeric(dash[num_col], errors="coerce").fillna(0).astype(int)

    # Sort newest first so latest tweets/articles appear right at the top
    dash = dash.sort_values(by=["published_date", "collected_at"], ascending=[False, False], na_position="last").reset_index(drop=True)

    dash_cols = [
        "id",
        "source_name",
        "source_type",
        "record_type",
        "entity",
        "matched_keyword",
        "username",
        "has_person_author",
        "author_display",
        "author_handle",
        "published_date",
        "published_year_month",
        "published_year",
        "published_at",
        "title",
        "text",
        "word_count",
        "sentiment",
        "sentiment_score",
        "sentiment_pos",
        "sentiment_neg",
        "sentiment_neu",
        "positive_words",
        "negative_words",
        "neutral_words",
        "positive_word_count",
        "negative_word_count",
        "neutral_word_count",
        "risk_tags",
        "has_risk_keyword",
        "likes",
        "shares",
        "comments_count",
        "final_url",
        "is_direct_url",
        "url",
        "article_url",
        "language",
        "parent_id",
        "collected_at",
    ]
    return dash[[c for c in dash_cols if c in dash.columns]]


def reanalyze_and_export() -> None:
    """Re-score sentiment & word counts on all rows in SQLite and export raw + summary CSVs."""
    con = sqlite3.connect(DB)
    ensure_schema(con)
    df = pd.read_sql("SELECT * FROM posts", con)
    if df.empty:
        con.close()
        print("[export] Database is empty.")
        return

    updates = []
    for idx, row in df.iterrows():
        cur_art_url = row.get("article_url")
        if cur_art_url and not is_valid_direct_article_url(str(cur_art_url)):
            df.at[idx, "article_url"] = None
            cur_art_url = None
        if cur_art_url and is_google_news_url(str(row.get("url") or "")):
            df.at[idx, "url"] = cur_art_url

        src_norm = normalize_source_name(row.get("source_name"))
        df.at[idx, "source_name"] = src_norm

        uname = row.get("username")
        handle = row.get("author_handle")
        if row.get("source_type") == "news" and row.get("record_type") == "article":
            if not is_real_person_name(uname, src_norm):
                if uname and not handle:
                    handle = uname
                uname = None
                df.at[idx, "username"] = None
                df.at[idx, "author_handle"] = handle

        clean_title = clean_csv_text(row.get("title"))
        clean_text = clean_csv_text(row.get("text")) or clean_title
        df.at[idx, "title"] = clean_title or None
        df.at[idx, "text"] = clean_text

        sent = analyze_sentiment(text=clean_text, title=clean_title)
        for k, v in sent.items():
            df.at[idx, k] = v
        updates.append(
            (
                src_norm,
                uname,
                handle,
                clean_title or None,
                clean_text,
                df.at[idx, "url"],
                df.at[idx, "article_url"],
                sent["word_count"],
                sent["sentiment"],
                sent["sentiment_score"],
                sent["sentiment_pos"],
                sent["sentiment_neg"],
                sent["sentiment_neu"],
                sent["positive_words"],
                sent["negative_words"],
                sent["neutral_words"],
                sent["positive_word_count"],
                sent["negative_word_count"],
                sent["neutral_word_count"],
                sent["risk_tags"],
                row["id"],
            )
        )

    con.executemany(
        """
        UPDATE posts
        SET source_name = ?, username = ?, author_handle = ?, title = ?, text = ?, url = ?, article_url = ?,
            word_count = ?, sentiment = ?, sentiment_score = ?,
            sentiment_pos = ?, sentiment_neg = ?, sentiment_neu = ?,
            positive_words = ?, negative_words = ?, neutral_words = ?,
            positive_word_count = ?, negative_word_count = ?, neutral_word_count = ?,
            risk_tags = ?
        WHERE id = ?
        """,
        updates,
    )
    con.commit()
    con.close()

    ordered_cols = [c for c in COLUMNS if c in df.columns]
    df = df[ordered_cols]
    raw_written = _safe_to_csv(df, RAW_CSV)

    person_df = df[df["username"].notna() & (df["username"].astype(str).str.strip() != "")]
    person_written = _safe_to_csv(person_df, PERSON_CSV)

    dash_df = build_dashboard_dataframe(df)
    dash_written = _safe_to_csv(dash_df, DASHBOARD_CSV)

    # Build sentiment summary table matching the clean dashboard dataset
    summary_src = dash_df if not dash_df.empty else df
    summary = (
        summary_src.assign(
            positive=lambda d: (d["sentiment"] == "positive").astype(int),
            negative=lambda d: (d["sentiment"] == "negative").astype(int),
            neutral=lambda d: (d["sentiment"] == "neutral").astype(int),
        )
        .groupby(["source_name", "source_type", "record_type", "entity"], dropna=False)
        .agg(
            total_records=("id", "count"),
            positive=("positive", "sum"),
            negative=("negative", "sum"),
            neutral=("neutral", "sum"),
            avg_sentiment_score=("sentiment_score", "mean"),
            avg_word_count=("word_count", "mean"),
        )
        .reset_index()
    )
    summary["avg_sentiment_score"] = summary["avg_sentiment_score"].round(4)
    summary["avg_word_count"] = summary["avg_word_count"].round(1)
    summary_written = _safe_to_csv(summary, SUMMARY_CSV)

    overall = summary_src["sentiment"].value_counts().to_dict()
    unique_sources = sorted(summary_src["source_name"].dropna().unique().tolist())
    person_sources = sorted(person_df["source_name"].dropna().unique().tolist())
    dash_person = int(dash_df["has_person_author"].sum()) if not dash_df.empty else 0
    print(f"[export] Wrote {len(df)} total DB rows -> {raw_written}")
    print(f"[export] Wrote {len(person_df)} person-authored rows ({len(person_sources)} sources) -> {person_written}")
    print(f"[export] Wrote {len(dash_df)} direct-URL dashboard rows ({dash_person} person-authored) -> {dash_written}")
    print(f"[export] Wrote {len(summary)} summary groups -> {summary_written}")
    print(f"[sources] Dashboard unique sources ({len(unique_sources)}): {', '.join(unique_sources)}")
    print(
        f"[sentiment] Dashboard breakdown: "
        f"positive={overall.get('positive', 0)}, "
        f"negative={overall.get('negative', 0)}, "
        f"neutral={overall.get('neutral', 0)}"
    )


def verify_direct_urls(limit: Optional[int] = None) -> int:
    """Check HTTP status of direct news URLs in DB and mark/remove broken 404/410 links."""
    con = sqlite3.connect(DB)
    ensure_schema(con)
    df = pd.read_sql(
        """
        SELECT id, source_name, COALESCE(article_url, url) AS target_url
        FROM posts
        WHERE source_type = 'news'
          AND record_type = 'article'
          AND COALESCE(article_url, url) IS NOT NULL
          AND COALESCE(article_url, url) NOT LIKE '%news.google.com%'
        """,
        con,
    )
    con.close()
    if df.empty:
        return 0
    rows = df.to_dict(orient="records")[:limit] if limit else df.to_dict(orient="records")
    broken_ids: List[str] = []

    def _check_one(item: Dict[str, Any]) -> Optional[str]:
        u = item["target_url"]
        if not is_valid_direct_article_url(u):
            return item["id"]
        try:
            r = requests.head(u, headers=HEADERS, timeout=8, allow_redirects=True)
            if r.status_code in (404, 410):
                return item["id"]
            if r.status_code >= 400:
                r2 = requests.get(u, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}, timeout=10, allow_redirects=True)
                if r2.status_code in (404, 410) or not is_valid_direct_article_url(r2.url):
                    return item["id"]
        except Exception:
            return None
        return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_check_one, rows):
            if res:
                broken_ids.append(res)

    if broken_ids:
        con = sqlite3.connect(DB)
        con.executemany("UPDATE posts SET article_url = NULL WHERE id = ?", [(i,) for i in broken_ids])
        # Also remove purely broken direct rows (where url itself is broken and not google news)
        con.executemany(
            "DELETE FROM posts WHERE id = ? AND url NOT LIKE '%news.google.com%'",
            [(i,) for i in broken_ids],
        )
        con.commit()
        con.close()
    print(f"[verify_urls] Checked {len(rows)} direct news URLs; removed/cleared {len(broken_ids)} broken links.")
    return len(broken_ids)


def purge_unresolved_rss() -> int:
    """Remove rows from DB whose only URL is an unresolved Google News RSS link."""
    con = sqlite3.connect(DB)
    ensure_schema(con)
    cur = con.execute(
        """
        DELETE FROM posts
        WHERE url LIKE '%news.google.com%'
          AND (article_url IS NULL OR article_url LIKE '%news.google.com%' OR article_url LIKE '%google.com/sorry%')
        """
    )
    removed = cur.rowcount or 0
    con.commit()
    con.close()
    print(f"[purge_rss] Removed {removed} unresolved Google News RSS rows from {DB}.")
    return removed


if __name__ == "__main__":
    load_dotenv_local()
    parser = argparse.ArgumentParser(description="JK Cement sentiment data collector & analyzer (direct websites + social)")
    parser.add_argument("--enrich-only", action="store_true", help="Enrich un-fetched news articles already in DB")
    parser.add_argument("--analyze-only", action="store_true", help="Re-score sentiment and export CSVs from DB")
    parser.add_argument("--include-rss", action="store_true", help="Also collect RSS feeds (disabled by default)")
    parser.add_argument("--purge-rss", action="store_true", help="Delete unresolved Google News RSS rows from DB")
    parser.add_argument("--social-only", action="store_true", help="Collect social sources only and export CSVs")
    parser.add_argument("--verify-urls", action="store_true", help="Verify direct news URLs and clean broken links")
    parser.add_argument("--import-twitter", type=str, default=None, help="Import an exported Twitter/X CSV or JSON file")
    parser.add_argument("--limit", type=int, default=None, help="Max number of news articles to enrich/fetch")
    args = parser.parse_args()

    if args.import_twitter:
        import_twitter_file(args.import_twitter)
        reanalyze_and_export()
    elif args.purge_rss:
        purge_unresolved_rss()
        reanalyze_and_export()
    elif args.analyze_only:
        reanalyze_and_export()
    elif args.enrich_only:
        enrich_existing_db(limit=args.limit)
        if args.verify_urls:
            verify_direct_urls()
        reanalyze_and_export()
    else:
        con = sqlite3.connect(DB)
        known = get_existing_urls(con)
        con.close()

        jobs = []
        if not args.social_only:
            jobs.append(("direct_web", lambda: collect_direct_websites(known_urls=known, limit=args.limit or 200), None))
            if args.include_rss:
                jobs.append(("bing_news", lambda: collect_bing_news(known_urls=known, limit=200), None))
                jobs.append(("yahoo_finance", lambda: collect_yahoo_finance(known_urls=known), None))
                jobs.append(("news", lambda: collect_news(known_urls=known, limit=args.limit), None))
        jobs.extend(
            [
                ("stocktwits", collect_stocktwits, None),
                ("valuepickr", collect_valuepickr, None),
                ("reddit", collect_reddit, None),  # uses PRAW if keys set, else public JSON fallback
                ("youtube", collect_youtube, None),  # uses YOUTUBE_KEY if set, else public search fallback
                ("x", lambda: collect_x() if os.environ.get("X_BEARER") else collect_x_apify(), None),
                ("instagram", collect_instagram, "IG_TOKEN"),
                ("linkedin", collect_linkedin, "LINKEDIN_TOKEN"),
            ]
        )
        for name, fn, env in jobs:
            if name == "x" and not (os.environ.get("X_BEARER") or os.environ.get("APIFY_TOKEN")):
                print("[x] skipped (set APIFY_TOKEN or X_BEARER in environment or .env)")
                continue
            if env and env not in os.environ:
                print(f"[{name}] skipped (set {env} in environment or .env)")
                continue
            if name == "instagram" and "IG_USER_ID" not in os.environ:
                print("[instagram] skipped (set IG_TOKEN and IG_USER_ID in environment or .env)")
                continue
            try:
                recs = fn()
                print(f"[{name}] fetched {len(recs)}, new rows: {save(recs)}")
            except Exception as e:
                print(f"[{name}] failed: {e}")

        if not args.social_only:
            if args.include_rss:
                enrich_existing_db(limit=args.limit)
            if args.verify_urls:
                verify_direct_urls()
        reanalyze_and_export()
