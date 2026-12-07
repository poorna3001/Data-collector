"""
Article URL resolution, journalist/author extraction, and full article text extraction
for news articles (including Google News RSS redirect links).
"""

import base64
import json
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, unquote, urlparse

import requests
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
}

GENERIC_SOURCE_NAMES = {
    "economic times",
    "the economic times",
    "et",
    "et brandequity",
    "et realty",
    "et infra",
    "et manufacturing",
    "et auto",
    "et retail",
    "et cio",
    "et energyworld",
    "et government",
    "etgovernment",
    "etlegalworld",
    "etlegalworld.com",
    "ethrworld.com",
    "the economic times b2b",
    "moneycontrol",
    "business standard",
    "mint",
    "livemint",
    "ndtv profit",
    "bq prime",
    "financial express",
    "the financial express",
    "hindu businessline",
    "the hindu businessline",
    "businessline",
    "cnbc-tv18",
    "cnbc tv18",
    "business today",
    "business news",
    "zee business",
    "times of india",
    "the times of india",
    "moneycontrolcom",
    "moneycontrolteam",
    "bsindia",
    "livemint",
    "ndtvprofit",
    "financialxpress",
    "etmarkets",
    "economictimes",
    "cnbctv18",
    "businesstoday",
    "zeebusiness",
    "timesofindia",
    "indianexpress",
    "thehindu",
    "hindustantimes",
    "news18",
    "forbesindia",
    "fortuneindia",
    "equitymaster",
    "constructionworld",
    "globalcement",
    "reuters",
    "yahoo",
    "pti",
    "press trust of india",
    "ani",
    "asian news international",
    "ians",
    "afp",
    "bloomberg",
    "our bureau",
    "et bureau",
    "fe bureau",
    "bs reporter",
    "si reporter",
    "be staff",
    "moneycontrol news",
    "alpha desk",
    "broker research",
    "bestmediainfo bureau",
    "exchange4media staff",
    "india infoline",
    "indiablooms",
    "webindia 123",
    "jefferies",
    "msn",
    "afaqs",
    "scanx",
    "investywise",
    "unknown",
    "admin",
    "editor",
    "staff",
}

NON_PERSON_TOKENS = {
    "bureau",
    "desk",
    "staff",
    "team",
    "news",
    "newsroom",
    "editorial",
    "reporter",
    "correspondent",
    "agency",
    "media",
    "press",
    "trust",
    "research",
    "ltd",
    "limited",
    "inc",
    "corp",
    "pvt",
    "private",
    "company",
    "companies",
    "india",
    "infoline",
    "indiablooms",
    "webindia",
    "bestmediainfo",
    "exchange4media",
    "brandequity",
    "moneycontrol",
    "livemint",
    "mint",
    "ndtv",
    "cnbc",
    "cnbctv18",
    "economictimes",
    "indiatimes",
    "financialexpress",
    "businessline",
    "businesstoday",
    "zeebiz",
    "jefferies",
    "reuters",
    "bloomberg",
    "pti",
    "ani",
    "ians",
    "afp",
    "msn",
    "yahoo",
    "online",
    "authors",
    "author",
    "admin",
    "editor",
    "unknown",
    "et",
    "fe",
    "bs",
    "si",
    "be",
    "toi",
    "tnn",
    "pnn",
    "capital",
    "securities",
    "services",
    "financial",
    "broking",
    "advisory",
    "equity",
    "equities",
    "ventures",
    "holdings",
    "motilal",
    "oswal",
    "icici",
    "idbi",
    "hdfc",
    "kotak",
    "sbi",
    "axis",
    "choice",
    "prabhudas",
    "lilladher",
    "goodreturn",
    "goodreturns",
    "load",
    "more",
}


def is_real_person_name(name: Optional[str], source_name: str = "") -> bool:
    """Return True only when `name` looks like an actual individual person (not a company/desk/domain)."""
    if not name or not isinstance(name, str):
        return False
    s = re.sub(r"\s+", " ", name).strip()
    if len(s) < 2 or len(s) > 100:
        return False
    low = s.lower()
    if low in GENERIC_SOURCE_NAMES or (source_name and low == source_name.lower()):
        return False
    if "_" in s or any(ch.isdigit() for ch in s):
        return False
    if re.search(r"\bwww\.|\.(?:com|in|org|net|co|io)\b|https?://|@", low):
        return False
    # Check each person in a comma-separated multi-author string
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return False
    for part in parts:
        # Reject short all-caps acronyms like TNN, PNN, PTI, ANI
        if part.isupper() and 2 <= len(part) <= 5:
            return False
        words = re.findall(r"[A-Za-z']+", part.lower())
        if not words:
            return False
        if any(w in NON_PERSON_TOKENS for w in words):
            return False
        if part.lower() in GENERIC_SOURCE_NAMES:
            return False
    return True

BOILERPLATE_PREFIXES = (
    "also read",
    "read more",
    "follow us on",
    "join our",
    "subscribe to",
    "download the",
    "click here",
    "catch all the",
    "disclaimer:",
    "copyright",
    "all rights reserved",
    "first published:",
    "published on:",
    "last updated:",
    "story continues below",
)


def is_google_news_url(url: str) -> bool:
    if not url:
        return False
    low = url.lower()
    host = urlparse(low).netloc
    return "news.google.com" in host or "google.com/sorry" in low


def is_valid_direct_article_url(url: str) -> bool:
    """Return True if `url` is a real non-Google, non-homepage publisher/social URL."""
    if not url or not isinstance(url, str):
        return False
    u = url.strip()
    if not (u.startswith("http://") or u.startswith("https://")):
        return False
    if is_google_news_url(u):
        return False
    parsed = urlparse(u)
    path = (parsed.path or "").strip("/")
    if not path:
        return False
    low = u.lower()
    if any(bad in low for bad in ("facebook.com/sharer", "whatsapp://", "twitter.com/intent", "linkedin.com/share")):
        return False
    return True


def _decode_legacy_gnews_token(token: str) -> Optional[str]:
    """Decode legacy base64 Google News article tokens that embed the URL directly."""
    try:
        padded = token + "=" * (-len(token) % 4)
        raw = base64.urlsafe_b64decode(padded)
        if b"AU_yqL" in raw:
            return None
        match = re.search(rb"https?://[^\x00-\x20\x7f-\xff\"'<>]+", raw)
        if match:
            return match.group(0).decode("utf-8", errors="ignore")
    except Exception:
        return None
    return None


def resolve_google_news_url(
    url: str, session: Optional[requests.Session] = None, timeout: int = 15
) -> str:
    """
    Resolve a Google News RSS link (`news.google.com/rss/articles/...`) to the
    original publisher article URL. Returns original `url` if resolution fails.
    """
    if not is_google_news_url(url):
        return url

    parsed = urlparse(url)
    path_parts = [p for p in parsed.path.split("/") if p]
    if "articles" not in path_parts:
        return url
    token = path_parts[path_parts.index("articles") + 1] if len(path_parts) > path_parts.index("articles") + 1 else ""
    if not token:
        return url

    # 1. Fast offline decode for legacy tokens
    legacy = _decode_legacy_gnews_token(token)
    if legacy and not is_google_news_url(legacy):
        return legacy

    # 2. Optional googlenewsdecoder package if installed
    try:
        from googlenewsdecoder import gnewsdecoder  # type: ignore

        res = gnewsdecoder(url, interval=0.5)
        if isinstance(res, dict) and res.get("status") and res.get("decoded_url"):
            return res["decoded_url"]
    except Exception:
        pass

    sess = session or requests.Session()
    try:
        # 3. Fetch Google News splash page for signature + timestamp -> batchexecute RPC
        resp = sess.get(
            f"https://news.google.com/articles/{token}",
            headers=DEFAULT_HEADERS,
            timeout=timeout,
            allow_redirects=True,
        )
        if resp.status_code == 429 or "google.com/sorry" in (resp.url or "").lower():
            return url
        if resp.url and not is_google_news_url(resp.url):
            return resp.url

        soup = BeautifulSoup(resp.text, "html.parser")
        cwiz = soup.select_one("c-wiz[data-p]") or soup.find(attrs={"data-n-a-sg": True})
        sg = None
        ts = None
        if cwiz:
            sg = cwiz.get("data-n-a-sg")
            ts = cwiz.get("data-n-a-ts")
        if not sg or not ts:
            sg_m = re.search(r'data-n-a-sg="([^"]+)"', resp.text)
            ts_m = re.search(r'data-n-a-ts="(\d+)"', resp.text)
            sg = sg_m.group(1) if sg_m else None
            ts = ts_m.group(1) if ts_m else None

        if sg and ts:
            payload = [
                "Fbv4je",
                (
                    f'["garturlreq",[["X","X",["X","X"],null,null,1,1,"IN:en",null,1,'
                    f'null,null,null,null,null,0,1],"X","X",1,[1,1,1],1,1,null,0,0,null,0],'
                    f'"{token}",{ts},"{sg}"]'
                ),
            ]
            body = "f.req=" + quote(json.dumps([[payload]]))
            batch_resp = sess.post(
                "https://news.google.com/_/DotsSplashUi/data/batchexecute",
                headers={
                    **DEFAULT_HEADERS,
                    "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
                },
                data=body,
                timeout=timeout,
            )
            if batch_resp.ok:
                for line in batch_resp.text.splitlines():
                    if "garturlres" in line:
                        m = re.search(r'"garturlres"\s*,\s*"(https?:[^"\\]+)"', line)
                        if m:
                            return m.group(1).replace("\\u003d", "=").replace("\\u0026", "&")
                        # Handle escaped JSON inside batchexecute envelope
                        unescaped = line.replace('\\"', '"').replace("\\\\", "\\")
                        m2 = re.search(r'"garturlres","(https?://[^"]+)"', unescaped)
                        if m2:
                            return m2.group(1)
    except Exception:
        pass

    return url


def _clean_author_name(raw: Optional[str], source_name: str = "") -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    name = re.sub(r"\s+", " ", raw).strip()
    if not name or name.startswith("http://") or name.startswith("https://"):
        return None
    # Strip common byline prefixes and trailing metadata
    name = re.sub(r"^(?:by|written\s+by|authored\s+by|reported\s+by|posted\s+by)\s*[:\-]?\s*", "", name, flags=re.I)
    name = re.split(r"\s*(?:\||•|updated\s+on|published\s+on|last\s+updated)\s*", name, maxsplit=1, flags=re.I)[0]
    name = re.sub(r"^@\s*", "", name).strip(" ,;:-")
    if len(name) < 2 or len(name) > 120:
        return None
    # Reject strings that look like dates or sentences
    if re.search(r"\b(?:20\d{2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b.*\d{1,2}", name, flags=re.I):
        return None
    low = name.lower()
    if low in GENERIC_SOURCE_NAMES or (source_name and low == source_name.lower()):
        return None
    if not is_real_person_name(name, source_name=source_name):
        return None
    return name


def _iter_json_ld_objects(soup: BeautifulSoup) -> List[Dict[str, Any]]:
    objs: List[Dict[str, Any]] = []
    for tag in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        txt = tag.string or tag.get_text() or ""
        txt = txt.strip()
        if not txt:
            continue
        try:
            data = json.loads(txt)
        except Exception:
            continue
        stack = [data] if not isinstance(data, list) else list(data)
        while stack:
            item = stack.pop(0)
            if isinstance(item, dict):
                objs.append(item)
                graph = item.get("@graph")
                if isinstance(graph, list):
                    stack.extend(graph)
            elif isinstance(item, list):
                stack.extend(item)
    return objs


def _extract_authors_from_json_ld(ld_objs: List[Dict[str, Any]], source_name: str = "") -> Optional[str]:
    candidates: List[str] = []
    for obj in ld_objs:
        for key in ("author", "creator"):
            val = obj.get(key)
            if not val:
                continue
            items = val if isinstance(val, list) else [val]
            for it in items:
                if isinstance(it, dict):
                    atype = str(it.get("@type") or "").lower()
                    if "organization" in atype:
                        continue
                    raw_name = it.get("name")
                else:
                    raw_name = it if isinstance(it, str) else None
                cleaned = _clean_author_name(raw_name, source_name)
                if cleaned and cleaned not in candidates:
                    candidates.append(cleaned)
    return ", ".join(candidates) if candidates else None


def _extract_next_data(soup: BeautifulSoup) -> Optional[Dict[str, Any]]:
    tag = soup.find("script", id="__NEXT_DATA__")
    if not tag:
        return None
    raw = (tag.string or tag.get_text() or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _walk_dict_for_author_and_body(obj: Any, source_name: str = "") -> Tuple[Optional[str], Optional[str]]:
    """Recursively scan Next.js / CMS JSON payloads for article author and body text."""
    found_author: Optional[str] = None
    found_body: Optional[str] = None
    stack = [obj]
    visited = 0
    while stack and visited < 1500:
        cur = stack.pop(0)
        visited += 1
        if isinstance(cur, dict):
            if not found_author:
                for ak in ("authors", "author", "authorName", "author_name", "byline", "storyByline"):
                    if ak in cur and cur[ak]:
                        val = cur[ak]
                        if isinstance(val, list):
                            names = []
                            for it in val:
                                n = it.get("name") or it.get("fullName") if isinstance(it, dict) else (it if isinstance(it, str) else None)
                                cl = _clean_author_name(n, source_name)
                                if cl and cl not in names:
                                    names.append(cl)
                            if names:
                                found_author = ", ".join(names)
                                break
                        elif isinstance(val, dict):
                            cl = _clean_author_name(val.get("name") or val.get("fullName"), source_name)
                            if cl:
                                found_author = cl
                                break
                        elif isinstance(val, str):
                            cl = _clean_author_name(val, source_name)
                            if cl:
                                found_author = cl
                                break
            if not found_body:
                for bk in ("articleBody", "storyBody", "body", "content", "story_text", "text"):
                    bval = cur.get(bk)
                    if isinstance(bval, str) and len(bval.strip()) >= 200 and "<" not in bval[:80]:
                        found_body = re.sub(r"\s+", " ", bval).strip()
                        break
                    elif isinstance(bval, str) and len(bval.strip()) >= 150 and "<p" in bval.lower():
                        inner_soup = BeautifulSoup(bval, "html.parser")
                        paras = [p.get_text(" ", strip=True) for p in inner_soup.find_all("p")]
                        cleaned = _clean_paragraphs(paras)
                        if len(cleaned) >= 150:
                            found_body = cleaned
                            break
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append(v)
        if found_author and found_body:
            break
    return found_author, found_body


def extract_author(soup: BeautifulSoup, source_name: str = "") -> Optional[str]:
    """Extract the real journalist/author name from article HTML."""
    ld_objs = _iter_json_ld_objects(soup)
    ld_author = _extract_authors_from_json_ld(ld_objs, source_name)
    if ld_author:
        return ld_author

    # Meta tags (prefer real author metadata over twitter:creator)
    meta_specs = [
        ("name", "author"),
        ("property", "article:author"),
        ("name", "byl"),
        ("name", "cXenseParse:author"),
        ("name", "sailthru.author"),
        ("name", "parsely-author"),
        ("name", "DC.creator"),
        ("property", "og:article:author"),
    ]
    for attr, val in meta_specs:
        tag = soup.find("meta", attrs={attr: re.compile(rf"^{re.escape(val)}$", re.I)})
        if tag and tag.get("content"):
            cleaned = _clean_author_name(tag["content"], source_name)
            if cleaned:
                return cleaned

    # Semantic & Indian business news byline selectors
    selectors = [
        '[rel="author"]',
        '[itemprop="author"] [itemprop="name"]',
        '[itemprop="author"]',
        ".author_name",
        ".author-name",
        ".article_author",
        ".article_author a",
        ".author_wrapper a",
        ".authName",
        ".artByline",
        ".story-byline",
        ".story__byline",
        ".byline",
        ".writer-name",
        ".authorName",
        ".ag",
        'a[href*="/author/"]',
        'a[href*="/authors/"]',
        'a[href*="/journalist/"]',
    ]
    for sel in selectors:
        nodes = soup.select(sel)
        names: List[str] = []
        for node in nodes[:3]:
            cleaned = _clean_author_name(node.get_text(" ", strip=True), source_name)
            if cleaned and cleaned not in names:
                names.append(cleaned)
        if names:
            return ", ".join(names)

    # Next.js __NEXT_DATA__ fallback
    next_data = _extract_next_data(soup)
    if next_data:
        nd_author, _ = _walk_dict_for_author_and_body(next_data, source_name)
        if nd_author:
            return nd_author

    # Last resort: twitter:creator if non-generic
    tw_tag = soup.find("meta", attrs={"name": re.compile(r"^twitter:creator$", re.I)})
    if tw_tag and tw_tag.get("content"):
        cleaned = _clean_author_name(tw_tag["content"], source_name)
        if cleaned:
            return cleaned

    return None


def _clean_paragraphs(paragraphs: List[str]) -> str:
    kept: List[str] = []
    seen = set()
    for p in paragraphs:
        line = re.sub(r"\s+", " ", p).strip()
        if len(line) < 25:
            continue
        low = line.lower()
        if any(low.startswith(pref) for pref in BOILERPLATE_PREFIXES):
            continue
        if line in seen:
            continue
        seen.add(line)
        kept.append(line)
    return "\n\n".join(kept)


def extract_article_text(
    html: str, soup: Optional[BeautifulSoup] = None, fallback_text: str = ""
) -> Tuple[str, Optional[str]]:
    """
    Extract full article body text and optional published_at timestamp from HTML.
    Returns (article_text, published_at).
    """
    if soup is None:
        soup = BeautifulSoup(html, "html.parser")

    ld_objs = _iter_json_ld_objects(soup)
    published_at: Optional[str] = None
    for obj in ld_objs:
        if not published_at:
            published_at = obj.get("datePublished") or obj.get("dateCreated")
        body = obj.get("articleBody")
        if isinstance(body, str) and len(body.strip()) >= 150:
            cleaned = re.sub(r"\s+", " ", body).strip()
            return cleaned, published_at

    if not published_at:
        pub_meta = soup.find("meta", attrs={"property": "article:published_time"}) or soup.find(
            "meta", attrs={"name": "publish-date"}
        )
        if pub_meta and pub_meta.get("content"):
            published_at = pub_meta["content"].strip()

    # Check Next.js __NEXT_DATA__ payload before DOM heuristics
    next_data = _extract_next_data(soup)
    if next_data:
        _, nd_body = _walk_dict_for_author_and_body(next_data)
        if nd_body and len(nd_body.strip()) >= 150:
            return nd_body.strip(), published_at

    # Optional trafilatura extraction if installed
    try:
        import trafilatura  # type: ignore

        extracted = trafilatura.extract(html, include_comments=False, favor_precision=True)
        if extracted and len(extracted.strip()) >= 150:
            return extracted.strip(), published_at
    except Exception:
        pass

    # Clean HTML copy for DOM extraction
    work_soup = BeautifulSoup(html, "html.parser")
    for bad in work_soup.select(
        "script, style, noscript, iframe, svg, nav, footer, header, aside, form, "
        ".related-stories, .related_news, .advertisement, .ad-container, .comments, #comments"
    ):
        bad.decompose()

    container_selectors = [
        '[itemprop="articleBody"]',
        "article",
        ".artText",
        ".Normal",
        ".content_wrapper",
        ".story-details",
        ".article-body",
        ".article_content",
        ".story_content",
        ".main-content",
        "main",
    ]
    best_text = ""
    for sel in container_selectors:
        for container in work_soup.select(sel):
            paras = [p.get_text(" ", strip=True) for p in container.find_all(["p", "h2", "li"])]
            candidate = _clean_paragraphs(paras)
            if len(candidate) > len(best_text):
                best_text = candidate
        if len(best_text) >= 250:
            break

    if len(best_text) < 120:
        paras = [p.get_text(" ", strip=True) for p in work_soup.find_all("p")]
        candidate = _clean_paragraphs(paras)
        if len(candidate) > len(best_text):
            best_text = candidate

    if len(best_text) >= 80:
        return best_text, published_at
    return fallback_text or best_text, published_at


def extract_onpage_comments(soup: BeautifulSoup) -> List[Dict[str, str]]:
    """Extract embedded comments from JSON-LD or HTML comment sections when present."""
    comments: List[Dict[str, str]] = []
    for obj in _iter_json_ld_objects(soup):
        raw_comments = obj.get("comment")
        if not raw_comments:
            continue
        items = raw_comments if isinstance(raw_comments, list) else [raw_comments]
        for c in items:
            if not isinstance(c, dict):
                continue
            txt = (c.get("text") or "").strip()
            if not txt:
                continue
            author_obj = c.get("author")
            username = (
                author_obj.get("name")
                if isinstance(author_obj, dict)
                else (author_obj if isinstance(author_obj, str) else "anonymous")
            )
            comments.append(
                {
                    "username": username or "anonymous",
                    "text": txt,
                    "published_at": c.get("dateCreated") or c.get("datePublished") or "",
                }
            )
    return comments


def fetch_and_parse_article(
    url: str,
    source_name: str = "",
    fallback_title: str = "",
    fallback_text: str = "",
    session: Optional[requests.Session] = None,
    timeout: int = 15,
) -> Dict[str, Any]:
    """
    Resolve Google News URL (if needed), fetch the article page, and extract:
      - article_url (direct publisher URL)
      - author (real journalist/author name, or None)
      - text (full article text)
      - word_count
      - published_at
      - page_comments (list of dicts if embedded)
      - fetch_ok (bool)
    """
    sess = session or requests.Session()
    resolved_url = resolve_google_news_url(url, session=sess, timeout=timeout)
    result: Dict[str, Any] = {
        "article_url": resolved_url,
        "author": None,
        "text": fallback_text,
        "word_count": len((fallback_text or "").split()),
        "published_at": None,
        "page_comments": [],
        "fetch_ok": False,
    }

    if is_google_news_url(resolved_url):
        return result

    try:
        resp = sess.get(resolved_url, headers=DEFAULT_HEADERS, timeout=timeout, allow_redirects=True)
        if resp.status_code in (401, 403):
            resp = sess.get(
                resolved_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
                timeout=timeout,
                allow_redirects=True,
            )
        if resp.url and is_valid_direct_article_url(resp.url):
            result["article_url"] = resp.url
        elif not is_valid_direct_article_url(result["article_url"]):
            result["article_url"] = None
            return result
        if not resp.ok or not resp.text or "errors.edgesuite.net" in resp.text[:1000]:
            return result

        soup = BeautifulSoup(resp.text, "html.parser")
        author = extract_author(soup, source_name=source_name)
        text, pub_at = extract_article_text(resp.text, soup=soup, fallback_text=fallback_text)
        page_comments = extract_onpage_comments(soup)

        result["author"] = author
        result["text"] = text or fallback_text or fallback_title
        result["word_count"] = len(re.findall(r"\b\w+\b", result["text"] or ""))
        result["published_at"] = pub_at
        result["page_comments"] = page_comments
        result["fetch_ok"] = True
    except Exception:
        pass

    return result
