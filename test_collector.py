import sqlite3
import tempfile
import unittest
from pathlib import Path

from bs4 import BeautifulSoup

from article_extractor import (
    _decode_legacy_gnews_token,
    extract_article_text,
    extract_author,
    extract_onpage_comments,
    is_real_person_name,
    is_valid_direct_article_url,
)
from jk_collector import (
    RISK_KEYWORDS,
    _normalize_published_date,
    _parse_youtube_initial_data,
    _tweets_from_apify_items,
    build_dashboard_dataframe,
    is_relevant_to_jk_cement,
)
from sentiment_analyzer import analyze_sentiment


class TestArticleExtractor(unittest.TestCase):
    def test_extract_author_from_json_ld_skips_generic_source(self):
        html = """
        <html><head>
        <meta name="author" content="Economic Times">
        <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@type": "NewsArticle",
          "author": [{"@type": "Person", "name": "Raghavendra Kamath"}],
          "articleBody": "JK Cement reported a 24 percent jump in quarterly revenue driven by strong demand across northern markets and higher capacity utilization across its plants."
        }
        </script>
        </head><body></body></html>
        """
        soup = BeautifulSoup(html, "html.parser")
        self.assertEqual(extract_author(soup, source_name="Economic Times"), "Raghavendra Kamath")
        body, _ = extract_article_text(html, soup=soup)
        self.assertIn("24 percent jump in quarterly revenue", body)

    def test_extract_author_from_byline_html(self):
        html = """
        <html><body>
          <div class="story-byline">By Swaraj Singh Dhanjal | Mumbai</div>
          <article>
            <p>JK Cement has commissioned its two MTPA clinker grinding unit in Prayagraj to expand market reach.</p>
            <p>The company continues to invest in green power and paint diversification.</p>
          </article>
        </body></html>
        """
        soup = BeautifulSoup(html, "html.parser")
        self.assertEqual(extract_author(soup, source_name="Mint"), "Swaraj Singh Dhanjal")
        body, _ = extract_article_text(html, soup=soup)
        self.assertIn("Prayagraj", body)

    def test_extract_onpage_comments(self):
        html = """
        <html><head>
        <script type="application/ld+json">
        {
          "@type": "NewsArticle",
          "comment": [
            {"@type": "Comment", "author": {"name": "investor_raj"}, "text": "Great expansion news for long term!", "dateCreated": "2026-10-01"}
          ]
        }
        </script>
        </head><body></body></html>
        """
        soup = BeautifulSoup(html, "html.parser")
        comments = extract_onpage_comments(soup)
        self.assertEqual(len(comments), 1)
        self.assertEqual(comments[0]["username"], "investor_raj")

    def test_legacy_google_news_decode(self):
        import base64

        payload = b"\x08\x13\x22https://www.livemint.com/companies/jk-cement-news.html\xd2\x01\x00"
        token = base64.urlsafe_b64encode(payload).decode().rstrip("=")
        self.assertEqual(
            _decode_legacy_gnews_token(token),
            "https://www.livemint.com/companies/jk-cement-news.html",
        )

    def test_next_data_and_ignores_corporate_twitter_handle(self):
        html = """
        <html><head>
        <meta name="twitter:creator" content="@moneycontrolcom">
        <script id="__NEXT_DATA__" type="application/json">
        {
          "props": {
            "pageProps": {
              "story": {
                "authors": [{"name": "Ananya Roy"}],
                "storyBody": "<p>JK Cement expanded grinding capacity and lowered power costs through solar sourcing in Q2.</p><p>Analysts expect steady volume growth across northern and central regions during the upcoming quarter.</p>"
              }
            }
          }
        }
        </script>
        </head><body></body></html>
        """
        soup = BeautifulSoup(html, "html.parser")
        self.assertEqual(extract_author(soup, source_name="Moneycontrol"), "Ananya Roy")
        body, _ = extract_article_text(html, soup=soup)
        self.assertIn("lowered power costs", body)

    def test_rejects_company_bureau_and_organization_authors(self):
        html = """
        <html><head>
        <meta name="author" content="PTI">
        <script type="application/ld+json">
        {"@type": "NewsArticle", "author": {"@type": "Organization", "name": "Livemint"}}
        </script>
        </head><body>
          <div class="byline">By Our Bureau</div>
        </body></html>
        """
        soup = BeautifulSoup(html, "html.parser")
        self.assertIsNone(extract_author(soup, source_name="Mint"))
        self.assertFalse(is_real_person_name("Moneycontrol News", "Moneycontrol"))
        self.assertFalse(is_real_person_name("Alpha Desk", "Moneycontrol"))
        self.assertFalse(is_real_person_name("Press Trust of India", "Business Standard"))
        self.assertFalse(is_real_person_name("www.ETBrandEquity.com", "ETBrandEquity"))
        self.assertFalse(is_real_person_name("IDBI Capital", "NDTV Profit"))
        self.assertFalse(is_real_person_name("ICICI Securities", "Financial Express"))
        self.assertFalse(is_real_person_name("Motilal Oswal Financial Services", "NDTV Profit"))
        self.assertFalse(is_real_person_name("Load More", "Business Standard"))
        self.assertFalse(is_real_person_name("business_today", "Business Today"))
        self.assertFalse(is_real_person_name("TNN", "Times of India"))
        self.assertFalse(is_real_person_name("Goodreturn", "Goodreturns"))
        self.assertTrue(is_real_person_name("Mohammed Uzair Shaikh", "NDTV Profit"))


class TestSentimentAnalyzer(unittest.TestCase):
    def test_positive_negative_neutral(self):
        pos = analyze_sentiment("JK Cement delivered strong profit growth and a major expansion milestone.")
        self.assertEqual(pos["sentiment"], "positive")
        self.assertGreater(pos["sentiment_score"], 0.05)

        neg = analyze_sentiment("JK Cement shares plunged after weak margins and a steep quarterly loss.")
        self.assertEqual(neg["sentiment"], "negative")
        self.assertLess(neg["sentiment_score"], -0.05)

        neu = analyze_sentiment("JK Cement announced its board meeting schedule for Tuesday.")
        self.assertEqual(neu["sentiment"], "neutral")

    def test_negation_flips_polarity(self):
        res = analyze_sentiment("The quarterly results were not good and showed no growth.")
        self.assertEqual(res["sentiment"], "negative")

    def test_word_count(self):
        res = analyze_sentiment("JK Cement invests in solar power.")
        self.assertEqual(res["word_count"], 6)

    def test_risk_keywords_score_negative(self):
        for word in ("cheap", "suicide", "crime", "default"):
            res = analyze_sentiment(f"Report mentions {word} involving a contractor.")
            self.assertEqual(res["sentiment"], "negative", f"Expected negative for {word}")
            self.assertIn(word, res["negative_words"])

    def test_publisher_suffix_does_not_bias_sentiment(self):
        res = analyze_sentiment(
            "JK Cement schedules board meeting for Tuesday - NDTV Profit",
            title="JK Cement schedules board meeting for Tuesday - NDTV Profit",
        )
        self.assertEqual(res["sentiment"], "neutral")

    def test_positive_negative_neutral_words_extracted(self):
        res = analyze_sentiment(
            "JK Cement reported strong profit growth in Q2, however margin contracted on higher debt."
        )
        self.assertIn("strong", res["positive_words"])
        self.assertIn("profit", res["positive_words"])
        self.assertIn("growth", res["positive_words"])
        self.assertIn("contracted", res["negative_words"])
        self.assertIn("debt", res["negative_words"])
        self.assertIn("cement", res["neutral_words"])
        self.assertGreaterEqual(res["positive_word_count"], 3)
        self.assertGreaterEqual(res["negative_word_count"], 2)
        self.assertGreaterEqual(res["neutral_word_count"], 2)


class TestSocialParsers(unittest.TestCase):
    def test_parse_youtube_initial_data(self):
        fake_html = (
            '<html><script>var ytInitialData = {"contents":{"videoRenderer":{'
            '"videoId":"abc123",'
            '"title":{"runs":[{"text":"JK Cement Q2 Review"}]},'
            '"ownerText":{"runs":[{"text":"Ankit Sharma","navigationEndpoint":{"commandMetadata":{"webCommandMetadata":{"url":"/@ankit"}}}}]},'
            '"publishedTimeText":{"simpleText":"2 days ago"},'
            '"detailedMetadataSnippets":[{"snippetText":{"runs":[{"text":"Strong profit growth in Q2."}]}}]'
            '}}};</script></html>'
        )
        items = _parse_youtube_initial_data(fake_html, "JK Cement", "JK Cement (parent)")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["source_name"], "YouTube")
        self.assertEqual(items[0]["username"], "Ankit Sharma")
        self.assertEqual(items[0]["sentiment"], "positive")

    def test_dashboard_date_and_dataframe_normalization(self):
        import pandas as pd

        self.assertEqual(_normalize_published_date("Sun, 22 Nov 2020 22:45:00 GMT"), "2020-11-22")
        self.assertEqual(_normalize_published_date("2026-11-19T16:14:13Z"), "2026-11-19")
        self.assertEqual(
            _normalize_published_date("2 days ago", collected_at="2026-11-30T10:00:00"),
            "2026-11-28",
        )
        df = pd.DataFrame(
            [
                {
                    "id": "1",
                    "source_name": "NDTV Profit",
                    "source_type": "news",
                    "record_type": "article",
                    "entity": "JK Cement (parent)",
                    "matched_keyword": "JK Cement",
                    "username": None,
                    "author_handle": "NDTV Profit",
                    "published_at": "Sat, 28 Nov 2026 10:19:34 GMT",
                    "collected_at": "2026-11-30T10:00:00",
                    "title": "JK Cement Test",
                    "text": "JK Cement test article body",
                    "word_count": 3,
                    "sentiment": "neutral",
                    "sentiment_score": 0.0,
                    "sentiment_pos": 0.0,
                    "sentiment_neg": 0.0,
                    "sentiment_neu": 1.0,
                    "positive_words": "",
                    "negative_words": "",
                    "neutral_words": "test, article, body",
                    "positive_word_count": 0,
                    "negative_word_count": 0,
                    "neutral_word_count": 3,
                    "likes": None,
                    "shares": None,
                    "comments_count": None,
                    "url": "https://news.google.com/rss/1",
                    "article_url": "https://www.ndtvprofit.com/test",
                    "language": "en",
                    "parent_id": None,
                }
            ]
        )
        dash = build_dashboard_dataframe(df)
        self.assertEqual(dash.loc[0, "published_date"], "2026-11-28")
        self.assertEqual(dash.loc[0, "published_year_month"], "2026-11")
        self.assertFalse(bool(dash.loc[0, "has_person_author"]))
        self.assertEqual(dash.loc[0, "author_display"], "NDTV Profit")
        self.assertEqual(dash.loc[0, "final_url"], "https://www.ndtvprofit.com/test")
        self.assertEqual(int(dash.loc[0, "likes"]), 0)
        self.assertTrue(is_valid_direct_article_url("https://www.ndtvprofit.com/test"))
        self.assertFalse(is_valid_direct_article_url("https://www.ndtvprofit.com/"))
        self.assertFalse(is_valid_direct_article_url("https://news.google.com/rss/articles/CBMi123"))
        self.assertFalse(is_valid_direct_article_url("https://www.google.com/sorry/index?continue=x"))
        self.assertEqual(RISK_KEYWORDS, ["cheap", "suicide", "crime", "default"])

    def test_apify_twitter_item_parser(self):
        items = [
            {
                "id": "188990011",
                "fullText": "JK Cement default concern on contractor payment",
                "url": "https://x.com/trader_raj/status/188990011",
                "createdAt": "2026-12-02T10:00:00.000Z",
                "likeCount": 12,
                "retweetCount": 3,
                "replyCount": 1,
                "isReply": False,
                "author": {"name": "Rajesh Verma", "userName": "trader_raj"},
            }
        ]
        recs = _tweets_from_apify_items(items)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["source_name"], "Twitter (X)")
        self.assertEqual(recs[0]["username"], "Rajesh Verma")
        self.assertEqual(recs[0]["author_handle"], "@trader_raj")
        self.assertEqual(recs[0]["matched_keyword"], "JK Cement default")
        self.assertEqual(recs[0]["risk_tags"], "default")
        self.assertEqual(recs[0]["sentiment"], "negative")

    def test_risk_tags_and_entity_detection(self):
        res = analyze_sentiment("Customer complaint on Acro Paints cheap quality and contractor crime.")
        self.assertEqual(res["sentiment"], "negative")
        self.assertIn("cheap", res["risk_tags"])
        self.assertIn("crime", res["risk_tags"])
        from jk_collector import detect_entity_and_keyword

        ent, kw = detect_entity_and_keyword("Customer complaint on Acro Paints cheap quality")
        self.assertEqual(ent, "Acro Paints")
        self.assertEqual(kw, "Acro Paints")

    def test_dashboard_cleans_newlines_entities_and_filters_noise(self):
        import pandas as pd

        df = pd.DataFrame(
            [
                {
                    "id": "good1",
                    "source_name": "Twitter (X)",
                    "source_type": "social",
                    "record_type": "post",
                    "entity": "JK Cement (parent)",
                    "matched_keyword": "JK Cement",
                    "username": "Raj",
                    "author_handle": "@raj",
                    "published_at": "2026-12-03T10:00:00Z",
                    "collected_at": "2026-12-03T12:00:00",
                    "title": "",
                    "text": "Line 1\n\nLine 2 &amp;#039;JK Cement&amp;#039; strong growth",
                    "word_count": 7,
                    "sentiment": "positive",
                    "sentiment_score": 0.7,
                    "sentiment_pos": 0.4,
                    "sentiment_neg": 0.0,
                    "sentiment_neu": 0.6,
                    "positive_words": "strong, growth",
                    "negative_words": "",
                    "neutral_words": "jk, cement",
                    "positive_word_count": 2,
                    "negative_word_count": 0,
                    "neutral_word_count": 2,
                    "risk_tags": "",
                    "likes": 5,
                    "shares": 1,
                    "comments_count": 0,
                    "url": "https://x.com/raj/status/1",
                    "article_url": None,
                    "language": "en",
                    "parent_id": None,
                },
                {
                    "id": "noise1",
                    "source_name": "NDTV Profit",
                    "source_type": "news",
                    "record_type": "article",
                    "entity": "JK Cement (parent)",
                    "matched_keyword": "JK Cement",
                    "username": None,
                    "author_handle": "NDTV Profit",
                    "published_at": "2026-12-02T10:00:00Z",
                    "collected_at": "2026-12-03T12:00:00",
                    "title": "Dia Mirza firecracker appeal",
                    "text": "Bombay High Court heard the Dia Mirza petition.",
                    "word_count": 8,
                    "sentiment": "neutral",
                    "sentiment_score": 0.0,
                    "sentiment_pos": 0.0,
                    "sentiment_neg": 0.0,
                    "sentiment_neu": 1.0,
                    "positive_words": "",
                    "negative_words": "",
                    "neutral_words": "bombay",
                    "positive_word_count": 0,
                    "negative_word_count": 0,
                    "neutral_word_count": 1,
                    "risk_tags": "",
                    "likes": 0,
                    "shares": 0,
                    "comments_count": 0,
                    "url": "https://www.ndtvprofit.com/dia-mirza-123",
                    "article_url": "https://www.ndtvprofit.com/dia-mirza-123",
                    "language": "en",
                    "parent_id": None,
                },
            ]
        )
        dash = build_dashboard_dataframe(df)
        self.assertEqual(len(dash), 1)
        self.assertNotIn("\n", dash.loc[0, "text"])
        self.assertNotIn("&#039;", dash.loc[0, "text"])
        self.assertIn("'JK Cement'", dash.loc[0, "text"])
        self.assertTrue(bool(dash.loc[0, "title"]))
        self.assertFalse(is_relevant_to_jk_cement("JK Lakshmi Cement Q2 results", "JK Lakshmi Cement posted profit"))
        self.assertTrue(is_relevant_to_jk_cement("J. K. Cement shares rise", "J. K. Cement posted profit"))


if __name__ == "__main__":
    unittest.main()
