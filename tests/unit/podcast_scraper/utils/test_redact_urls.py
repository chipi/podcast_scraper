"""redact_urls: a URL in an error message keeps its scheme, host, path and query keys, and loses
its credentials and query values (#2842)."""

import unittest

from podcast_scraper.utils.log_redaction import redact_urls


class TestRedactUrls(unittest.TestCase):
    """redact_urls: a URL in free text keeps its scheme, host, path and query keys."""

    def test_query_values_and_credentials_are_replaced(self):
        raw = "fetch https://u:p4ss@h.example:8443/a/b?token=xyz&q=&n=2#frag failed"
        self.assertEqual(
            redact_urls(raw),
            "fetch https://[REDACTED]@h.example:8443/a/b?token=[REDACTED]&q=&n=[REDACTED]#frag"
            " failed",
        )

    def test_a_url_without_query_or_credentials_is_unchanged(self):
        raw = "GET http://h.example/feed.xml: 404 (see https://docs.example/x)"
        self.assertEqual(redact_urls(raw), raw)

    def test_a_bare_query_word_is_redacted(self):
        self.assertEqual(
            redact_urls("https://h.example/x?abcdef"), "https://h.example/x?[REDACTED]"
        )
