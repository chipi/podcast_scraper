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


class TestRedactUrlsByGrammar(unittest.TestCase):
    """The userinfo runs to the last ``@`` before the host, and the query and fragment are read
    as parameters, so no part of a credential or a value is left in the text."""

    def test_a_password_with_a_parenthesis_is_redacted_whole(self):
        self.assertEqual(
            redact_urls("GET https://u:kk)kk@h.example/x failed"),
            "GET https://[REDACTED]@h.example/x failed",
        )

    def test_a_password_with_a_quote_is_redacted_whole(self):
        self.assertEqual(
            redact_urls("url 'https://u:kk'kk@h.example/x' refused"),
            "url 'https://[REDACTED]@h.example/x' refused",
        )

    def test_a_password_with_an_at_sign_is_redacted_whole(self):
        self.assertEqual(
            redact_urls("https://u:kk@kk@h.example/x"), "https://[REDACTED]@h.example/x"
        )

    def test_an_at_sign_in_the_path_is_not_userinfo(self):
        raw = "https://h.example/@user/x"
        self.assertEqual(redact_urls(raw), raw)

    def test_query_values_with_parentheses_are_redacted_whole(self):
        self.assertEqual(
            redact_urls("https://h.example/x?q=f(kkkk)&n=2 failed"),
            "https://h.example/x?q=[REDACTED]&n=[REDACTED] failed",
        )

    def test_fragment_parameters_are_redacted(self):
        self.assertEqual(
            redact_urls("https://h.example/cb#access_token=tttt&token_type=bearer"),
            "https://h.example/cb#access_token=[REDACTED]&token_type=[REDACTED]",
        )

    def test_a_hash_route_s_query_is_redacted(self):
        self.assertEqual(
            redact_urls("https://h.example/#/cb?code=kkkk"),
            "https://h.example/#/cb?code=[REDACTED]",
        )

    def test_a_quoted_url_keeps_its_closing_quote(self):
        self.assertEqual(
            redact_urls("for url: 'https://h.example/x?api_key=kkkk'"),
            "for url: 'https://h.example/x?api_key=[REDACTED]'",
        )

    def test_a_url_in_parentheses_keeps_its_closing_parenthesis(self):
        self.assertEqual(
            redact_urls("(see https://h.example/x?token=kkkk)"),
            "(see https://h.example/x?token=[REDACTED])",
        )

    def test_a_hash_route_s_bare_query_word_is_redacted(self):
        self.assertEqual(
            redact_urls("https://h.example/#/cb?kkkk"), "https://h.example/#/cb?[REDACTED]"
        )

    def test_a_balanced_parenthesis_ending_a_value_is_part_of_it(self):
        self.assertEqual(
            redact_urls("https://h.example/x?q=f(kkkk)"), "https://h.example/x?q=[REDACTED]"
        )
