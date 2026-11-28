#!/usr/bin/env python3
"""Additional unit tests for rss.downloader — patch coverage gaps.

Covers: configure_downloader, retry event counter, normalize_url,
fetch_rss_feed_url (conditional GET paths: 304 hit/miss, cache update),
http_get (streaming, malformed Content-Length), http_download_to_file
(success, failure with partial cleanup), http_head (circuit open, failure),
_open_http_request (circuit open, raise_for_status failure).
"""

from __future__ import annotations

import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx
import pytest

from podcast_scraper.rss import downloader, http_policy

pytestmark = [pytest.mark.unit]


class TestThreadClientsFollowRedirects(unittest.TestCase):
    """Both the media/generic client and the feed client MUST follow redirects.

    Regression: podcast media is served via a 302 to a signed CDN (acast sphinx.->stitcher2.,
    megaphone traffic.->CDN). The media client omitted follow_redirects (httpx defaults False), so
    EVERY such episode failed with "failed to download media" — a full-corpus download outage that
    only surfaced against live feeds, not the mocked unit tests.
    """

    def tearDown(self) -> None:
        for attr in ("client", "feed_client"):
            c = getattr(downloader._THREAD_LOCAL, attr, None)
            if c is not None:
                c.close()
                delattr(downloader._THREAD_LOCAL, attr)

    def test_media_client_follows_redirects(self) -> None:
        self.assertTrue(downloader._get_thread_request_client().follow_redirects)

    def test_feed_client_follows_redirects(self) -> None:
        self.assertTrue(downloader._get_thread_feed_request_client().follow_redirects)


class TestConfigureDownloader(unittest.TestCase):
    def tearDown(self) -> None:
        downloader.configure_downloader()

    def test_resets_retry_counter(self) -> None:
        downloader._increment_http_retry_events()
        self.assertGreater(downloader.get_http_retry_event_count(), 0)
        downloader.configure_downloader()
        self.assertEqual(downloader.get_http_retry_event_count(), 0)

    def test_applies_overrides(self) -> None:
        downloader.configure_downloader(
            http_retry_total=3,
            http_backoff_factor=0.5,
            rss_retry_total=2,
            rss_backoff_factor=0.3,
        )
        self.assertEqual(downloader._effective_http_retry_total(), 3)
        self.assertAlmostEqual(downloader._effective_http_backoff_factor(), 0.5)
        self.assertEqual(downloader._effective_rss_retry_total(), 2)
        self.assertAlmostEqual(downloader._effective_rss_backoff_factor(), 0.3)

    def test_defaults_when_none(self) -> None:
        downloader._configured_http_retry_total = None
        downloader._configured_http_backoff_factor = None
        downloader._configured_rss_retry_total = None
        downloader._configured_rss_backoff_factor = None
        self.assertEqual(
            downloader._effective_http_retry_total(),
            downloader.DEFAULT_HTTP_RETRY_TOTAL,
        )


class TestRetryEventCounter(unittest.TestCase):
    def setUp(self) -> None:
        downloader.reset_http_retry_event_counter()

    def test_increment_and_get(self) -> None:
        self.assertEqual(downloader.get_http_retry_event_count(), 0)
        downloader._increment_http_retry_events()
        downloader._increment_http_retry_events()
        self.assertEqual(downloader.get_http_retry_event_count(), 2)


class TestNormalizeUrl(unittest.TestCase):
    def test_already_normalized(self) -> None:
        url = "https://example.com/path"
        self.assertEqual(downloader.normalize_url(url), url)

    def test_encodes_spaces(self) -> None:
        result = downloader.normalize_url("https://example.com/path with spaces")
        self.assertNotIn(" ", result)


class TestHttpGetResponse(unittest.TestCase):
    def setUp(self) -> None:
        http_policy.configure_http_policy()

    def _client(self, send: object) -> Mock:
        client = Mock(spec=httpx.Client)
        client.build_request.side_effect = lambda method, url, headers=None, timeout=None: (
            httpx.Request(method, url, headers=headers or {})
        )
        client.send.side_effect = send
        return client

    @patch("podcast_scraper.rss.downloader._get_thread_request_client")
    def test_any_status_comes_back_with_the_validators_sent(self, mock_client_fn: Mock) -> None:
        sent: list[httpx.Request] = []

        def send(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(304, request=request)

        mock_client_fn.return_value = self._client(send)
        resp = downloader.http_get_response(
            "https://news.example/a", "ua", 30, extra_headers={"If-None-Match": '"v1"'}
        )
        assert resp is not None and resp.status_code == 304
        assert sent[0].headers["If-None-Match"] == '"v1"'
        assert sent[0].headers["User-Agent"] == "ua"

    @patch("podcast_scraper.rss.downloader._get_thread_request_client")
    def test_unreachable_is_none_and_any_status_keeps_its_old_shape(
        self, mock_client_fn: Mock
    ) -> None:
        mock_client_fn.return_value = self._client(httpx.ConnectTimeout("slow"))
        assert downloader.http_get_response("https://news.example/a", "ua", 30) is None
        assert downloader.http_get_any_status("https://news.example/a", "ua", 30) == (0, b"")

    @patch("podcast_scraper.rss.downloader._get_thread_request_client")
    def test_an_ssrf_target_is_refused_without_a_request(self, mock_client_fn: Mock) -> None:
        url = "http://169.254.169.254/latest/meta-data/"
        assert downloader.http_get_response(url, "ua", 30) is None
        mock_client_fn.assert_not_called()


class TestHttpHead(unittest.TestCase):
    def setUp(self) -> None:
        http_policy.configure_http_policy()

    @patch("podcast_scraper.rss.downloader._get_thread_request_client")
    def test_success(self, mock_client_fn: Mock) -> None:
        mock_resp = httpx.Response(
            200,
            headers={"Content-Length": "1024"},
            request=httpx.Request("HEAD", "https://cdn.example/ep.mp3"),
        )
        mock_client = Mock(spec=httpx.Client)
        mock_client.build_request.side_effect = (
            lambda method, url, headers=None, timeout=None: httpx.Request(
                method, url, headers=headers or {}
            )
        )
        mock_client.send.return_value = mock_resp
        mock_client_fn.return_value = mock_client
        result = downloader.http_head("https://cdn.example/ep.mp3", "ua", 30)
        self.assertIsNotNone(result)

    @patch("podcast_scraper.rss.downloader._get_thread_request_client")
    def test_request_exception(self, mock_client_fn: Mock) -> None:
        mock_client = Mock(spec=httpx.Client)
        mock_client.build_request.side_effect = (
            lambda method, url, headers=None, timeout=None: httpx.Request(
                method, url, headers=headers or {}
            )
        )
        mock_client.send.side_effect = httpx.ConnectError("fail")
        mock_client_fn.return_value = mock_client
        result = downloader.http_head("https://cdn.example/ep.mp3", "ua", 30)
        self.assertIsNone(result)

    def test_circuit_open_returns_none(self) -> None:
        http_policy.configure_http_policy(circuit_breaker_enabled=True)
        cb = http_policy._STATE.circuit
        assert cb is not None
        url = "https://cdn.example/ep.mp3"
        for _ in range(5):
            cb.record_failure(url, 500)
        result = downloader.http_head(url, "ua", 30)
        self.assertIsNone(result)
        http_policy.configure_http_policy()


class TestOpenHttpRequest(unittest.TestCase):
    def setUp(self) -> None:
        http_policy.configure_http_policy()

    def test_circuit_open_returns_none(self) -> None:
        http_policy.configure_http_policy(circuit_breaker_enabled=True)
        cb = http_policy._STATE.circuit
        assert cb is not None
        url = "https://cdn.example/ep.mp3"
        for _ in range(5):
            cb.record_failure(url, 500)
        result = downloader._open_http_request(url, "ua", 30)
        self.assertIsNone(result)
        http_policy.configure_http_policy()

    @patch("podcast_scraper.rss.downloader._get_thread_request_client")
    def test_raise_for_status_failure_records_circuit(self, mock_client_fn: Mock) -> None:
        http_policy.configure_http_policy(circuit_breaker_enabled=True)
        err_resp = httpx.Response(503, request=httpx.Request("GET", "https://cdn.example/ep.mp3"))
        mock_client = Mock(spec=httpx.Client)
        mock_client.build_request.side_effect = (
            lambda method, url, headers=None, timeout=None: httpx.Request(
                method, url, headers=headers or {}
            )
        )
        mock_client.send.return_value = err_resp
        mock_client_fn.return_value = mock_client
        result = downloader._open_http_request("https://cdn.example/ep.mp3", "ua", 30)
        self.assertIsNone(result)
        http_policy.configure_http_policy()

    @patch("podcast_scraper.rss.downloader._get_thread_request_client")
    def test_connection_error_records_zero_status(self, mock_client_fn: Mock) -> None:
        http_policy.configure_http_policy(circuit_breaker_enabled=True)
        mock_client = Mock(spec=httpx.Client)
        mock_client.build_request.side_effect = (
            lambda method, url, headers=None, timeout=None: httpx.Request(
                method, url, headers=headers or {}
            )
        )
        mock_client.send.side_effect = httpx.ConnectError("fail")
        mock_client_fn.return_value = mock_client
        result = downloader._open_http_request("https://cdn.example/ep.mp3", "ua", 30)
        self.assertIsNone(result)
        http_policy.configure_http_policy()

    @patch("podcast_scraper.rss.downloader._get_thread_request_client")
    def test_304_with_accept_not_modified(self, mock_client_fn: Mock) -> None:
        mock_resp = httpx.Response(304, request=httpx.Request("GET", "https://cdn.example/rss"))
        mock_client = Mock(spec=httpx.Client)
        mock_client.build_request.side_effect = (
            lambda method, url, headers=None, timeout=None: httpx.Request(
                method, url, headers=headers or {}
            )
        )
        mock_client.send.return_value = mock_resp
        mock_client_fn.return_value = mock_client
        result = downloader._open_http_request(
            "https://cdn.example/rss", "ua", 30, accept_not_modified=True
        )
        assert result is not None
        self.assertEqual(result.status_code, 304)


class TestFetchRssFeedUrl(unittest.TestCase):
    def setUp(self) -> None:
        http_policy.configure_http_policy()

    def tearDown(self) -> None:
        http_policy.configure_http_policy()

    @patch("podcast_scraper.rss.downloader._open_http_request")
    def test_returns_none_when_open_fails(self, mock_open: Mock) -> None:
        mock_open.return_value = None
        result = downloader.fetch_rss_feed_url("https://f.example/rss", "ua", 30)
        self.assertIsNone(result)

    @patch("podcast_scraper.rss.downloader._open_http_request")
    @patch("podcast_scraper.rss.downloader._get_thread_feed_request_client")
    def test_304_with_cached_body(self, mock_sess: Mock, mock_open: Mock) -> None:
        with TemporaryDirectory() as tmp:
            http_policy.configure_http_policy(rss_conditional_get=True, rss_cache_dir=tmp)
            cond = http_policy._STATE.conditional
            assert cond is not None
            url = "https://f.example/rss"
            cond.update_from_success(url, '"e"', "lm", b"<rss>cached</rss>")

            mock_resp = httpx.Response(304, request=httpx.Request("GET", url))
            mock_open.return_value = mock_resp

            result = downloader.fetch_rss_feed_url(url, "ua", 30)
            assert result is not None
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.content, b"<rss>cached</rss>")

    @patch("podcast_scraper.rss.downloader._open_http_request")
    @patch("podcast_scraper.rss.downloader._get_thread_feed_request_client")
    def test_304_without_cached_body_returns_none(self, mock_sess: Mock, mock_open: Mock) -> None:
        with TemporaryDirectory() as tmp:
            http_policy.configure_http_policy(rss_conditional_get=True, rss_cache_dir=tmp)
            mock_resp = httpx.Response(304, request=httpx.Request("GET", "https://f.example/rss"))
            mock_open.return_value = mock_resp

            result = downloader.fetch_rss_feed_url("https://f.example/rss", "ua", 30)
            self.assertIsNone(result)

    @patch("podcast_scraper.rss.downloader._open_http_request")
    @patch("podcast_scraper.rss.downloader._get_thread_feed_request_client")
    def test_200_updates_cache(self, mock_sess: Mock, mock_open: Mock) -> None:
        with TemporaryDirectory() as tmp:
            http_policy.configure_http_policy(rss_conditional_get=True, rss_cache_dir=tmp)
            mock_resp = httpx.Response(
                200,
                content=b"<rss>new</rss>",
                headers={
                    "ETag": '"new-etag"',
                    "Last-Modified": "Mon, 01 Jan 2025 00:00:00 GMT",
                },
                request=httpx.Request("GET", "https://f.example/rss"),
            )
            mock_open.return_value = mock_resp

            result = downloader.fetch_rss_feed_url("https://f.example/rss", "ua", 30)
            self.assertIsNotNone(result)
            cond = http_policy._STATE.conditional
            assert cond is not None
            h = cond.conditional_headers("https://f.example/rss")
            self.assertIn("If-None-Match", h)


class TestHttpGet(unittest.TestCase):
    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_returns_none_on_no_response(self, mock_fetch: Mock) -> None:
        mock_fetch.return_value = None
        data, ctype = downloader.http_get("https://x.example/t", "ua", 30)
        self.assertIsNone(data)
        self.assertIsNone(ctype)

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_returns_body_and_content_type(self, mock_fetch: Mock) -> None:
        mock_resp = httpx.Response(
            200,
            content=b"hello",
            headers={"Content-Type": "text/plain", "Content-Length": "5"},
            request=httpx.Request("GET", "https://x.example/t"),
        )
        mock_fetch.return_value = mock_resp
        data, ctype = downloader.http_get("https://x.example/t", "ua", 30)
        self.assertEqual(data, b"hello")
        self.assertEqual(ctype, "text/plain")

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_malformed_content_length(self, mock_fetch: Mock) -> None:
        mock_resp = httpx.Response(
            200,
            content=b"data",
            headers={"Content-Type": "text/plain", "Content-Length": "not-a-number"},
            request=httpx.Request("GET", "https://x.example/t"),
        )
        mock_fetch.return_value = mock_resp
        data, ctype = downloader.http_get("https://x.example/t", "ua", 30)
        self.assertEqual(data, b"data")

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_read_error_returns_none(self, mock_fetch: Mock) -> None:
        mock_resp = Mock(spec=httpx.Response)
        mock_resp.headers = httpx.Headers({"Content-Type": "text/plain"})
        mock_resp.iter_bytes.side_effect = httpx.ConnectError("fail")
        mock_resp.close = Mock()
        mock_fetch.return_value = mock_resp
        data, ctype = downloader.http_get("https://x.example/t", "ua", 30)
        self.assertIsNone(data)


class TestHttpDownloadToFile(unittest.TestCase):
    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_no_response_returns_false(self, mock_fetch: Mock) -> None:
        mock_fetch.return_value = None
        ok, size = downloader.http_download_to_file(
            "https://x.example/ep.mp3", "ua", 30, "/tmp/out.mp3"
        )
        self.assertFalse(ok)
        self.assertEqual(size, 0)

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_success_writes_file(self, mock_fetch: Mock) -> None:
        with TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "ep.mp3")
            mock_resp = httpx.Response(
                200,
                content=b"audio",
                headers={"Content-Length": "5"},
                request=httpx.Request("GET", "https://x.example/ep.mp3"),
            )
            mock_fetch.return_value = mock_resp
            ok, size = downloader.http_download_to_file(
                "https://x.example/ep.mp3", "ua", 30, out_path
            )
            self.assertTrue(ok)
            self.assertEqual(size, 5)
            with open(out_path, "rb") as f:
                self.assertEqual(f.read(), b"audio")

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_write_error_removes_partial(self, mock_fetch: Mock) -> None:
        with TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "ep.mp3")
            mock_resp = Mock(spec=httpx.Response)
            mock_resp.headers = httpx.Headers({})
            mock_resp.iter_bytes.side_effect = OSError("disk full")
            mock_resp.close = Mock()
            mock_fetch.return_value = mock_resp
            ok, size = downloader.http_download_to_file(
                "https://x.example/ep.mp3", "ua", 30, out_path
            )
            self.assertFalse(ok)
            self.assertFalse(os.path.exists(out_path))

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_malformed_content_length(self, mock_fetch: Mock) -> None:
        with TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "ep.mp3")
            mock_resp = httpx.Response(
                200,
                content=b"data",
                headers={"Content-Length": "bad"},
                request=httpx.Request("GET", "https://x.example/ep.mp3"),
            )
            mock_fetch.return_value = mock_resp
            ok, size = downloader.http_download_to_file(
                "https://x.example/ep.mp3", "ua", 30, out_path
            )
            self.assertTrue(ok)
            self.assertEqual(size, 4)


class TestSyntheticRssResponse(unittest.TestCase):
    def test_builds_200_response(self) -> None:
        resp = downloader._synthetic_rss_response("https://f.example/rss", b"<rss></rss>")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.content, b"<rss></rss>")
        self.assertEqual(str(resp.url), "https://f.example/rss")
        self.assertIn("Content-Type", resp.headers)


def test_rss_feed_client_follows_redirects() -> None:
    """A moved-but-live feed (301 rss.->feeds.) must still fetch — the RSS feed client
    follows redirects (httpx defaults to False, which turned a redirect into a hard failure)."""
    from podcast_scraper.rss import downloader as d

    # fresh thread-local client so the test isn't affected by a prior cached one
    if hasattr(d._THREAD_LOCAL, "feed_client"):
        delattr(d._THREAD_LOCAL, "feed_client")
    client = d._get_thread_feed_request_client()
    try:
        assert client.follow_redirects is True
    finally:
        client.close()
        if hasattr(d._THREAD_LOCAL, "feed_client"):
            delattr(d._THREAD_LOCAL, "feed_client")


class TestContentLengthGuard(unittest.TestCase):
    """#1834 follow-up: a download that delivers fewer bytes than Content-Length is a FAILURE.

    The 2026-08-25 batch produced 5 truncated local files whose downloads returned success —
    the header was read for the progress bar and never compared. A truncated 'success' flows
    into ASR and yields a silently incomplete transcript, which is the most expensive kind of
    wrong. Short delivery must fail loudly, remove the partial, and let the caller's retry
    ladder do its job.
    """

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_short_delivery_fails_and_removes_partial(self, mock_fetch: Mock) -> None:
        with TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "ep.mp3")
            mock_resp = httpx.Response(
                200,
                content=b"only-half",  # 9 bytes delivered
                headers={"Content-Length": "1000"},  # 1000 promised
                request=httpx.Request("GET", "https://x.example/ep.mp3"),
            )
            mock_fetch.return_value = mock_resp
            ok, size = downloader.http_download_to_file(
                "https://x.example/ep.mp3", "ua", 30, out_path
            )
            self.assertFalse(ok, "a truncated delivery was reported as download success")
            self.assertEqual(size, 0)
            self.assertFalse(
                os.path.exists(out_path), "the truncated partial was left for ASR to eat"
            )

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_exact_delivery_still_succeeds(self, mock_fetch: Mock) -> None:
        with TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "ep.mp3")
            mock_resp = httpx.Response(
                200,
                content=b"12345",
                headers={"Content-Length": "5"},
                request=httpx.Request("GET", "https://x.example/ep.mp3"),
            )
            mock_fetch.return_value = mock_resp
            ok, size = downloader.http_download_to_file(
                "https://x.example/ep.mp3", "ua", 30, out_path
            )
            self.assertTrue(ok)
            self.assertEqual(size, 5)

    @patch("podcast_scraper.rss.downloader.fetch_url")
    def test_no_header_keeps_previous_behaviour(self, mock_fetch: Mock) -> None:
        """No Content-Length = nothing to verify against — bytes written, success (unchanged)."""
        with TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "ep.mp3")
            mock_resp = httpx.Response(
                200,
                content=b"data-without-length",
                request=httpx.Request("GET", "https://x.example/ep.mp3"),
            )
            mock_resp.headers.pop("Content-Length", None)
            mock_fetch.return_value = mock_resp
            ok, size = downloader.http_download_to_file(
                "https://x.example/ep.mp3", "ua", 30, out_path
            )
            self.assertTrue(ok)
            self.assertEqual(size, len(b"data-without-length"))


def _client_answering(answer: object) -> Mock:
    client = Mock(spec=httpx.Client)
    client.build_request.side_effect = lambda method, url, headers=None, timeout=None: (
        httpx.Request(method, url, headers=headers or {})
    )
    if isinstance(answer, Exception):
        client.send.side_effect = answer
    else:
        client.send.return_value = answer
    return client


@pytest.mark.parametrize(
    "answer, status, transient",
    [
        (httpx.Response(404, request=httpx.Request("GET", "https://x.example/a")), 404, False),
        (httpx.Response(503, request=httpx.Request("GET", "https://x.example/a")), 503, True),
        (httpx.ConnectError("refused"), downloader.FAILURE_UNREACHABLE, True),
    ],
)
def test_fetch_url_hands_back_a_failed_requests_status(
    answer: object, status: int, transient: bool
) -> None:
    """``fetch_url(failure=[])``: what the news fetch classifies with ``is_transient_failure``."""
    http_policy.configure_http_policy()
    failure: list = []
    with patch.object(
        downloader, "_get_thread_request_client", return_value=_client_answering(answer)
    ):
        assert downloader.fetch_url("https://x.example/a", "ua", 5, failure=failure) is None
    assert failure == [status]
    assert downloader.is_transient_failure(status) is transient


def test_fetch_url_hands_back_an_open_circuit_and_a_refused_target() -> None:
    http_policy.configure_http_policy(circuit_breaker_enabled=True)
    try:
        cb = http_policy._STATE.circuit
        assert cb is not None
        for _ in range(5):
            cb.record_failure("https://x.example/a", 500)
        failure: list = []
        assert downloader.fetch_url("https://x.example/a", "ua", 5, failure=failure) is None
        assert failure == [downloader.FAILURE_CIRCUIT_OPEN]
        assert downloader.is_transient_failure(downloader.FAILURE_CIRCUIT_OPEN)
    finally:
        http_policy.configure_http_policy()
    refused: list = []
    assert downloader.fetch_url("http://169.254.169.254/x", "ua", 5, failure=refused) is None
    assert refused == [downloader.FAILURE_REFUSED]
    assert not downloader.is_transient_failure(downloader.FAILURE_REFUSED)


def test_a_successful_fetch_hands_back_nothing() -> None:
    http_policy.configure_http_policy()
    ok = httpx.Response(200, request=httpx.Request("GET", "https://x.example/a"))
    failure: list = []
    with patch.object(downloader, "_get_thread_request_client", return_value=_client_answering(ok)):
        assert downloader.fetch_url("https://x.example/a", "ua", 5, failure=failure) is ok
    assert failure == []
