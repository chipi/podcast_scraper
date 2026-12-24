"""Tiny HTTP helper. ``httpx`` is imported lazily so the package imports without it."""

from __future__ import annotations

from typing import Any, Mapping, Optional


def get_json(
    url: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    params: Optional[Mapping[str, Any]] = None,
    auth: Optional[tuple[str, str]] = None,
    timeout: float = 10.0,
) -> Any:
    """GET *url* and return parsed JSON; raise on a non-2xx response or transport error.

    ``auth`` is a ``(username, password)`` pair for HTTP Basic (Grafana Cloud Loki query API);
    bearer-token APIs (GitHub/Sentry/Grafana alerting) pass an ``Authorization`` header instead.
    """
    import httpx

    resp = httpx.get(
        url,
        headers=dict(headers or {}),
        params=dict(params or {}),
        auth=auth,
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


#: Bytes read from one NDJSON reply, then the stream is closed. 4 MiB is about 20 times a 200-row
#: span drill-down of ordinary rows. The read asks for ``identity`` encoding, so a chunk is what
#: came off the socket (httpx reads up to 64 KiB) and the process holds this plus one chunk plus one
#: line. A server that gzips anyway breaks that: httpx decodes a whole chunk before the cap is
#: checked, and a repetitive 64 KiB chunk decodes to tens of MB. (player-obs-1 was OOM-killed on a
#: 145 MB reply, 2026-12-24.)
NDJSON_MAX_BYTES = 4 * 1024 * 1024
#: A line longer than this is not parsed. Prod's longest span row held a 252,885-character
#: ``db.statement``, so this is twice that: only a row far beyond anything seen is skipped.
NDJSON_MAX_LINE_BYTES = 512 * 1024


class NdjsonRows(list):
    """The rows :func:`get_ndjson` read, plus what it left out.

    A plain ``list`` to every caller that only wants the rows. ``left_out`` counts lines that are
    not in the list: too long to parse, malformed, or cut off by the byte cap. ``capped`` says the
    byte cap was hit, so lines after the cut were never read and are not in ``left_out``.
    """

    left_out: int = 0
    capped: bool = False


def get_ndjson(
    url: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    params: Optional[Mapping[str, Any]] = None,
    timeout: float = 10.0,
    max_bytes: int = NDJSON_MAX_BYTES,
    max_line_bytes: int = NDJSON_MAX_LINE_BYTES,
) -> NdjsonRows:
    """GET *url* and parse a newline-delimited JSON body into a list of objects, in bounded memory.

    VictoriaLogs' LogsQL endpoint streams one JSON object per line (not a single document), so
    the ordinary :func:`get_json` can't parse it. The reply is streamed: reading stops after
    ``max_bytes``, a line over ``max_line_bytes`` is dropped without being buffered, and
    ``Accept-Encoding: identity`` keeps the server from gzipping it. Blank lines are skipped; a
    malformed line is left out rather than failing the whole response. See :class:`NdjsonRows`.

    ``timeout`` is a deadline for the whole call, and the connect, read and pool waits are each
    set to it. The deadline is looked at when a chunk arrives, never while waiting for one, so a
    server that sends a chunk just inside every wait ends the call at most one wait late: after
    less than ``2 * timeout`` in all. A caller that shares one deadline across calls gets that
    overrun once, because the next call starts with nothing left and is refused.
    """
    import json as _json
    import time

    import httpx

    out = NdjsonRows()
    deadline = time.monotonic() + timeout
    buf = bytearray()
    skipping = False
    read = 0

    def _take(line: bytes) -> None:
        line = line.strip()
        if not line:
            return
        try:
            out.append(_json.loads(line))
        except ValueError:
            out.left_out += 1

    waits = httpx.Timeout(connect=timeout, read=timeout, write=timeout, pool=timeout)
    with httpx.stream(
        "GET",
        url,
        headers={**dict(headers or {}), "Accept-Encoding": "identity"},
        params=dict(params or {}),
        timeout=waits,
    ) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_bytes():
            if time.monotonic() > deadline:
                raise TimeoutError(f"reading {url} took longer than {timeout}s")
            if len(chunk) > max_bytes - read:
                chunk = chunk[: max_bytes - read]
                out.capped = True
            read += len(chunk)
            start = 0
            while True:
                nl = chunk.find(b"\n", start)
                piece = chunk[start:] if nl < 0 else chunk[start:nl]
                if not skipping:
                    buf += piece
                    if len(buf) > max_line_bytes:
                        buf.clear()
                        skipping = True
                if nl < 0:
                    break
                if skipping:
                    out.left_out += 1
                    skipping = False
                else:
                    _take(bytes(buf))
                buf.clear()
                start = nl + 1
            if out.capped:
                break
    if skipping or (out.capped and buf):
        out.left_out += 1
    elif buf:
        _take(bytes(buf))
    return out


def post_json(
    url: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    params: Optional[Mapping[str, Any]] = None,
    json: Optional[Mapping[str, Any]] = None,
    auth: Optional[tuple[str, str]] = None,
    timeout: float = 10.0,
) -> Any:
    """POST *url* with optional JSON body; return parsed JSON; raise on transport/HTTP error."""
    import httpx

    resp = httpx.post(
        url,
        headers=dict(headers or {}),
        params=dict(params or {}),
        json=dict(json) if json is not None else None,
        auth=auth,
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()
