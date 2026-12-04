#!/usr/bin/env python3
"""Write the fixture episodes' alternate files (``podcast:alternateEnclosure``, RFC-136; PRD-049).

The shapes the corpus feeds carry (feed scan 2026-11-30), one fixture episode each:

- ``p09_e04_low.mp3``: a 28 kbps copy of ``p09_e04`` (BizNews, The Business of Africa: a "Low
  quality" file beside the standard one). Mono, so it is smaller and audibly not the same file.
- ``p09_e03.mp4``: a video file of ``p09_e03`` (Round Table China's MP4 shape, here as an
  alternate).
- ``p09_e02.m3u8`` and its ``p09_e02_NNN.ts`` segments: an HLS video stream of ``p09_e02`` (The
  Every Podcast: ``application/x-mpegURL``, "HLS Video Stream").
- ``p09_e01.mp4``: ``p09_e01``'s only file, its enclosure (Round Table China lists only the video,
  ``video/mp4``, and no audio file). It lives here, not under ``audio/``, because it is not one.

The picture is ffmpeg's test pattern over the episode's own fixture audio, so the sound and the
transcript keep the episode's clock. Every encode is bit-exact: the same ffmpeg writes the same
bytes (checked with ffmpeg 9.0.2, 2026-11-30). The picture is given the audio's exact duration;
``-shortest`` cut at a frame that varied from run to run.

Usage: ``python scripts/tools/build_fixture_alternates.py`` (needs ffmpeg and ffprobe on PATH),
then ``python scripts/build_corpus_feeds.py``, which reads these files' sizes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
VERSION = (FIXTURES / "FIXTURES_VERSION").read_text(encoding="utf-8").strip()
AUDIO = FIXTURES / "audio" / VERSION
OUT = FIXTURES / "alternates" / VERSION

BITEXACT = ["-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact"]


def _duration(path: Path) -> str:
    return subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _video_args(source: Path) -> list[str]:
    return [
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=426x240:rate=5:duration={_duration(source)}",
        "-i",
        str(source),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-preset",
        "veryslow",
        "-crf",
        "38",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-x264-params",
        "threads=1:lookahead-threads=1",
        "-c:a",
        "aac",
        "-b:a",
        "48k",
        "-flags:v",
        "+bitexact",
        *BITEXACT,
    ]


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    _ffmpeg(
        [
            "-i",
            str(AUDIO / "p09_e04.mp3"),
            *BITEXACT,
            "-c:a",
            "libmp3lame",
            "-b:a",
            "28k",
            "-ac",
            "1",
            str(OUT / "p09_e04_low.mp3"),
        ]
    )
    for episode in ("p09_e03", "p09_e01"):
        _ffmpeg(
            [
                *_video_args(AUDIO / f"{episode}.mp3"),
                "-movflags",
                "+faststart",
                str(OUT / f"{episode}.mp4"),
            ]
        )
    for old in OUT.glob("p09_e02*"):
        old.unlink()
    _ffmpeg(
        [
            *_video_args(AUDIO / "p09_e02.mp3"),
            "-f",
            "hls",
            "-hls_time",
            "20",
            "-hls_playlist_type",
            "vod",
            "-hls_flags",
            "independent_segments",
            "-hls_segment_filename",
            str(OUT / "p09_e02_%03d.ts"),
            str(OUT / "p09_e02.m3u8"),
        ]
    )
    for path in sorted(OUT.iterdir()):
        print(f"  {path.relative_to(ROOT)}  {path.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
