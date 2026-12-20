# Data Models

Data models used throughout the `podcast_scraper` codebase.

## Overview

The `models` module defines core data structures:

- `RssFeed` - Parsed RSS feed representation
- `Episode` - Individual podcast episode
- `TranscriptionJob` - Whisper transcription job

## API Reference

::: podcast_scraper.models.RssFeed
    options:
      show_root_heading: true
      heading_level: 3

::: podcast_scraper.models.Episode
    options:
      show_root_heading: true
      heading_level: 3

::: podcast_scraper.models.TranscriptionJob
    options:
      show_root_heading: true
      heading_level: 3

## Usage Examples

### Working with Episodes

The pipeline builds these from a parsed feed; you rarely construct them yourself. An `Episode`
keeps the feed's `<item>` element it came from, and its index in the feed (0 is the newest).

```python
import xml.etree.ElementTree as ET

from podcast_scraper.models import Episode

item = ET.fromstring("<item><title>Episode 1: Introduction</title></item>")
episode = Episode(
    idx=0,
    title="Episode 1: Introduction",
    title_safe="episode-1-introduction",
    item=item,
    transcript_urls=[("https://example.com/transcript.vtt", "text/vtt")],
    media_url="https://example.com/audio.mp3",
    media_type="audio/mpeg",
)

print(f"Episode {episode.idx}: {episode.title}")
print(f"Transcripts: {episode.transcript_urls}")
```

Output:

```text
Episode 0: Episode 1: Introduction
Transcripts: [('https://example.com/transcript.vtt', 'text/vtt')]
```

### Working with Feeds

An `RssFeed` holds the channel's fields and its raw `<item>` elements; episodes are made from
those items.

```python
import xml.etree.ElementTree as ET

from podcast_scraper.models import RssFeed

items = [ET.fromstring("<item><title>Ep 1</title></item>"),
         ET.fromstring("<item><title>Ep 2</title></item>")]
feed = RssFeed(
    title="Example Podcast",
    items=items,
    base_url="https://example.com/feed.xml",
    description="An example feed",
    language="en-US",
)

print(f"Feed: {feed.title}")
print(f"Items: {len(feed.items)}")
```

Output:

```text
Feed: Example Podcast
Items: 2
```

### Working with Transcription Jobs

A `TranscriptionJob` pairs an episode with the downloaded media file that Whisper transcribes.

```python
from podcast_scraper.models import TranscriptionJob

job = TranscriptionJob(
    idx=episode.idx,
    ep_title=episode.title,
    ep_title_safe=episode.title_safe,
    temp_media="/path/to/episode-1.mp3",
    episode=episode,
)

print(f"Job for episode {job.idx}: {job.temp_media}")
```

Output:

```text
Job for episode 0: /path/to/episode-1.mp3
```

## See Also

- [Architecture](../architecture/ARCHITECTURE.md) - How the pipeline populates these models
- [Core API](CORE.md) - How to run the pipeline using these models
