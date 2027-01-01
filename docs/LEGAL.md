# Legal Notice & Appropriate Use

## Overview

This project provides utilities to download, parse, analyze, and organize podcast data
from publicly available sources. It is designed strictly for **personal, private, and
non-commercial use**.

The maintainers do not encourage or support using this software to redistribute or expose copyrighted podcast content.

---

## What You May Do (Personal Use)

Using this software privately on your local device or server, you may:

- download publicly available podcast metadata

- cache audio files for personal listening

- generate summaries or embeddings for private research

- analyze episodes as part of personal study or experimentation

- store data locally without sharing it

These actions are generally considered low-risk and comparable to typical usage of podcast applications.

---

## What You May Not Do (Without Permission)

You may **not** use this software to:

- redistribute podcast audio files

- republish full transcripts or show notes

- create a public API, index, or dataset of podcast content

- expose copyrighted content to other users

- use podcast material in a commercial product or service

Such uses may violate copyright law or platform terms of service.

---

## Code License vs. Content Rights

The open-source license in this repository applies **only to the code**, not to any podcast data retrieved using the code.

Podcast content remains the property of its respective rights holders.

This software does not grant any rights to:

- reproduce

- redistribute

- publicly perform

- or commercially exploit

third-party content.

---

## Responsibility of the User

Users of this software are solely responsible for ensuring that:

- their local usage complies with applicable copyright laws

- they respect the terms of each podcast's RSS feed

- they do not misuse the tool to distribute copyrighted content

- any public or commercial use is authorized by rights holders

The maintainers assume no liability for how this tool is used.

---

## Intent of the Maintainers

This project exists for educational purposes, research, and personal experimentation.

It is **not** intended to bypass licensing restrictions or facilitate unauthorized redistribution of copyrighted works.

If you are unsure whether a specific use is allowed, seek legal advice or request permission from the content owner.

## Icons and reference datasets

- **STIX icons** in `src/podcast_scraper/modules/security/icons/stix/` are by Bret Jordan
  ([stix2-graphics](https://github.com/freetaxii/stix2-graphics)), under the
  [Creative Commons Attribution-ShareAlike 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/),
  scaled to 128 pixels, and four from the
  [OASIS visualization tool](https://github.com/oasis-open/cti-stix-visualization). They are not under this repository's licence.
- **Icons of MITRE ATT&CK's own types** in `src/podcast_scraper/modules/security/icons/mitre/` are by The MITRE Corporation
  and by [stix2icons](https://github.com/muchdogesec/stix2icons), under the Apache License 2.0.
- **Tabler icons** in `src/podcast_scraper/ontology/icons/tabler/` and `src/podcast_scraper/modules/event/icons/tabler/` are by Paweł Kuna
  ([tabler-icons](https://github.com/tabler/tabler-icons)), under the MIT licence.
- **Each icon carries its credit.** A module's ontology file says, with each icon, whose it is and under
  which licence (`icon_credit`). The credit is stored with the icon and Studio says it in the details of an
  entity that shows the icon.
- **Country names** in `src/podcast_scraper/data/countries.json` are from the Unicode CLDR, under the
  [Unicode licence](https://www.unicode.org/license.txt), with our own additions beside them.
- **The platform is shipped empty.** This repository holds code and the names and addresses of the sources it
  can read, and none of their data. Whoever installs it fetches the data themselves, under each source's own
  terms. Some do not allow commercial use: the list names the terms of each
  (`sources.yaml` in each module under `src/podcast_scraper/modules/`), and a source can be left out.
- **Reference datasets** (`podcast_scraper knowledge known`) are not in this repository. Each is loaded
  from its publisher, keeps its publisher's licence, and is shown with its credit line. Whoever runs a
  deployment decides whether it may be shown there.
