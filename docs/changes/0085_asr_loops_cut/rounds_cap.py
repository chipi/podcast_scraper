"""0085: ``rounds.py`` with the round cap set to CAP, to see what a higher cap cuts. Read-only, no
text; the output has the same shape as ``rounds.py``'s.

    python rounds_cap.py CAP LOOPS_DIR OUT.jsonl
"""

import sys
from pathlib import Path

import rounds

from podcast_scraper.transcription import asr_loops

if __name__ == "__main__":
    asr_loops.MAX_CUT_ROUNDS = int(sys.argv[1])
    rounds.main(Path(sys.argv[2]), Path(sys.argv[3]))
