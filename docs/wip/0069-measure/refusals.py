"""refusals.py <url> <spec_root>: the build's refusals, rolled back."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from closelistening_common.identity.db import corpus_identity as ci
from sqlalchemy import create_engine

engine = create_engine(sys.argv[1])
with engine.connect() as conn:
    tx = conn.begin()
    try:
        ci.build_identity_on(conn, Path(sys.argv[2]), now=datetime.now(timezone.utc))
        print("no refusal")
    except ci.IdentityRefused as exc:
        found = {k: v for k, v in exc.refusals.items() if v}
        print(json.dumps(found, indent=1, default=str)[:4000])
    tx.rollback()
