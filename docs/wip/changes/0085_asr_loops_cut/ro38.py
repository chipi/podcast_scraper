"""Read-only SQL on rhx_clone_rebuild4 as corpus_ro (Infra's rebuild4 file, host swapped only; the
URL is never printed). Each SQL argument runs in a read-only transaction; rows print tab-separated.

    python ro38.py "SELECT ..." ["SELECT ..."]
"""

import sys
from pathlib import Path

from sqlalchemy import create_engine, text

DB = "rhx_clone_rebuild4"
FILE = Path("/work/infra/rhx/secrets/rebuild4/podcast_database_corpus_ro_url")


def url() -> str:
    raw = FILE.read_text(encoding="utf-8").strip()
    if "closelistening" in raw or raw.count(f"@postgres:5432/{DB}") != 1:
        raise SystemExit(f"{FILE} does not name exactly {DB}")
    local = raw.replace("@postgres:5432/", "@127.0.0.1:33400/")
    local = local + ("&" if "?" in local else "?") + "application_name=public-item38-ro"
    return local.replace("postgresql://", "postgresql+psycopg://", 1)


def main(statements: list) -> None:
    engine = create_engine(url())
    with engine.connect() as conn:
        if conn.execute(text("SELECT current_database()")).scalar_one() != DB:
            raise SystemExit("wrong database")
        conn.execute(text("SET TRANSACTION READ ONLY"))
        for sql in statements:
            for row in conn.execute(text(sql)):
                print("\t".join("" if v is None else str(v) for v in row))
            print("--")
        conn.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(sys.argv[1:])
