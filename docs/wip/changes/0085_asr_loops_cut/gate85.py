"""0085's change gate on rhx_clone_rebuild4 as the migrator: a rolled-back apply. The URL is built
here from Infra's postgres.env and never printed or logged; Common is loaded through 0081's
entry-point shim from a Common checkout, nothing installed.

    env PYTHONPATH=<public worktree>/src TMPDIR=<scratch> python gate85.py PUBLIC_WT COMMON_WT OUT
"""

import sys
from pathlib import Path
from urllib.parse import quote

DB = "rhx_clone_rebuild4"
ENV = Path("/work/infra/rhx/state/postgres.env")
SNAPSHOT = "prod-pg-20261218T203156Z-2661f7e219c6"


def migrator_url() -> str:
    pw = None
    for line in ENV.read_text(encoding="utf-8").splitlines():
        if line.startswith("PG_MIGRATOR_PASSWORD="):
            pw = line.split("=", 1)[1].strip().strip("'\"")
    if not pw:
        raise SystemExit(f"no PG_MIGRATOR_PASSWORD in {ENV}")
    return (
        f"postgresql+psycopg://migrator:{quote(pw, safe='')}@127.0.0.1:33400/{DB}"
        "?application_name=public-gate85"
    )


def main(public: Path, common: Path, out: Path) -> int:
    sys.path.insert(0, str(public / "docs/wip/changes/0081_bridge_ids_on_their_rows"))
    sys.path.insert(0, str(public / "scripts/measure"))
    from shim import load

    names = load(str(common))
    from podcast_scraper import stage_hooks

    print("extensions:", names)
    print("turns hook:", stage_hooks.provides_turns_document_from_rows())
    print("shape hook:", stage_hooks.provides_turns_shape_problems())
    if not stage_hooks.provides_turns_shape_problems():
        print("STOP: Common does not register turns_shape_problems")
        return 2
    import corpus_change_gate as gate

    from podcast_scraper.upgrade.registry import get_migrations

    mig = next((m for m in get_migrations() if m.id == "0085_asr_loops_cut"), None)
    if mig is None:
        print("STOP: 0085 is not registered in this worktree")
        return 2
    url = migrator_url()
    from sqlalchemy import create_engine, text

    engine = create_engine(url)
    with engine.connect() as c:
        if c.execute(text("SELECT current_database()")).scalar_one() != DB:
            print("STOP: wrong database")
            return 2
    engine.dispose()
    return int(gate.rows_gate(mig, url, SNAPSHOT, out, {}))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
