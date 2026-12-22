"""psql on the rebuild host's Postgres, from a separate container on its docker network (never
`docker exec` into the server, whose PID 1 is the postmaster and treats an exec'd child's exit as a
crash; database's client rule, 2026-12-19). The password is read from the env file Infra keeps for
that server and passed by environment only: never in argv, never printed. Read-only unless
--write is given.

    REBUILD_PG_ENV_FILE=<file> REBUILD_PG_NETWORK=<docker network> \
        python3 rebuild_psql.py [--db NAME] [--ro] [--write] "SQL"
    ... python3 rebuild_psql.py [--db NAME] [--ro] --file SCRIPT.sql

The env file holds ``PG_MIGRATOR_PASSWORD`` and ``PG_CORPUS_RO_PASSWORD`` lines. ``--ro`` connects
as ``corpus_ro`` (the clones are migrator's, so reads of a clone need migrator).
"""

import os
import subprocess
import sys

IMAGE = "postgres:18.6@sha256:e3d24f6906d0760bf4da0dae872415391ededefad23fd471c47dc53b0ddf3c42"


def need(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"{name} is not set")
    return value


def password(key_wanted: str) -> str:
    env_file = need("REBUILD_PG_ENV_FILE")
    with open(env_file, encoding="utf-8") as fh:
        for line in fh:
            key, _, value = line.rstrip("\n").partition("=")
            if key == key_wanted:
                return value.strip().strip('"').strip("'")
    raise SystemExit(f"{key_wanted} not in {env_file}")


def main(argv: list) -> int:
    db, write, user = "closelistening", False, "migrator"
    while argv and argv[0].startswith("--") and argv[0] != "--file":
        flag = argv.pop(0)
        if flag == "--db":
            db = argv.pop(0)
        elif flag == "--write":
            write = True
        elif flag == "--ro":
            user = "corpus_ro"
        else:
            raise SystemExit("unknown flag " + flag)
    if write and user == "corpus_ro":
        raise SystemExit("--ro and --write together")
    key = "PG_CORPUS_RO_PASSWORD" if user == "corpus_ro" else "PG_MIGRATOR_PASSWORD"
    env = dict(os.environ, PGPASSWORD=password(key), PGAPPNAME="public-rebuild-psql")
    run = [
        "docker",
        "--context",
        "dev",
        "run",
        "--rm",
        "--network",
        need("REBUILD_PG_NETWORK"),
        "-e",
        "PGPASSWORD",
        "-e",
        "PGAPPNAME",
    ]
    if argv[0] == "--file":
        path = os.path.abspath(argv[1])
        if not write:
            env["PGOPTIONS"] = "-c default_transaction_read_only=on"
            run += ["-e", "PGOPTIONS"]
        cmd = [
            *run,
            "-v",
            f"{path}:/q.sql:ro",
            IMAGE,
            "psql",
            "-h",
            "postgres",
            "-U",
            user,
            "-d",
            db,
            "-v",
            "ON_ERROR_STOP=1",
            "-At",
            "-f",
            "/q.sql",
        ]
        return subprocess.run(cmd, env=env).returncode
    sql = argv[0]
    if not write:
        sql = "SET default_transaction_read_only = on; " + sql
    cmd = [
        *run,
        IMAGE,
        "psql",
        "-h",
        "postgres",
        "-U",
        user,
        "-d",
        db,
        "-v",
        "ON_ERROR_STOP=1",
        "-Atc",
        sql,
    ]
    return subprocess.run(cmd, env=env).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
