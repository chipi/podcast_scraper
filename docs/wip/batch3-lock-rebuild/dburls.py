"""The rebuild's database URLs, read from the per-copy URL files Infra writes for one clone. No URL
is held here or printed: the files are read at run time, and each must name exactly the clone in
``REBUILD_DB`` and never the live database.

On the host the URL's ``REBUILD_NET_HOSTPORT`` (the docker network's host and port, as the file
names it) is swapped for ``REBUILD_HOST_HOSTPORT`` (the host's published port); in the image the
mounted files are used as they are.

    REBUILD_DB=<clone> REBUILD_URL_DIR=<dir> REBUILD_NET_HOSTPORT=<host:port> \
        REBUILD_HOST_HOSTPORT=<host:port> python dburls.py cli -m podcast_scraper.cli ...
    ... python dburls.py cli SCRIPT [args...]
    ... python dburls.py gate GATE_SCRIPT [gate args...]
    (in the image) REBUILD_DB=<clone> python /scr/dburls.py img -m podcast_scraper.cli ...

``REBUILD_APP`` (default ``public-rebuild``) is the ``application_name`` of host connections.
"""

import os
import runpy
import sys

#: The live database's name: a URL file naming it is refused.
LIVE = "closelistening"
IMG_FILES = {
    "PODCAST_DATABASE_MIGRATOR_URL": "/run/secrets/podcast_database_migrator_url",
    "PODCAST_DATABASE_CORPUS_RO_URL": "/run/secrets/podcast_database_corpus_ro_url",
    "PODCAST_DATABASE_PIPELINE_RW_URL": "/run/secrets/podcast_database_pipeline_rw_url",
}


def need(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"{name} is not set")
    return value


def checked(path: str, db: str, net_hostport: str) -> str:
    with open(path, encoding="utf-8") as fh:
        raw = fh.read().strip()
    if LIVE in raw or raw.count(f"@{net_hostport}/{db}") != 1:
        raise SystemExit(f"{path} does not name exactly {db} at the network host")
    return raw


def on_host(app: str) -> str:
    db, net = need("REBUILD_DB"), need("REBUILD_NET_HOSTPORT")
    raw = checked(f"{need('REBUILD_URL_DIR')}/podcast_database_url_migrator", db, net)
    local = raw.replace(f"@{net}/", f"@{need('REBUILD_HOST_HOSTPORT')}/")
    return local + ("&" if "?" in local else "?") + "application_name=" + app


def run(argv: list) -> None:
    if argv[0] == "-m":
        sys.argv = [argv[1], *argv[2:]]
        runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = list(argv)
        runpy.run_path(argv[0], run_name="__main__")


def main(mode: str, argv: list) -> None:
    db = need("REBUILD_DB")
    if db == LIVE:
        raise SystemExit(f"refused: {LIVE}")
    app = os.environ.get("REBUILD_APP", "public-rebuild")
    if mode == "cli":
        os.environ["PODCAST_DATABASE_MIGRATOR_URL"] = on_host(app)
        run(argv)
    elif mode == "gate":
        sys.argv = [argv[0], *argv[1:], "--database-url", on_host(f"{app}-gate")]
        runpy.run_path(argv[0], run_name="__main__")
    elif mode == "img":
        for name, path in IMG_FILES.items():
            if not os.path.exists(path):
                raise SystemExit(f"{path} is not mounted")
            with open(path, encoding="utf-8") as fh:
                raw = fh.read().strip()
            if LIVE in raw or f"/{db}" not in raw:
                raise SystemExit(f"{path} does not name {db}")
            os.environ[name] = raw
        run(argv)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
