"""The batch-3 outcome rebuild on a clone (run sheet §2), unattended: the driver rebuilds 2 to 4
ran, with every path, host and name from a config file instead of the session that ran them.

    python3 driver.py --config CONFIG.json --image IMAGE --db CLONE [--only ID[,ID]] [--from ID]
                      [--stop-after STEP] [--no-commit]

Per migration, in the combined registry's order, one at a time on the state its predecessors
leave: the run sheet's step before it (step 0 before 0068, projections before 0070, the orphan
reads before 0081); the gate, rolled back, from the owner's clean checkout; `gatecmp.py` against
the committed report (any key but code, digest, time, clone or snapshot stops the run, except
0079's corpus path, below); `build_outcome.py`; the record's §8 line; a commit; `upgrade run`
through the outcome hook, a dry run first; verify from `corpus.migration_runs`. One INFO line per
step at its start and its end; a "still alive" beat line in any log is reported per migration.
`--no-commit` restores the three files after the step it stops at (the dry test). Every failure
stops the run with STOP and a non-zero exit.

What the run sheet ruled, and this keeps:
- Common's migrations (0074, 0076) and the Public ones whose runs need Common's stages (0080,
  0082-0084) run their gate through Common's checkout, with Common's src first on the path.
- Every container step mounts the frozen corpus read-only at /app/output, and 0079's gate reads
  it (database's 0079 ruling, 2026-12-20).
- 0079's apply_message names the corpus folder it read; a report that differs from the committed
  one only there (the frozen copy's path for the live one) passes.

The config (JSON; every path absolute; nothing in it is a secret):

    name               the rebuild's name: container names, log lines, the record line
    public_checkout    Public's checkout at the lock, clean
    common_checkout    Common's checkout at the lock, clean
    common_package     the import name of Common's package (its outcomes live under it)
    python             a Python with Public's and Common's dependencies
    out_dir            logs, gate copies, orphan reads
    tmpdir             TMPDIR for the steps
    snapshot_dir       mounted at /app/upgrade-snapshots: step0.py, 0068/ and 0077/ reply
                       snapshots
    snapshot_id        the gate's --snapshot
    dump_note          the record line's words for the dump, e.g. "prod's 2026-12-18 dump"
    frozen_corpus      the frozen corpus copy (database's 0079 ruling)
    live_corpus        the corpus folder the committed 0079 report names
    url_dir            Infra's per-clone URL files (dburls.py)
    net_hostport       the URL files' host:port on the docker network
    host_hostport      the same server's host:port from the host
    pg_env_file        the server's password env file (rebuild_psql.py)
    docker_network     the server's docker network
    publishers_gate    0071's gate PODCAST_PUBLISHERS_FILE (host path)
    publishers_run     0071's run PODCAST_PUBLISHERS_FILE (container path)
    app_name           optional: the connections' application_name (default public-<name>)
    previous_rebuild   optional: a rebuild's out_dir whose 0081 orphan reads must equal these
    commit_trailers    lines appended to each commit message
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = "/usr/local/lib/python3.12/site-packages"
STEPS = ["pre", "gate", "cmp", "outcome", "record", "commit", "dry", "apply", "verify", "post"]
REFUSED_DBS = ("closelistening",)
KEYS = (
    "name",
    "public_checkout",
    "common_checkout",
    "common_package",
    "python",
    "out_dir",
    "tmpdir",
    "snapshot_dir",
    "snapshot_id",
    "dump_note",
    "frozen_corpus",
    "live_corpus",
    "url_dir",
    "net_hostport",
    "host_hostport",
    "pg_env_file",
    "docker_network",
    "publishers_gate",
    "publishers_run",
)

C: dict[str, str] = {}


def cfg(key: str) -> str:
    return str(C[key])


def lock() -> Path:
    return Path(cfg("public_checkout"))


def common() -> Path:
    return Path(cfg("common_checkout"))


def app_name() -> str:
    return C.get("app_name") or f"public-{cfg('name')}"


def outdir() -> Path:
    return Path(cfg("out_dir"))


def pub_out() -> Path:
    return lock() / "src/podcast_scraper/upgrade/outcomes"


def com_out() -> Path:
    return common() / "src" / cfg("common_package") / "stages/upgrade/outcomes"


def o81() -> Path:
    return lock() / "docs/wip/changes/0081_bridge_ids_on_their_rows"


def m(
    mid,
    ver,
    owner="pub",
    common_path=False,
    pre=None,
    post=None,
    gate_args=(),
    gate_env=None,
    run_args=(),
    run_env=(),
):
    return dict(
        id=mid,
        ver=ver,
        owner=owner,
        common_path=common_path or owner == "common",
        pre=pre,
        post=post,
        gate_args=list(gate_args),
        gate_env=gate_env or {},
        run_args=list(run_args),
        run_env=list(run_env),
    )


def chain() -> list:
    snap = cfg("snapshot_dir")
    return [
        m(
            "0068_summaries_from_stored_replies",
            "2.8.18",
            pre="step0",
            gate_args=["--reply-snapshot", f"{snap}/0068/snapshot"],
            run_args=["--reply-snapshot", "/app/upgrade-snapshots/0068/snapshot"],
        ),
        m("0070_entity_type_counts", "2.8.20", pre="projections"),
        m(
            "0071_source_publishers",
            "2.8.21",
            gate_env={"PODCAST_PUBLISHERS_FILE": cfg("publishers_gate")},
            run_env=[f"PODCAST_PUBLISHERS_FILE={cfg('publishers_run')}"],
        ),
        m("0072_published_names_completed", "2.8.22"),
        m("0073_voice_records_agree", "2.8.23"),
        m("0074_quotes_inside_one_turn", "2.8.24", owner="common"),
        m("0075_insight_voice_flags", "2.8.25"),
        m("0076_turns_from_rows", "2.8.26", owner="common"),
        m(
            "0077_summaries_from_unparsed_replies",
            "2.8.27",
            gate_args=["--reply-snapshot", f"{snap}/0077/snapshot"],
            run_args=["--reply-snapshot", "/app/upgrade-snapshots/0077/snapshot"],
        ),
        m("0078_news_items_source_title", "2.8.28"),
        m(
            "0079_operations_rows_from_files",
            "2.8.29",
            gate_args=["--corpus-dir", cfg("frozen_corpus")],
            run_args=["--corpus-dir", "/app/output"],
        ),
        m("0080_host_names_guarded", "2.8.30", common_path=True),
        m("0081_bridge_ids_on_their_rows", "2.8.31", pre="orphans", post="orphans5"),
        m("0082_adfree_cut_on_rows", "2.8.32", common_path=True),
        m("0083_segment_speakers_by_stored_label", "2.8.33", common_path=True),
        m("0084_cleaned_documents_deleted", "2.8.34", common_path=True),
    ]


class Stop(Exception):
    pass


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def info(msg: str) -> None:
    print(f"INFO {now()} {msg}", flush=True)


def url_env(db: str) -> dict:
    return {
        "REBUILD_DB": db,
        "REBUILD_URL_DIR": cfg("url_dir"),
        "REBUILD_NET_HOSTPORT": cfg("net_hostport"),
        "REBUILD_HOST_HOSTPORT": cfg("host_hostport"),
        "REBUILD_APP": app_name(),
    }


def run(cmd, log: Path, cwd=None, env=None, ok=(0,)) -> int:
    full = dict(os.environ, TMPDIR=cfg("tmpdir"), **(env or {}))
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"### {now()} {' '.join(str(c) for c in cmd)}\n")
        fh.flush()
        rc = subprocess.run(
            [str(c) for c in cmd], cwd=cwd, env=full, stdout=fh, stderr=fh, stdin=subprocess.DEVNULL
        ).returncode
    if rc not in ok:
        raise Stop(f"exit {rc}, see {log}")
    return rc


def out(cmd, cwd=None, env=None) -> str:
    full = dict(os.environ, **(env or {}))
    res = subprocess.run(
        [str(c) for c in cmd],
        cwd=cwd,
        env=full,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    if res.returncode:
        raise Stop(f"exit {res.returncode}: {' '.join(str(c) for c in cmd)}: {res.stderr[-400:]}")
    return res.stdout


def psql_env() -> dict:
    return {"REBUILD_PG_ENV_FILE": cfg("pg_env_file"), "REBUILD_PG_NETWORK": cfg("docker_network")}


def sql(db: str, query: str) -> list:
    text = out([cfg("python"), HERE / "rebuild_psql.py", "--db", db, query], env=psql_env())
    return [line for line in text.splitlines() if line and line != "SET"]


def migrator_sessions(db: str) -> None:
    rows = sql(
        db,
        "select count(*) from pg_stat_activity where usename='migrator' "
        "and pid <> pg_backend_pid();",
    )
    if rows != ["0"]:
        raise Stop(f"migrator sessions other than this check: {rows}")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "none"


def head(repo: Path) -> str:
    return out(["git", "-C", repo, "rev-parse", "--short=9", "HEAD"]).strip()


def clean(repo: Path) -> None:
    status = out(["git", "-C", repo, "status", "--porcelain"]).strip()
    if status:
        raise Stop(f"{repo.name} is not clean: {status.splitlines()[:5]}")


def owner_repo(mig) -> Path:
    return common() if mig["owner"] == "common" else lock()


def files_of(mig):
    repo = owner_repo(mig)
    rec = repo / "docs/wip/changes" / f"{mig['id']}.md"
    gate = repo / "docs/wip/changes" / f"{mig['id']}.gate.json"
    outcome = (com_out() if mig["owner"] == "common" else pub_out()) / f"{mig['id']}.json"
    return repo, rec, gate, outcome


def docker_cli(args, name, image, db, extra_env=()) -> list:
    env = []
    for kv in extra_env:
        env += ["-e", kv]
    urls = cfg("url_dir")
    return [
        "docker",
        "--context",
        "dev",
        "run",
        "--rm",
        "--name",
        f"{cfg('name')}-{name}",
        "--label",
        "cl.rhxrebuild=1",
        "--network",
        cfg("docker_network"),
        "--memory",
        "6g",
        "--memory-swap",
        "8g",
        "--security-opt",
        "no-new-privileges:true",
        "--cap-drop",
        "ALL",
        "--cap-add",
        "SETUID",
        "--cap-add",
        "SETGID",
        "-v",
        f"{cfg('frozen_corpus')}:/app/output:ro",
        "-v",
        f"{cfg('snapshot_dir')}:/app/upgrade-snapshots:ro",
        "-v",
        f"{HERE / 'dburls.py'}:/scr/dburls.py:ro",
        "-v",
        f"{pub_out()}:{SITE}/podcast_scraper/upgrade/outcomes:ro",
        "-v",
        f"{com_out()}:{SITE}/{cfg('common_package')}/stages/upgrade/outcomes:ro",
        "-v",
        f"{urls}/podcast_database_url_migrator:/run/secrets/podcast_database_migrator_url:ro",
        "-v",
        f"{urls}/podcast_database_corpus_ro_url:/run/secrets/podcast_database_corpus_ro_url:ro",
        "-v",
        f"{urls}/podcast_database_pipeline_rw_url:/run/secrets/podcast_database_pipeline_rw_url:ro",
        "-e",
        f"REBUILD_DB={db}",
        "-e",
        f"PODCAST_DB_APPLICATION_NAME={app_name()}",
        "-e",
        "PODCAST_CORPUS_SERVED_FROM_ROWS=1",
        "-e",
        "PODCAST_CORPUS_WRITE_STRICT=1",
        "-e",
        "OTEL_TRACES_EXPORTER=none",
        *env,
        image,
        "python",
        "/scr/dburls.py",
        "img",
        "-m",
        "podcast_scraper.cli",
        *args,
    ]


def step_pre(mig, a, log):
    if mig["pre"] == "step0":
        migrator_sessions(a.db)
        run(
            [cfg("python"), HERE / "dburls.py", "cli", f"{cfg('snapshot_dir')}/step0.py"],
            log,
            cwd=lock(),
            env={**url_env(a.db), "PYTHONPATH": f"{lock()}/src:{common()}/src"},
        )
    elif mig["pre"] == "projections":
        run(docker_cli(["db", "build-projections"], "projections-0070", a.image, a.db), log)
    elif mig["pre"] == "orphans":
        prev_dir = C.get("previous_rebuild")
        for n in (5, 7, 8):
            res = outdir() / f"0081-orphan_ids{n}.before.out"
            text = out(
                [
                    cfg("python"),
                    HERE / "rebuild_psql.py",
                    "--ro",
                    "--db",
                    a.db,
                    "--file",
                    o81() / f"orphan_ids{n}.sql",
                ],
                env=psql_env(),
            )
            res.write_text(text, encoding="utf-8")
            prev = Path(prev_dir) / f"0081-orphan_ids{n}.before.out" if prev_dir else None
            if prev and prev.exists() and prev.read_text(encoding="utf-8") != text:
                raise Stop(
                    f"orphan_ids{n} before 0081 differs from the previous rebuild's "
                    f"({res} vs {prev})"
                )


def step_gate(mig, a, log):
    repo, _rec, gate, _outcome = files_of(mig)
    clean(lock())
    clean(common())
    migrator_sessions(a.db)
    prev = outdir() / f"{mig['id']}.gate.committed.json"
    prev.write_text(
        out(["git", "-C", repo, "show", f"HEAD:docs/wip/changes/{gate.name}"]), encoding="utf-8"
    )
    via_common = mig["common_path"]
    path = f"{common()}/src:{lock()}/src" if via_common else f"{lock()}/src"
    env = {
        **url_env(a.db),
        "PYTHONPATH": path,
        "PODCAST_SCRAPER_ROOT": str(lock()),
        **mig["gate_env"],
    }
    run(
        [
            cfg("python"),
            HERE / "dburls.py",
            "gate",
            "scripts/measure/corpus_change_gate.py",
            "--migration",
            mig["id"],
            *mig["gate_args"],
            "--snapshot",
            cfg("snapshot_id"),
            "--out",
            gate,
        ],
        log,
        cwd=common() if via_common else repo,
        env=env,
    )
    shutil.copy(gate, outdir() / f"{mig['id']}.gate.json")


def step_cmp(mig, a, log):
    _repo, _rec, gate, _outcome = files_of(mig)
    rc = run(
        [sys.executable, HERE / "gatecmp.py", gate, outdir() / f"{mig['id']}.gate.committed.json"],
        log,
        ok=(0, 1),
    )
    if rc and not (mig["id"].startswith("0079") and only_corpus_path_differs(gate, mig)):
        raise Stop(f"gatecmp DIFF against the committed report, see {log}")


def only_corpus_path_differs(gate, mig) -> bool:
    """0079's apply_message names the corpus folder it read. True only when that is the sole
    difference outside gatecmp's MOVES, with the frozen copy's path for the live corpus's."""
    new = json.loads(Path(gate).read_text(encoding="utf-8"))
    old = json.loads((outdir() / f"{mig['id']}.gate.committed.json").read_text(encoding="utf-8"))
    moves = {"code", "code_digest", "measured_at", "clone", "snapshot", "applied_before", "inputs"}
    keys = set(new) | set(old)
    differing = {k for k in keys - moves if new.get(k) != old.get(k)}
    if differing != {"apply_message"}:
        return False
    head_ = "copied from the files under "
    frozen, live = cfg("frozen_corpus"), cfg("live_corpus")
    return bool(
        new["apply_message"].replace(f"{head_}{frozen},", f"{head_}{live},") == old["apply_message"]
    )


def step_outcome(mig, a, log):
    _repo, _rec, _gate, outcome = files_of(mig)
    mig["old_outcome"] = sha(outcome)
    args = [cfg("python"), "scripts/measure/build_outcome.py", "--migration", mig["id"]]
    if mig["owner"] == "common":
        args += ["--root", common()]
    run(args, log, cwd=lock(), env={"PYTHONPATH": f"{lock()}/src:{common()}/src"})
    stray = pub_out() / f"{mig['id']}.json"
    if mig["owner"] == "common" and stray.exists():
        before = sha(stray)
        shutil.move(stray, outcome)
        if sha(outcome) != before:
            raise Stop("Common's outcome changed in the move")
    mig["new_outcome"] = sha(outcome)
    if mig["new_outcome"] == "none":
        raise Stop(f"no outcome at {outcome}")


def step_record(mig, a, log):
    _repo, rec, gate, outcome = files_of(mig)
    report = json.loads(gate.read_text(encoding="utf-8"))
    code = report.get("code") or {}
    common_at = f", Common at {head(common())}" if mig["common_path"] else ""
    para = (
        f"**Outcome ({now()[:10]}, {cfg('name')}, run sheet §2):** the gate on `{a.db}` "
        f"({cfg('dump_note')}) from the lock at {head(lock())}{common_at} "
        f"(clean trees), {report.get('measured_at', '?')}, rolled back: every key equal to the "
        f"committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); "
        f"`rows_changed` {report.get('rows_changed', '?')}, `code_digest` "
        f"`{str(report.get('code_digest') or code.get('digest', '?'))[:12]}…`. "
        f"`{outcome.relative_to(owner_repo(mig))}`, outcome {mig['new_outcome']}. It replaces "
        f"outcome {mig['old_outcome'][:8]}.\n\n"
    )
    rec.write_text(insert_in_s8(rec.read_text(encoding="utf-8"), para, rec), encoding="utf-8")


def insert_in_s8(text: str, para: str, name="record") -> str:
    """``para`` at the end of §8: before the first ``## `` heading after ``## 8.``, else at the
    end. A record whose last line has no newline gets one first."""
    lines = text.splitlines(keepends=True)
    s8 = next((i for i, line in enumerate(lines) if line.startswith("## 8.")), None)
    if s8 is None:
        raise Stop(f"{name} has no '## 8.' heading")
    at = next((i for i in range(s8 + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    if at == len(lines):
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        para = "\n" + para.rstrip("\n") + "\n"
    lines.insert(at, para)
    return "".join(lines)


def step_commit(mig, a, log):
    if a.no_commit:
        return
    repo, rec, gate, outcome = files_of(mig)
    run(["git", "-C", repo, "add", rec, gate, outcome], log)
    trailers = "".join(f"{line}\n" for line in C.get("commit_trailers", []))
    msg = (
        f"{cfg('name')}({mig['id'][:4]}): outcome {mig['new_outcome'][:8]} from the gate on "
        f"{a.db} at {head(lock())}\n\nOutcome JSON, gate report and record only; no code.\n\n"
        f"{trailers}"
    )
    run(
        ["git", "-C", repo, "commit", "-q", "-m", msg],
        log,
        env={"PODCAST_SCRAPER_ROOT": str(lock())},
    )


def upgrade(mig, a, log, flag):
    migrator_sessions(a.db)
    name = f"{mig['id'][:4]}-{flag.strip('-')}"
    args = ["upgrade", "run", "--database", flag, "--to", mig["ver"], *mig["run_args"]]
    run(docker_cli(args, name, a.image, a.db, mig["run_env"]), log)


def step_dry(mig, a, log):
    upgrade(mig, a, log, "--dry-run")


def step_apply(mig, a, log):
    upgrade(mig, a, log, "--yes")


def step_verify(mig, a, log):
    # Filtered here, not in the query: no value is put into the SQL text.
    prefix = f"{mig['id']}|"
    rows = [
        r[len(prefix) :]
        for r in sql(
            a.db,
            "select natural_id, kind, status, "
            "left(coalesce(result->'verify'->>'message',''),200) "
            "from corpus.migration_runs order by run_id;",
        )
        if r.startswith(prefix)
    ]
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")
    applied = [r for r in rows if r.startswith("apply|")]
    if not applied or not applied[-1].startswith("apply|ok"):
        raise Stop(f"verify: last apply row {applied[-1:] or 'missing'}")


def step_post(mig, a, log):
    if mig["post"] == "orphans5":
        text = out(
            [
                cfg("python"),
                HERE / "rebuild_psql.py",
                "--ro",
                "--db",
                a.db,
                "--file",
                o81() / "orphan_ids5.sql",
            ],
            env=psql_env(),
        )
        (outdir() / "0081-orphan_ids5.after.out").write_text(text, encoding="utf-8")


FUNCS = {name: globals()[f"step_{name}"] for name in STEPS}


def restore(mig) -> None:
    repo, rec, gate, outcome = files_of(mig)
    out(["git", "-C", repo, "checkout", "HEAD", "--", rec, gate, outcome])


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        data: dict = json.load(fh)
    missing = [k for k in KEYS if not data.get(k)]
    if missing:
        raise SystemExit(f"config {path} lacks {missing}")
    return dict(data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--only")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--stop-after", choices=STEPS, default="post")
    ap.add_argument("--no-commit", action="store_true")
    a = ap.parse_args(argv)
    C.clear()
    C.update(load_config(a.config))
    if a.db in (*REFUSED_DBS, *C.get("refused_dbs", [])):
        raise SystemExit(f"refused: {a.db}")
    outdir().mkdir(parents=True, exist_ok=True)
    steps_chain = chain()
    if a.only:
        steps_chain = [x for x in steps_chain if x["id"][:4] in a.only.split(",")]
    elif a.start:
        steps_chain = steps_chain[
            next(i for i, x in enumerate(steps_chain) if x["id"].startswith(a.start)) :
        ]
    info(
        f"start {cfg('name')} db={a.db} image={a.image} lock={head(lock())} "
        f"common={head(common())} migrations={[x['id'][:4] for x in steps_chain]} "
        f"stop_after={a.stop_after} no_commit={a.no_commit}"
    )
    last = STEPS.index(a.stop_after)
    for mig in steps_chain:
        log = outdir() / f"{mig['id'][:4]}.log"
        try:
            for step in STEPS[: last + 1]:
                t0 = time.monotonic()
                info(f"{mig['id'][:4]} {step} start")
                FUNCS[step](mig, a, log)
                info(f"{mig['id'][:4]} {step} end {time.monotonic() - t0:.1f}s")
        except Stop as exc:
            info(f"{mig['id'][:4]} STOP {exc}")
            return 1
        finally:
            alive = (
                [
                    line
                    for line in log.read_text(encoding="utf-8").splitlines()
                    if "still alive" in line
                ]
                if log.exists()
                else []
            )
            info(f"{mig['id'][:4]} still-alive beat lines: {len(alive)}")
            for line in alive:
                info(f"{mig['id'][:4]} still-alive: {line[:200]}")
            if a.no_commit and last >= STEPS.index("gate"):
                restore(mig)
                info(f"{mig['id'][:4]} restored the record, gate report and outcome to HEAD")
        if mig.get("new_outcome"):
            info(f"{mig['id'][:4]} outcome {mig['new_outcome']} (was {mig['old_outcome'][:8]})")
    info("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
