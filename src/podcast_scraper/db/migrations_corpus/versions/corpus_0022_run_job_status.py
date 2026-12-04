"""corpus: the status sets of ingestion runs and jobs are checked

Revision ID: corpus_0022_run_job_status
Revises: corpus_0021_author_role
"""

from alembic import context, op

revision = "corpus_0022_run_job_status"
down_revision = "corpus_0021_author_role"
branch_labels = None
depends_on = None

RUN_STATUSES = "'running', 'succeeded', 'failed', 'stale'"
JOB_STATUSES = "'queued', 'running', 'succeeded', 'failed', 'cancelled', 'stale'"


def upgrade() -> None:
    """``ingestion_runs.status`` and ``jobs.status`` take only their sets, so a typo is a refused
    write, not a new status (database, 2026-11-29). The writers come with this migration (the run
    writer, then the job store, nf-w-public-run). ``stale`` is a run or job whose process died
    before it closed it: the job reconcile sets it on the job and on its runs.

    Nothing is backfilled: no writer existed before this one, and prod has no corpus rows before
    the cut-over's import.
    """
    schema = context.config.attributes["plane"]
    op.create_check_constraint(
        "ingestion_runs_status_check",
        "ingestion_runs",
        f"status IN ({RUN_STATUSES})",
        schema=schema,
    )
    op.create_check_constraint(
        "jobs_status_check", "jobs", f"status IN ({JOB_STATUSES})", schema=schema
    )
