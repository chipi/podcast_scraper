#!/usr/bin/env bash
# 0068 step 7 on m0068_measure (the X3's own copy of prod's 2026-12-11 dump, at corpus_0034):
# before values, apply, after values, second apply, undo, re-apply. Every number maps to a row
# of section 4. The search docs' text_hash is read before the apply and after it (the apply writes
# no embeddings; the nightly does).
set -uo pipefail
# S: the directory holding the generated .sql and .json inputs (the measuring session's scratch).
S=${S:?set S to the directory of the generated SQL and JSON inputs}
W=/work/closelistening/wt-b3walk
R=/home/marko/.local/share/closelistening/0068-reply-snapshot
DB=postgresql://podcast:podcast@127.0.0.1:32784/m0068_measure
export PGPASSWORD=podcast PAGER=cat
Q() { psql -h 127.0.0.1 -p 32784 -U podcast -d m0068_measure -XAtq -v ON_ERROR_STOP=1 "$@" < /dev/null; }
SB() {  # search_before.sql: the doc keys and the item ids go in as data
  Q "$@" -v docs="$(cat "$S/search_before.docs.json")" \
    -v items="$(cat "$S/search_before.items.json")" -f "$S/search_before.sql"
}
RUN() { (cd "$W" && PYTHONPATH=src .venv/bin/python "$S/run0068.py" "$1" 2>&1 | grep -v DEBUG | tail -2) || { echo "STEP $1 FAILED"; exit 2; }; }
MID=0068_summaries_from_stored_replies

snap() {  # label: the must-not-move numbers and the 54 rows' summary state
  echo "== $1"
  echo -n "other 6,822 type_attrs md5: "; Q -v ids="$(cat "$S/other_md5.ids.json")" -f "$S/other_md5.sql"
  echo -n "served+title md5: "; Q -c "select md5(string_agg(item_id::text || ':' || served::text || ':' || title, '|' ORDER BY item_id)) from corpus.content_items"
  echo -n "the 54 less summary keys md5: "; Q -v ids="$(cat "$S/rest_keys.ids.json")" -f "$S/rest_keys.sql"
  echo -n "the 54 type_attrs md5: "; Q -v ids="$(cat "$S/the54_md5.ids.json")" -f "$S/the54_md5.sql"
  echo -n "search_chunks rows: "; Q -c "select count(*) from corpus.search_chunks"
  echo -n "embeddings rows: "; Q -c "select count(*) from corpus.embeddings"
  echo -n "news rows starting '{' among the 11: "; Q -v ids="$(cat "$S/raw11.ids.json")" -f "$S/raw11.sql"
  echo -n "receipts for 0068: "; Q -c "select count(*) from corpus.migration_receipts r join corpus.corpus_migrations m using (migration_id) where m.natural_id = '$MID'" 2>&1 | tail -1
  echo -n "runs for 0068: "; Q -c "select coalesce(string_agg(kind || ':' || status, ',' order by run_id), '-') from corpus.migration_runs where natural_id = '$MID'" 2>&1 | tail -1
}

snap before
echo "== search docs before"; SB -F' | ' | grep -E '^(summary|fingerprint)'
echo "== dry run"; RUN dry
echo "== apply"; RUN apply
snap "after apply"
echo "== search docs after apply"; SB -F' | ' | grep -E '^(summary|fingerprint)'
echo -n "== new values hashed from the rows equal the expected new hashes (36 changing docs): "
Q -v docs="$(cat "$S/new_hash_check.docs.json")" -f "$S/new_hash_check.sql"
echo "== second apply"; RUN apply
snap "after second apply"
echo "== undo"; RUN undo
snap "after undo"
echo "== apply again"; RUN apply
snap "after apply again"
echo MEASURE_DONE
