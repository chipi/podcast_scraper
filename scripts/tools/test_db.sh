#!/usr/bin/env bash
# Local Postgres for the test suite: `make test-db-up` / `make test-db-down`.
#
# Starts ONE container named after this checkout (so worktrees do not collide), bound to
# 127.0.0.1 on a free port chosen by docker, and prints the URL to export. `down` removes only
# that container: no prune, no pkill, nothing else on the engine is touched.
set -euo pipefail

IMAGE="${PODCAST_TEST_DB_IMAGE:-postgres:18}"
# PODCAST_TEST_DB_NAME lets a caller (the containerised e2e scripts) own a differently named one.
NAME="${PODCAST_TEST_DB_NAME:-podcast-scraper-test-db-$(basename "$(git rev-parse --show-toplevel)")}"
USER_NAME=podcast
PASSWORD=podcast

url() {
  local hostport
  hostport=$(docker port "$NAME" 5432/tcp | head -n1)
  echo "postgresql://${USER_NAME}:${PASSWORD}@127.0.0.1:${hostport##*:}/postgres"
}

# The same database as a container on PODCAST_TEST_DB_NETWORK sees it (the e2e api runs in docker).
docker_url() {
  echo "postgresql://${USER_NAME}:${PASSWORD}@${NAME}:5432/postgres"
}

exists() {
  [ -n "$(docker ps -aq -f "name=^${NAME}$")" ]
}

case "${1:-}" in
  up)
    if exists; then
      docker start "$NAME" >/dev/null
    else
      # fsync off + tmpfs: the data is disposable and the suite is write-heavy.
      # log_statement=ddl: every e2e database on one of these vanished on 2026-12-20 and nothing recorded
      # the DROP; `docker logs` now does (json-file, the engine's rotation), and the prefix names the
      # user, database and application that issued it.
      docker run -d --name "$NAME" ${PODCAST_TEST_DB_NETWORK:+--network "$PODCAST_TEST_DB_NETWORK"} \
        -e POSTGRES_USER="$USER_NAME" -e POSTGRES_PASSWORD="$PASSWORD" \
        -p 127.0.0.1::5432 \
        --tmpfs /var/lib/postgresql \
        --label podcast-scraper-test-db=1 \
        "$IMAGE" -c fsync=off -c synchronous_commit=off -c full_page_writes=off \
        -c max_connections=300 -c log_statement=ddl \
        -c "log_line_prefix=%m [%p] %u@%d app=%a " >/dev/null
    fi
    for _ in $(seq 1 60); do
      if docker exec "$NAME" pg_isready -U "$USER_NAME" -h 127.0.0.1 >/dev/null 2>&1; then
        echo "Test database ready. Export:"
        echo "export PODCAST_TEST_DATABASE_URL=$(url)"
        exit 0
      fi
      sleep 1
    done
    echo "Test database did not become ready; logs:" >&2
    docker logs --tail 30 "$NAME" >&2
    exit 1
    ;;
  down)
    if exists; then
      docker rm -f "$NAME" >/dev/null
      echo "Removed $NAME"
    else
      echo "$NAME is not running"
    fi
    ;;
  url)
    url
    ;;
  docker-url)
    docker_url
    ;;
  *)
    echo "usage: $0 up|down|url|docker-url" >&2
    exit 2
    ;;
esac
