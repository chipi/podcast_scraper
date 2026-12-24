"""0087 baseline: served podcast insights by grounded, quoted, routing, surfaceable and tier.

Read-only, as corpus_ro on the rehearsal clone; the URL file is rhx's (never printed).
"""

from sqlalchemy import create_engine, text

URL_FILE = "/work/infra/rhx/secrets/rebuild4/podcast_database_corpus_ro_url"

QUERY = """
with q as (select distinct insight_id from corpus.insight_support)
select i.grounded, (q.insight_id is not null) as quoted, i.routing_tag, i.surfaceable, i.tier,
       count(*) as n, count(distinct i.item_id) as items,
       round(min(i.salience)::numeric, 4), round(max(i.salience)::numeric, 4)
from corpus.insights i join corpus.content_items ci on ci.item_id = i.item_id
 and ci.served = 1 and ci.content_type = 'podcast_episode'
left join q on q.insight_id = i.insight_id
group by 1, 2, 3, 4, 5 order by 1, 2, 3, 4, 5
"""


def main() -> None:
    with open(URL_FILE, encoding="utf-8") as fh:
        raw = fh.read().strip()
    url = raw.replace("@postgres:5432/", "@127.0.0.1:33400/")
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    with create_engine(url).connect() as c:
        c.execute(text("set transaction read only"))
        c.execute(text("set statement_timeout = '120s'"))
        print("db:", c.execute(text("select current_database(), current_user")).one())
        for r in c.execute(text(QUERY)):
            print(tuple(r))


if __name__ == "__main__":
    main()
