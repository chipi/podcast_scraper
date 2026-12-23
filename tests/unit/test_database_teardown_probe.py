"""The test teardown's probe quotes every table name through the dialect (D21: #2804 built it by
hand-quoted string joins under a ``nosec B608``)."""

from tests._database import _probe_sql


def test_a_table_name_with_a_quote_is_one_quoted_identifier() -> None:
    sql = _probe_sql((("corpus", 'items"; DROP TABLE x; --'), ("app", "users")))
    assert 'FROM corpus."items""; DROP TABLE x; --")' in sql
    assert sql.count("UNION ALL") == 1 and sql.count("EXISTS") == 2
    assert "FROM app.users)" in sql
