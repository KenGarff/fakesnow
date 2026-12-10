# ruff: noqa: E501
import pytest
import snowflake.connector
import snowflake.connector.cursor


def _indexes(cur: snowflake.connector.cursor.SnowflakeCursor, table: str = "example") -> list[tuple]:
    # Snowflake doesn't order the rows, and an index just added may still be building, so skip status
    cur.execute(f"show indexes in table {table}")
    return sorted((r[1], r[2], r[3], r[4], r[5]) for r in cur.fetchall())


def test_hybrid_show_indexes(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute(
        "create hybrid table example (id int primary key autoincrement start 1 increment 1 order, code varchar unique, b varchar)"
    )
    cur.execute("alter table example add constraint example_unique_b unique (b)")

    assert _indexes(cur) == [
        ("EXAMPLE_UNIQUE_B", "Y", "EXAMPLE", "[B]", "[]"),
        ("SYS_INDEX_EXAMPLE_PRIMARY", "Y", "EXAMPLE", "[ID]", "[]"),
        ("SYS_INDEX_EXAMPLE_UNIQUE_CODE", "Y", "EXAMPLE", "[CODE]", "[]"),
    ]
    # hybrid tables have different columns to standard tables
    assert [d.name for d in cur.description or []] == [
        "created_on", "name", "is_unique", "table", "columns", "included_columns",
        "database_name", "schema_name", "owner", "status", "status_info", "owner_role_type",
    ]  # fmt: skip


def test_hybrid_table_level_keys(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example (id int, a varchar, b varchar, primary key (id), unique (a, b))")

    assert _indexes(cur) == [
        ("SYS_INDEX_EXAMPLE_PRIMARY", "Y", "EXAMPLE", "[ID]", "[]"),
        ("SYS_INDEX_EXAMPLE_UNIQUE_A_B", "Y", "EXAMPLE", "[A, B]", "[]"),
    ]


def test_hybrid_named_unique_on_create(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example (id int primary key, b varchar, constraint example_unique_b unique (b))")

    assert _indexes(cur) == [
        ("EXAMPLE_UNIQUE_B", "Y", "EXAMPLE", "[B]", "[]"),
        ("SYS_INDEX_EXAMPLE_PRIMARY", "Y", "EXAMPLE", "[ID]", "[]"),
    ]


def test_hybrid_describe_unique_key(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example (id int primary key, code varchar unique, b varchar, c varchar)")
    cur.execute("alter table example add constraint example_unique_b unique (b)")

    cur.execute("describe table example")

    assert [(r[0], r[5], r[6]) for r in cur.fetchall()] == [
        ("ID", "Y", "N"),
        ("CODE", "N", "Y"),
        ("B", "N", "Y"),
        ("C", "N", "N"),
    ]


def test_hybrid_unique_violation_names_the_constraint(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example (id int primary key, code varchar unique, b varchar)")
    cur.execute("alter table example add constraint example_unique_b unique (b)")
    cur.execute("insert into example values (1, 'a', 'x')")

    with pytest.raises(snowflake.connector.errors.ProgrammingError) as excinfo:
        cur.execute("insert into example values (2, 'b', 'x')")

    assert excinfo.value.errno == 200006
    assert excinfo.value.raw_msg == 'The duplicate key value violates unique constraint "EXAMPLE_UNIQUE_B".'


def test_hybrid_rename_column_keeps_index(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example (id int primary key, code varchar unique, b varchar)")
    cur.execute("insert into example values (1, 'a', 'x')")

    cur.execute("alter table example rename column code to name")
    assert cur.fetchall() == [("Statement executed successfully.",)]

    assert _indexes(cur)[1] == ("SYS_INDEX_EXAMPLE_UNIQUE_CODE", "Y", "EXAMPLE", "[NAME]", "[]")
    with pytest.raises(snowflake.connector.errors.ProgrammingError, match="200006"):
        cur.execute("insert into example values (2, 'a', 'y')")


def test_hybrid_rename_table_keeps_indexes(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example_temp (id int primary key, code varchar unique)")

    cur.execute("alter table example_temp rename to example")

    assert [r[0] for r in _indexes(cur)] == ["SYS_INDEX_EXAMPLE_TEMP_PRIMARY", "SYS_INDEX_EXAMPLE_TEMP_UNIQUE_CODE"]


def test_hybrid_drop_column(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example (id int primary key, code varchar unique, b varchar)")

    cur.execute("alter table example drop column b")

    assert len(_indexes(cur)) == 2


def test_hybrid_drop_unique_key_column(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute(
        "create hybrid table example (id int primary key, a varchar, b varchar, constraint example_unique_a_b unique (a, b))"
    )

    cur.execute("alter table example drop column a")

    assert _indexes(cur) == [("SYS_INDEX_EXAMPLE_PRIMARY", "Y", "EXAMPLE", "[ID]", "[]")]


def test_hybrid_drop_primary_key_column(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example (id int primary key, b varchar)")

    with pytest.raises(snowflake.connector.errors.ProgrammingError) as excinfo:
        cur.execute("alter table example drop column id")

    assert excinfo.value.errno == 391400
    assert excinfo.value.raw_msg == "A column that belongs to the primary key of a hybrid table cannot be dropped."


def test_hybrid_failed_alter_keeps_indexes(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create hybrid table example (id int primary key, code varchar unique, b varchar)")

    with pytest.raises(snowflake.connector.errors.ProgrammingError, match="already exists"):
        cur.execute("alter table example rename column b to code")

    assert len(_indexes(cur)) == 2


def test_standard_table_has_no_indexes(cur: snowflake.connector.cursor.SnowflakeCursor) -> None:
    cur.execute("create table example (id int primary key, code varchar unique)")
    cur.execute("alter table example rename column code to name")

    cur.execute("show indexes in table example")

    assert cur.fetchall() == []
