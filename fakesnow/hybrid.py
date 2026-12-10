"""Primary and unique keys on hybrid tables, kept as DuckDB indexes.

Snowflake only enforces primary and unique keys on hybrid tables, where SHOW INDEXES lists them.
DuckDB constraints don't keep their given name, so a hybrid table's unique keys become DuckDB unique
indexes instead. Its primary key stays a DuckDB constraint, plus a non-unique index that lists it in
SHOW INDEXES and marks the table as hybrid: fakesnow only creates indexes on hybrid tables.

DuckDB won't rename a table, or rename or drop a column, while the table has indexes, so those ALTERs
drop the indexes first and recreate them after.

See https://docs.snowflake.com/en/user-guide/tables-hybrid
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import snowflake.connector.errors
from duckdb import DuckDBPyConnection
from sqlglot import Expr, exp

from fakesnow.expr import encode_ident, sql_decode
from fakesnow.transforms.transforms import SUCCESS_NOP


@dataclass
class Index:
    name: str
    unique: bool
    columns: list[str]


@dataclass
class IndexChanges:
    before: list[str] = field(default_factory=list)
    """DuckDB statements to run before the statement."""
    after: list[str] = field(default_factory=list)
    """DuckDB statements to run after the statement succeeds."""
    undo: list[str] = field(default_factory=list)
    """DuckDB statements to run if the statement fails, to undo before."""


Target = tuple[str, str, str]

# duckdb_indexes() lists columns like [A, B], quoting keywords and quoted names as '"NAME"'
# shortcut: column names containing ', ' aren't supported, upgrade if a user needs them
INDEX_COLUMNS_SQL = "replace(replace(expressions, '''\"', ''), '\"''', '')"


def name(ident: exp.Expr | str | None, default: str = "") -> str:
    """The name DuckDB stores for an identifier: quoted names keep their case, unquoted ones are uppercased."""
    if ident is None:
        return default
    if isinstance(ident, str):
        quoted = len(ident) > 1 and ident.startswith('"') and ident.endswith('"')
        return encode_ident(ident[1:-1]) if quoted else ident.upper()
    if isinstance(ident, exp.Column):
        ident = ident.this
    assert isinstance(ident, exp.Identifier)
    return encode_ident(ident.this) if ident.quoted else ident.this.upper()


def table_target(table: exp.Table, database: str | None, schema: str | None) -> Target:
    return name(table.args.get("catalog"), database or ""), name(table.args.get("db"), schema or ""), name(table.this)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _column(name: str) -> str:
    # DuckDB lists quoted index columns as '"NAME"', so only quote names that need it
    return name if re.fullmatch(r"[A-Z_][A-Z0-9_$]*", name) else _quote(name)


def _create(target: Target, index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    columns = ", ".join(_column(c) for c in index.columns)
    return f"CREATE {unique}INDEX IF NOT EXISTS {_quote(index.name)} ON {'.'.join(map(_quote, target))} ({columns})"


def _drop(target: Target, index: Index) -> str:
    return f"DROP INDEX {_quote(target[0])}.{_quote(target[1])}.{_quote(index.name)}"


def indexes(duck_conn: DuckDBPyConnection, target: Target) -> list[Index]:
    rows = duck_conn.execute(
        f"SELECT index_name, is_unique, {INDEX_COLUMNS_SQL} FROM duckdb_indexes() "
        "WHERE database_name = ? AND schema_name = ? AND table_name = ? ORDER BY index_oid",
        list(target),
    ).fetchall()
    return [Index(index_name, unique, cols.strip("[]").split(", ")) for index_name, unique, cols in rows]


def index_changes(
    expression: Expr, duck_conn: DuckDBPyConnection, database: str | None, schema: str | None
) -> tuple[Expr, IndexChanges]:
    """Return the statement to run in place of expression, and the index changes to run around it."""
    changes = IndexChanges()

    if (
        isinstance(expression, exp.Create)
        and expression.kind == "TABLE"
        and expression.find(exp.HybridProperty)
        and isinstance(schema_expr := expression.this, exp.Schema)
        and isinstance(table := schema_expr.this, exp.Table)
    ):
        target = table_target(table, database, schema)
        primary: list[str] = []
        # unique keys as (constraint name or None, columns)
        uniques: list[tuple[str | None, list[str]]] = []
        for e in list(schema_expr.expressions):
            if isinstance(e, exp.ColumnDef):
                for c in list(e.constraints):
                    if isinstance(c.kind, exp.PrimaryKeyColumnConstraint):
                        primary.append(name(e.this))
                    elif isinstance(c.kind, exp.UniqueColumnConstraint):
                        uniques.append((None, [name(e.this)]))
                        c.pop()
            elif isinstance(e, exp.PrimaryKey):
                primary.extend(name(c) for c in e.expressions)
            elif isinstance(e, exp.UniqueColumnConstraint) and isinstance(e.this, exp.Schema):
                uniques.append((None, [name(c) for c in e.this.expressions]))
                e.pop()
            elif (
                isinstance(e, exp.Constraint)
                and isinstance(u := e.find(exp.UniqueColumnConstraint), exp.UniqueColumnConstraint)
                and isinstance(u.this, exp.Schema)
            ):
                uniques.append((name(e.this), [name(c) for c in u.this.expressions]))
                e.pop()
        # Snowflake's names for the indexes it creates for unnamed keys
        if primary:
            changes.after.append(_create(target, Index(f"SYS_INDEX_{target[2]}_PRIMARY", False, primary)))
        for constraint, columns in uniques:
            index = constraint or f"SYS_INDEX_{target[2]}_UNIQUE_{'_'.join(columns)}"
            changes.after.append(_create(target, Index(index, True, columns)))
        return expression, changes

    if not (
        isinstance(expression, exp.Alter)
        and expression.args.get("kind") == "TABLE"
        and isinstance(table := expression.this, exp.Table)
        and len(actions := expression.args.get("actions") or []) == 1
    ):
        return expression, changes

    target = table_target(table, database, schema)
    existing = indexes(duck_conn, target)
    if not existing:
        # a standard table
        return expression, changes
    action = actions[0]

    if (
        isinstance(action, exp.AddConstraint)
        and isinstance(constraint := action.expressions[0], exp.Constraint)
        and isinstance(unique := constraint.find(exp.UniqueColumnConstraint), exp.UniqueColumnConstraint)
        and isinstance(unique.this, exp.Schema)
    ):
        columns = [name(c) for c in unique.this.expressions]
        changes.after.append(_create(target, Index(name(constraint.this), True, columns)))
        return SUCCESS_NOP.copy(), changes

    renames: dict[str, str] = {}
    dropped: set[str] = set()
    new_target = target
    if isinstance(action, exp.RenameColumn):
        renames = {name(action.this): name(action.args["to"])}
    elif isinstance(action, exp.AlterRename) and isinstance(action.this, exp.Table):
        new_target = table_target(action.this, target[0], target[1])
    elif isinstance(action, exp.Drop) and action.args.get("kind") == "COLUMN":
        dropped = {name(c) for c in action.args.get("tables") or []}
        if any(dropped & set(i.columns) for i in existing if not i.unique):
            raise snowflake.connector.errors.ProgrammingError(
                msg="A column that belongs to the primary key of a hybrid table cannot be dropped.",
                errno=391400,
                sqlstate="42601",
            )
    else:
        return expression, changes

    # index names keep the old table name after RENAME TO, like Snowflake
    for index in existing:
        changes.before.append(_drop(target, index))
        changes.undo.append(_create(target, index))
        if dropped & set(index.columns):
            # Snowflake drops a unique key along with any of its columns
            continue
        renamed = Index(index.name, index.unique, [renames.get(c, c) for c in index.columns])
        changes.after.append(_create(new_target, renamed))
    return expression, changes


def show_indexes_sql(target: Target) -> str:
    """SHOW INDEXES IN TABLE for a hybrid table, which has different columns to a standard table."""
    database, schema, table = (exp.Literal.string(n).sql(dialect="duckdb") for n in target)
    return f"""
    SELECT
        NULL::TIMESTAMPTZ AS created_on,
        {sql_decode("index_name")} AS name,
        -- every index fakesnow creates is for a primary or unique key
        'Y' AS is_unique,
        {sql_decode("table_name")} AS "table",
        {sql_decode(INDEX_COLUMNS_SQL)} AS columns,
        '[]' AS included_columns,
        {sql_decode("database_name")} AS database_name,
        {sql_decode("schema_name")} AS schema_name,
        'SYSADMIN' AS owner,
        'ACTIVE' AS status,
        '' AS status_info,
        'ROLE' AS owner_role_type
    FROM duckdb_indexes()
    WHERE database_name = {database} AND schema_name = {schema} AND table_name = {table}
    ORDER BY index_oid
    """
