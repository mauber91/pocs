"""Typed relational schema representation and FK graph utilities for tiny-text-to-sql."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


class ColumnType(str, Enum):
    INT = "INT"
    REAL = "REAL"
    TEXT = "TEXT"
    BOOL = "BOOL"
    DATE = "DATE"
    BLOB = "BLOB"

    def is_numeric(self) -> bool:
        return self in (ColumnType.INT, ColumnType.REAL)

    def is_comparable(self) -> bool:
        return self in (ColumnType.INT, ColumnType.REAL, ColumnType.DATE, ColumnType.TEXT)

    def sqlite_affinity(self) -> str:
        mapping = {
            ColumnType.INT: "INTEGER",
            ColumnType.REAL: "REAL",
            ColumnType.TEXT: "TEXT",
            ColumnType.BOOL: "INTEGER",
            ColumnType.DATE: "TEXT",
            ColumnType.BLOB: "BLOB",
        }
        return mapping[self]


@dataclass(frozen=True)
class Column:
    name: str
    col_type: ColumnType
    primary_key: bool = False
    nullable: bool = True


@dataclass(frozen=True)
class ForeignKey:
    """Directed FK edge from (from_table, from_column) -> (to_table, to_column)."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    name: Optional[str] = None


@dataclass(frozen=True)
class Table:
    name: str
    columns: Tuple[Column, ...]

    def column_names(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self.columns)


@dataclass(frozen=True)
class IndexedColumn:
    """Canonical schema-indexed column (@C{index}) bound to its owning table (@T{table_index})."""

    index: int
    table_index: int
    table_name: str
    name: str
    col_type: ColumnType
    primary_key: bool = False
    nullable: bool = True


@dataclass(frozen=True)
class IndexedForeignKey:
    index: int
    from_table_index: int
    from_col_index: int
    to_table_index: int
    to_col_index: int
    from_table: str
    from_column: str
    to_table: str
    to_column: str


@dataclass
class Schema:
    """Canonicalized relational schema with @T* and @C* indexing and v1 envelope checks."""

    db_id: str
    tables: Tuple[Table, ...]
    foreign_keys: Tuple[ForeignKey, ...] = ()
    max_tables: int = 12
    max_columns: int = 100

    _table_by_name: Dict[str, int] = field(init=False, repr=False)
    _indexed_columns: Tuple[IndexedColumn, ...] = field(init=False, repr=False)
    _col_by_pair: Dict[Tuple[str, str], int] = field(init=False, repr=False)
    _indexed_fks: Tuple[IndexedForeignKey, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.tables:
            raise ValueError("Schema must contain at least one table.")
        if len(self.tables) > self.max_tables:
            raise ValueError(
                f"Schema '{self.db_id}' has {len(self.tables)} tables, exceeding v1 envelope ({self.max_tables})."
            )

        table_by_name: Dict[str, int] = {}
        indexed_cols: List[IndexedColumn] = []
        col_by_pair: Dict[Tuple[str, str], int] = {}

        for t_idx, table in enumerate(self.tables):
            t_key = table.name.lower()
            if t_key in table_by_name:
                raise ValueError(f"Duplicate table name: {table.name}")
            if not table.columns:
                raise ValueError(f"Table '{table.name}' must have at least one column.")
            table_by_name[t_key] = t_idx

            seen_cols: set[str] = set()
            for col in table.columns:
                c_key = col.name.lower()
                if c_key in seen_cols:
                    raise ValueError(f"Duplicate column '{col.name}' in table '{table.name}'.")
                seen_cols.add(c_key)
                c_idx = len(indexed_cols)
                indexed_cols.append(
                    IndexedColumn(
                        index=c_idx,
                        table_index=t_idx,
                        table_name=table.name,
                        name=col.name,
                        col_type=col.col_type,
                        primary_key=col.primary_key,
                        nullable=col.nullable,
                    )
                )
                col_by_pair[(t_key, c_key)] = c_idx

        if len(indexed_cols) > self.max_columns:
            raise ValueError(
                f"Schema '{self.db_id}' has {len(indexed_cols)} columns, exceeding v1 envelope ({self.max_columns})."
            )

        indexed_fks: List[IndexedForeignKey] = []
        for fk_idx, fk in enumerate(self.foreign_keys):
            from_pair = (fk.from_table.lower(), fk.from_column.lower())
            to_pair = (fk.to_table.lower(), fk.to_column.lower())
            if from_pair not in col_by_pair:
                raise ValueError(f"FK source {fk.from_table}.{fk.from_column} not found in schema.")
            if to_pair not in col_by_pair:
                raise ValueError(f"FK target {fk.to_table}.{fk.to_column} not found in schema.")
            from_c = indexed_cols[col_by_pair[from_pair]]
            to_c = indexed_cols[col_by_pair[to_pair]]
            indexed_fks.append(
                IndexedForeignKey(
                    index=fk_idx,
                    from_table_index=from_c.table_index,
                    from_col_index=from_c.index,
                    to_table_index=to_c.table_index,
                    to_col_index=to_c.index,
                    from_table=from_c.table_name,
                    from_column=from_c.name,
                    to_table=to_c.table_name,
                    to_column=to_c.name,
                )
            )

        self._table_by_name = table_by_name
        self._indexed_columns = tuple(indexed_cols)
        self._col_by_pair = col_by_pair
        self._indexed_fks = tuple(indexed_fks)

    @property
    def num_tables(self) -> int:
        return len(self.tables)

    @property
    def num_columns(self) -> int:
        return len(self._indexed_columns)

    @property
    def indexed_columns(self) -> Tuple[IndexedColumn, ...]:
        return self._indexed_columns

    @property
    def indexed_foreign_keys(self) -> Tuple[IndexedForeignKey, ...]:
        return self._indexed_fks

    def get_table(self, table_index: int) -> Table:
        if not (0 <= table_index < len(self.tables)):
            raise IndexError(f"Table pointer @T{table_index} out of bounds (0..{len(self.tables) - 1}).")
        return self.tables[table_index]

    def get_column(self, col_index: int) -> IndexedColumn:
        if not (0 <= col_index < len(self._indexed_columns)):
            raise IndexError(
                f"Column pointer @C{col_index} out of bounds (0..{len(self._indexed_columns) - 1})."
            )
        return self._indexed_columns[col_index]

    def table_index_of(self, table_name: str) -> int:
        return self._table_by_name[table_name.lower()]

    def column_index_of(self, table_name: str, column_name: str) -> int:
        return self._col_by_pair[(table_name.lower(), column_name.lower())]

    def fks_between(self, t_a: int, t_b: int) -> List[IndexedForeignKey]:
        """Return all FK edges connecting table indices t_a and t_b (undirected)."""
        matches: List[IndexedForeignKey] = []
        for fk in self._indexed_fks:
            if (fk.from_table_index == t_a and fk.to_table_index == t_b) or (
                fk.from_table_index == t_b and fk.to_table_index == t_a
            ):
                matches.append(fk)
        return matches

    def to_sqlite_ddl(self) -> List[str]:
        """Generate SQLite CREATE TABLE statements with declared PRIMARY and FOREIGN KEYs."""
        stmts: List[str] = []
        fks_by_table: Dict[str, List[ForeignKey]] = {}
        for fk in self.foreign_keys:
            fks_by_table.setdefault(fk.from_table.lower(), []).append(fk)

        for table in self.tables:
            col_defs: List[str] = []
            pk_cols = [c.name for c in table.columns if c.primary_key]
            for col in table.columns:
                parts = [quote_ident(col.name), col.col_type.sqlite_affinity()]
                if not col.nullable and not col.primary_key:
                    parts.append("NOT NULL")
                col_defs.append(" ".join(parts))
            if pk_cols:
                pk_sql = ", ".join(quote_ident(c) for c in pk_cols)
                col_defs.append(f"PRIMARY KEY ({pk_sql})")
            for fk in fks_by_table.get(table.name.lower(), ()):
                col_defs.append(
                    f"FOREIGN KEY ({quote_ident(fk.from_column)}) "
                    f"REFERENCES {quote_ident(fk.to_table)}({quote_ident(fk.to_column)})"
                )
            body = ",\n  ".join(col_defs)
            stmts.append(f"CREATE TABLE {quote_ident(table.name)} (\n  {body}\n);")
        return stmts

    def describe_indices(self) -> str:
        """Human-readable summary of @T* and @C* indices for debugging and model input."""
        lines: List[str] = []
        for t_idx, table in enumerate(self.tables):
            cols = [c for c in self._indexed_columns if c.table_index == t_idx]
            col_strs = []
            for c in cols:
                tags = [c.col_type.value]
                if c.primary_key:
                    tags.append("PK")
                for fk in self._indexed_fks:
                    if fk.from_col_index == c.index:
                        tags.append(f"FK->@C{fk.to_col_index}")
                col_strs.append(f"@C{c.index}:{c.name}({' '.join(tags)})")
            lines.append(f"@T{t_idx} {table.name}: " + ", ".join(col_strs))
        return "\n".join(lines)


def quote_ident(identifier: str) -> str:
    """Safely double-quote a SQLite identifier, escaping embedded double quotes."""
    if not identifier or "\x00" in identifier:
        raise ValueError(f"Invalid SQLite identifier: {identifier!r}")
    return '"' + identifier.replace('"', '""') + '"'
