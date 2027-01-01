"""Tiny schema-conditioned English-to-SQL — Phase 1 Pointer-IR compiler & grader."""

from .baseline_p0 import predict_p0
from .compiler import CompileError, CompileErrorCode, CompiledQuery, compile_ir, validate_readonly_sql_policy
from .grader import (
    DatabaseFixture,
    ExecutionResult,
    FixtureComparison,
    GradeResult,
    compare_result_sets,
    execute_readonly_query,
    grade_query_suite,
)
from .grammar_mask import PointerIRGrammarMask
from .ir import (
    AbstainIR,
    AbstainReason,
    AggOp,
    ArithOp,
    CompOp,
    CompoundQueryIR,
    ConstLiteral,
    HavingPredicate,
    IRParseError,
    OrderItem,
    Predicate,
    ProgramIR,
    QueryIR,
    SelectItem,
    SetOp,
    SortDir,
    SpanLiteral,
    parse_ir,
    serialize_ir,
    tokenize_question,
)
from .schema import Column, ColumnType, ForeignKey, Schema, Table
from .spider_slice import CoverageCategory, analyze_spider_dataset, convert_spider_example, load_spider_tables
from .synth import build_synthetic_dataset, generate_examples_for_domain, generate_fixtures_for_domain, get_domain_catalog
from .synth_v2 import build_permuted_variant, build_synthetic_v2_dataset

__all__ = [
    "AbstainIR",
    "AbstainReason",
    "AggOp",
    "Column",
    "ColumnType",
    "CompOp",
    "CompileError",
    "CompileErrorCode",
    "CompiledQuery",
    "ConstLiteral",
    "DatabaseFixture",
    "ExecutionResult",
    "FixtureComparison",
    "ForeignKey",
    "GradeResult",
    "IRParseError",
    "OrderItem",
    "Predicate",
    "ProgramIR",
    "QueryIR",
    "Schema",
    "SelectItem",
    "SortDir",
    "SpanLiteral",
    "Table",
    "compile_ir",
    "compare_result_sets",
    "execute_readonly_query",
    "grade_query_suite",
    "parse_ir",
    "serialize_ir",
    "tokenize_question",
    "validate_readonly_sql_policy",
]
