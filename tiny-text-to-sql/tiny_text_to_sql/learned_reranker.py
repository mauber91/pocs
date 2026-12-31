"""
Phase 6 (`H9`): Execution-Aware Beam-8 Candidate Reranker + Bayesian MBR Consensus (<3 KB).

Extracts 20 universal, leak-free execution + consensus + schema/value alignment features for
each candidate SQL beam executed in local read-only SQLite (<0.5 ms/beam) and scores candidates
with a compact 2-layer MLP (`20 -> 32 -> 1`, 705 params = ~2.8 KB JSON weights) trained strictly
on Spider Train `.sqlite` databases via listwise softmax cross-entropy.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compiler import compile_ir
from .execution_rerank import _try_snap_params, is_meaningful_non_empty
from .ir import AggOp, QueryIR, parse_ir
from .schema import Schema
from .value_grounding import DBValueIndex, ValueGroundingResult, _stem_word


FEATURE_NAMES: Tuple[str, ...] = (
    "log_prob",
    "norm_log_prob",
    "margin_to_best",
    "rank_inv",
    "mbr_mass_raw",
    "mbr_mass_ne",
    "mbr_cluster_frac",
    "exec_ok",
    "is_non_empty",
    "is_zero_or_null",
    "log_row_count",
    "col_count_match_conj",
    "where_col_val_hit_frac",
    "where_col_lex_hit_frac",
    "select_col_lex_hit_frac",
    "agg_kw_aligned",
    "order_limit_kw_aligned",
    "distinct_kw_aligned",
    "num_tables_norm",
    "was_snapped",
)

_COUNT_KW = {"how", "many", "count", "number", "total"}
_AVG_KW = {"average", "avg", "mean"}
_SUM_KW = {"sum", "total", "combined"}
_MAX_KW = {"max", "maximum", "highest", "largest", "biggest", "most", "oldest", "longest", "top"}
_MIN_KW = {"min", "minimum", "lowest", "smallest", "least", "youngest", "shortest", "cheapest"}
_ORD_KW = {"order", "ordered", "sort", "sorted", "ascending", "descending", "highest", "lowest", "most", "least", "top", "oldest", "youngest", "largest", "smallest"}
_DIST_KW = {"different", "distinct", "unique"}


def _row_sig_key(row: Tuple[Any, ...]) -> Tuple[Tuple[int, Any], ...]:
    out: List[Tuple[int, Any]] = []
    for v in row:
        if v is None:
            out.append((0, ""))
        elif isinstance(v, bool):
            out.append((1, float(int(v))))
        elif isinstance(v, (int, float)):
            out.append((1, round(float(v), 5) if not math.isnan(v) else 0.0))
        elif isinstance(v, bytes):
            out.append((3, v))
        else:
            out.append((4, str(v)))
    return tuple(out)


def _result_signature(rows: Sequence[Tuple[Any, ...]], ordered: bool) -> Tuple[Any, ...]:
    if not rows:
        return ("EMPTY",)
    if ordered:
        return tuple(_row_sig_key(r) for r in rows[:200])
    return tuple(sorted(_row_sig_key(r) for r in rows[:200]))


def _ident_stems(name: str) -> set[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return {_stem_word(p) for p in re.split(r"[^A-Za-z0-9]+", s) if len(p) >= 2}


@dataclass
class ScoredBeamCandidate:
    beam_rank: int
    log_prob: float
    ir_tokens: List[str]
    sql: str
    params: Tuple[Any, ...]
    exec_ok: bool
    non_empty: bool
    snapped: bool
    row_count: int
    features: List[float]


def extract_candidate_features(
    beams: Sequence[Tuple[List[str], float]],
    schema: Schema,
    question_tokens: Sequence[str],
    exec_fn: Callable[[str, Tuple[Any, ...]], Tuple[bool, List[Tuple[Any, ...]]]],
    db_index: Optional[DBValueIndex] = None,
    value_grounding: Optional[ValueGroundingResult] = None,
    enable_value_snapping: bool = True,
) -> List[ScoredBeamCandidate]:
    """Compile, execute, optionally snap, and featurize all valid beams for one query."""
    if not beams:
        return []
    if len(beams[0][0]) >= 2 and beams[0][0][1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
        return []

    raw_cands: List[Dict[str, Any]] = []
    for rank, (btoks, lp) in enumerate(beams):
        if len(btoks) >= 2 and btoks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
            continue
        try:
            prog = parse_ir(btoks)
            if not isinstance(prog, QueryIR):
                continue
            comp = compile_ir(prog, schema, question_tokens)
            if comp.abstained or not comp.sql:
                continue
        except Exception:  # noqa: BLE001
            continue

        ok, rows = exec_fn(comp.sql, tuple(comp.params))
        ne = ok and is_meaningful_non_empty(rows)
        is_zn = ok and len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] in (0, None, "")
        sig = _result_signature(rows, "ORDER BY" in comp.sql.upper()) if ok else ("ERR", rank)
        raw_cands.append({
            "rank": rank, "lp": float(lp), "toks": list(btoks), "prog": prog,
            "sql": comp.sql, "params": tuple(comp.params), "ok": ok, "ne": ne,
            "is_zn": is_zn, "rows": len(rows), "sig": sig, "snapped": False,
        })

        if enable_value_snapping and ok and not ne and db_index is not None:
            sp_params = _try_snap_params(prog, comp.sql, tuple(comp.params), db_index)
            if sp_params is not None:
                ok_s, rows_s = exec_fn(comp.sql, sp_params)
                if ok_s and is_meaningful_non_empty(rows_s):
                    sig_s = _result_signature(rows_s, "ORDER BY" in comp.sql.upper())
                    raw_cands.append({
                        "rank": rank, "lp": float(lp) - 0.15, "toks": list(btoks), "prog": prog,
                        "sql": comp.sql, "params": sp_params, "ok": True, "ne": True,
                        "is_zn": False, "rows": len(rows_s), "sig": sig_s, "snapped": True,
                    })

    if not raw_cands:
        return []

    # Bayesian MBR consensus masses across all executing beams
    max_lp = max(c["lp"] for c in raw_cands)
    weights = [math.exp(max(-30.0, c["lp"] - max_lp)) if c["ok"] else 0.0 for c in raw_cands]
    w_sum = sum(weights) + 1e-9
    mass_raw: Dict[Any, float] = defaultdict(float)
    mass_ne: Dict[Any, float] = defaultdict(float)
    cnt_sig: Dict[Any, int] = defaultdict(int)
    n_ok = sum(1 for c in raw_cands if c["ok"])
    for c, w in zip(raw_cands, weights):
        if c["ok"]:
            p = w / w_sum
            mass_raw[c["sig"]] += p
            mass_ne[c["sig"]] += p * (1.0 if c["ne"] else 0.15)
            cnt_sig[c["sig"]] += 1

    # Question lexical & keyword signals
    q_low = {t.lower() for t in question_tokens}
    q_stems = {_stem_word(t) for t in question_tokens if len(t) >= 2}
    has_conj = ("and" in q_low) or ("," in " ".join(question_tokens))
    matched_val_cols = set(value_grounding.col_matched_values.keys()) if value_grounding else set()
    col_stems = {c.index: (_ident_stems(c.name) | _ident_stems(c.table_name)) for c in schema.indexed_columns}

    out: List[ScoredBeamCandidate] = []
    for c in raw_cands:
        prog: QueryIR = c["prog"]
        lp = c["lp"]
        seq_len = max(1, len(c["toks"]) - 1)
        norm_lp = lp / seq_len
        margin = lp - max_lp
        rank_inv = 1.0 / (1.0 + c["rank"])

        m_raw = mass_raw[c["sig"]] if c["ok"] else 0.0
        m_ne = mass_ne[c["sig"]] if c["ok"] else 0.0
        c_frac = (cnt_sig[c["sig"]] / max(1, n_ok)) if c["ok"] else 0.0

        # Column projection & predicate alignment
        n_sel = len(prog.select_items)
        col_conj_align = 1.0 if ((n_sel >= 2) == has_conj) else 0.0

        if prog.predicates:
            val_hits = sum(1 for pr in prog.predicates if pr.col_index in matched_val_cols)
            lex_hits = sum(1 for pr in prog.predicates if (col_stems.get(pr.col_index, set()) & q_stems))
            w_val_frac = val_hits / len(prog.predicates)
            w_lex_frac = lex_hits / len(prog.predicates)
        else:
            # Neutral 0.5 when no WHERE; 0.0 penalty if DB actually had strong value matches unused!
            w_val_frac = 0.0 if matched_val_cols else 0.5
            w_lex_frac = 0.5

        sel_cols = [si.col_index for si in prog.select_items if si.col_index is not None]
        if sel_cols:
            s_lex_frac = sum(1 for ci in sel_cols if (col_stems.get(ci, set()) & q_stems)) / len(sel_cols)
        else:
            s_lex_frac = 1.0 if (_COUNT_KW & q_low) else 0.2

        # Agg alignment
        aggs = {si.agg for si in prog.select_items if si.agg != AggOp.NONE}
        agg_ok = 0.5
        if aggs:
            hit = (
                ((AggOp.COUNT in aggs or AggOp.COUNT_ALL in aggs or AggOp.COUNT_DISTINCT in aggs) and bool(_COUNT_KW & q_low))
                or (AggOp.AVG in aggs and bool(_AVG_KW & q_low))
                or (AggOp.SUM in aggs and bool(_SUM_KW & q_low))
                or (AggOp.MAX in aggs and bool(_MAX_KW & q_low))
                or (AggOp.MIN in aggs and bool(_MIN_KW & q_low))
            )
            agg_ok = 1.0 if hit else 0.0
        else:
            if (_AVG_KW | _SUM_KW) & q_low:
                agg_ok = 0.0

        # Order/Limit alignment
        has_ord = bool(prog.order_by) or (prog.limit is not None)
        ord_ok = 1.0 if (has_ord == bool(_ORD_KW & q_low)) else 0.0

        # Distinct alignment
        dist_ok = 1.0 if (prog.distinct == bool(_DIST_KW & q_low)) else 0.0

        # Referenced table count
        ref_t = set(prog.via_tables)
        for si in prog.select_items:
            if si.col_index is not None:
                ref_t.add(schema.indexed_columns[si.col_index].table_index)
        for pr in prog.predicates:
            ref_t.add(schema.indexed_columns[pr.col_index].table_index)
        n_tbl_norm = len(ref_t) / 4.0

        feats = [
            max(-10.0, min(0.0, lp)) / 5.0,
            max(-2.0, min(0.0, norm_lp)),
            max(-6.0, min(0.0, margin)) / 3.0,
            rank_inv,
            m_raw,
            m_ne,
            c_frac,
            1.0 if c["ok"] else 0.0,
            1.0 if c["ne"] else 0.0,
            1.0 if c["is_zn"] else 0.0,
            math.log1p(c["rows"]) / 6.0 if c["ok"] else 0.0,
            col_conj_align,
            w_val_frac,
            w_lex_frac,
            s_lex_frac,
            agg_ok,
            ord_ok,
            dist_ok,
            n_tbl_norm,
            1.0 if c["snapped"] else 0.0,
        ]
        out.append(
            ScoredBeamCandidate(
                beam_rank=c["rank"],
                log_prob=lp,
                ir_tokens=c["toks"],
                sql=c["sql"],
                params=c["params"],
                exec_ok=c["ok"],
                non_empty=c["ne"],
                snapped=c["snapped"],
                row_count=c["rows"],
                features=feats,
            )
        )
    return out


class ExecutionRerankerMLP(nn.Module):
    """Tiny 2-layer execution-aware candidate reranker (`20 -> 32 -> 1`, 705 params = ~2.8 KB)."""

    def __init__(self, in_dim: int = len(FEATURE_NAMES), hidden: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.feat_mean) / (self.feat_std + 1e-6)
        return self.fc2(F.gelu(self.fc1(xn))).squeeze(-1)

    def to_portable_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "feat_mean": [round(float(v), 6) for v in self.feat_mean.cpu().tolist()],
            "feat_std": [round(float(v), 6) for v in self.feat_std.cpu().tolist()],
            "fc1_weight": [[round(float(v), 6) for v in row] for row in self.fc1.weight.detach().cpu().tolist()],
            "fc1_bias": [round(float(v), 6) for v in self.fc1.bias.detach().cpu().tolist()],
            "fc2_weight": [[round(float(v), 6) for v in row] for row in self.fc2.weight.detach().cpu().tolist()],
            "fc2_bias": [round(float(v), 6) for v in self.fc2.bias.detach().cpu().tolist()],
        }

    @classmethod
    def from_portable_dict(cls, d: Dict[str, Any]) -> "ExecutionRerankerMLP":
        w1 = d["fc1_weight"]
        m = cls(in_dim=len(d["feat_mean"]), hidden=len(w1))
        with torch.no_grad():
            m.feat_mean.copy_(torch.tensor(d["feat_mean"], dtype=torch.float32))
            m.feat_std.copy_(torch.tensor(d["feat_std"], dtype=torch.float32))
            m.fc1.weight.copy_(torch.tensor(w1, dtype=torch.float32))
            m.fc1.bias.copy_(torch.tensor(d["fc1_bias"], dtype=torch.float32))
            m.fc2.weight.copy_(torch.tensor(d["fc2_weight"], dtype=torch.float32))
            m.fc2.bias.copy_(torch.tensor(d["fc2_bias"], dtype=torch.float32))
        m.eval()
        return m


def pick_with_reranker(
    cands: Sequence[ScoredBeamCandidate],
    reranker: ExecutionRerankerMLP,
) -> Optional[ScoredBeamCandidate]:
    if not cands:
        return None
    with torch.no_grad():
        x = torch.tensor([c.features for c in cands], dtype=torch.float32)
        scores = reranker(x).tolist()
    best_idx = max(range(len(cands)), key=lambda i: (scores[i], -cands[i].beam_rank))
    return cands[best_idx]


def pick_with_mbr_ne(cands: Sequence[ScoredBeamCandidate]) -> Optional[ScoredBeamCandidate]:
    """Zero-parameter Bayesian MBR execution consensus with non-empty prior."""
    if not cands:
        return None
    valid = [c for c in cands if c.exec_ok]
    if not valid:
        return cands[0]
    # Feature index 5 is `mbr_mass_ne`, feature 0 is log_prob
    return max(valid, key=lambda c: (c.features[5], c.log_prob, -c.beam_rank))
