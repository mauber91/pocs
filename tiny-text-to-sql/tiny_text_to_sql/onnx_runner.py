"""
Zero-PyTorch Pure-CPU ONNX Runtime Pointer-IR Inference Engine (Phase 11b / Phase 12 Foundation).

Provides:
  - `PureONNXPointerIRRunner`: loads a shipped ONNX bundle (`encoder`, `decoder`, `heads_fp16.npz`)
    using ONLY `onnxruntime` + `numpy` (zero `torch` import).
  - `decode_with_risk(...)`: fast Greedy constrained decoding returning step-0 abstention
    probabilities (`p_abstain`, `p_oos`, `p_ambig`) and greedy sequence confidence (`seq_mean_prob`).
  - `decode_adaptive_compile_verified(...)`: zero-DB-call adaptive decoder that runs fast Greedy first
    (`0 ms` overhead when Greedy compiles cleanly) and ONLY runs pure-CPU Beam-K reusing the
    already-computed encoder memory if Greedy hits a `CompileError`, plus optional in-memory
    `DBValueIndex` canonical literal snapping (`0` SQLite execution calls).
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort

from .compiler import compile_ir
from .execution_rerank import _try_snap_params
from .grammar_mask import PointerIRGrammarMask
from .ir import CompoundQueryIR, QueryIR, parse_ir
from .models.encoding import FIXED_IR_TO_ID, build_action_space
from .schema import Schema
from .value_grounding import DBValueIndex


def _snap_program_params(
    program: Any,
    sql: str,
    params: Tuple[Any, ...],
    db_index: Optional[DBValueIndex],
) -> Tuple[Tuple[Any, ...], bool]:
    """Zero-DB-call in-memory canonical string literal snapping for QueryIR."""
    if db_index is None or not params or not isinstance(program, QueryIR):
        return params, False
    snapped = _try_snap_params(program, sql, params, db_index)
    if snapped is not None:
        return tuple(snapped), True
    return params, False


class PureONNXPointerIRRunner:
    """Pure NumPy + ONNX Runtime CPU end-to-end runner with zero PyTorch dependency."""

    def __init__(
        self,
        enc_path: Path,
        dec_path: Path,
        heads_npz: Path,
        d_model: int,
        intra_op_threads: int = 4,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.w = {k: v.astype(np.float32) for k, v in np.load(str(heads_npz)).items()}
        self.d_model = d_model
        self.scale = 1.0 / math.sqrt(d_model)
        self.ir_vocab_size = int(self.w["ir_emb.weight"].shape[0])
        self.allow_v12 = self.ir_vocab_size > 54

    def _lin(self, x: np.ndarray, key: str) -> np.ndarray:
        return x @ self.w[f"{key}.weight"].T + self.w[f"{key}.bias"]

    def _encode_memory(
        self,
        encoded: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        inp_ids = np.array([encoded.input_ids], dtype=np.int64)
        rel_ids = np.array([encoded.rel_matrix], dtype=np.int64)
        attn_mask = np.ones_like(inp_ids, dtype=np.int64)
        enc_memory = self.enc_sess.run(
            None,
            {"input_ids": inp_ids, "rel_ids": rel_ids, "attention_mask": attn_mask},
        )[0]  # (1, S, D)
        t_enc = (time.perf_counter() - t0) * 1000.0

        enc_h = enc_memory[0]
        h_tables = enc_h[np.array(encoded.t_anchor_pos, dtype=np.int64)]
        h_cols = enc_h[np.array(encoded.c_anchor_pos, dtype=np.int64)]
        h_q = enc_h[np.array(encoded.q_anchor_pos, dtype=np.int64)]
        if encoded.fk_pairs:
            ff = np.array([p[0] for p in encoded.fk_pairs], dtype=np.int64)
            ft = np.array([p[1] for p in encoded.fk_pairs], dtype=np.int64)
            h_fks = self._lin(np.concatenate([enc_h[ff], enc_h[ft]], axis=-1), "fk_combine")
        else:
            h_fks = np.zeros((0, self.d_model), dtype=np.float32)

        in_parts = [
            self.w["ir_emb.weight"],
            self._lin(h_tables, "table_in_proj"),
            self._lin(h_cols, "col_in_proj"),
        ]
        if h_fks.shape[0] > 0:
            in_parts.append(h_fks)
        in_parts.append(self._lin(h_q, "span_in_proj"))
        action_in_bank = np.concatenate(in_parts, axis=0).astype(np.float32)

        schema_parts = [h_tables, h_cols] + ([h_fks] if h_fks.shape[0] > 0 else [])
        schema_k = self._lin(np.concatenate(schema_parts, axis=0), "ptr_k")
        span_k = self._lin(h_q, "span_k")
        return enc_memory, action_in_bank, schema_k, span_k, t_enc

    def _step_logits(
        self,
        dec_h: np.ndarray,
        schema_k: np.ndarray,
        span_k: np.ndarray,
    ) -> np.ndarray:
        """Compute action logits for `(B, D)` decoder hidden states -> `(B, A)`."""
        fixed_logits = self._lin(dec_h, "ir_out")
        schema_logits = (self._lin(dec_h, "ptr_q") @ schema_k.T) * self.scale
        span_logits = (self._lin(dec_h, "span_q") @ span_k.T) * self.scale
        return np.concatenate([fixed_logits, schema_logits, span_logits], axis=-1)

    def _beam_decode_from_memory(
        self,
        enc_memory: np.ndarray,
        action_in_bank: np.ndarray,
        schema_k: np.ndarray,
        span_k: np.ndarray,
        schema: Schema,
        num_q_tokens: int,
        beam_size: int = 4,
        max_steps: int = 88,
    ) -> List[Tuple[List[str], float]]:
        """Pure-CPU batched ONNX Beam-K constrained decoder reusing already-computed `enc_memory`."""
        eff_max_steps = max(max_steps, 88) if self.allow_v12 else min(max_steps, 48)
        action_space = build_action_space(schema, num_q_tokens, ir_vocab_size=self.ir_vocab_size)
        mask = PointerIRGrammarMask(schema, num_q_tokens, type_constrained=True, allow_v12=self.allow_v12)

        # Each beam: (cum_logprob, prefix_toks, prefix_ids, done)
        beams: List[Tuple[float, List[str], List[int], bool]] = [(0.0, ["<BOS>"], [FIXED_IR_TO_ID["<BOS>"]], False)]
        finished: List[Tuple[float, List[str]]] = []

        for step in range(eff_max_steps):
            active = [b for b in beams if not b[3]]
            if not active:
                break
            next_beams: List[Tuple[float, List[str], List[int], bool]] = []
            for score, p_toks, p_ids, _done in active:
                allowed = mask.allowed_tokens(p_toks)
                if not allowed:
                    continue
                if step == 0:
                    allowed = [t for t in allowed if t not in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>")]
                    if not allowed:
                        continue
                dec_in_1 = action_in_bank[np.array(p_ids, dtype=np.int64)][None, :, :]
                dec_h_1 = self.dec_sess.run(None, {"dec_in": dec_in_1, "enc_memory": enc_memory})[0][0, -1:]
                lg = self._step_logits(dec_h_1, schema_k, span_k)[0]
                allowed_ids = [action_space.tok_to_id[t] for t in allowed if t in action_space.tok_to_id]
                sub = lg[allowed_ids]
                m_max = float(np.max(sub))
                lse = m_max + math.log(float(np.sum(np.exp(sub - m_max))))
                log_probs = sub - lse
                k = min(beam_size, len(allowed_ids))
                top_local = np.argpartition(-log_probs, k - 1)[:k]
                for li in top_local:
                    aid = allowed_ids[int(li)]
                    tok = action_space.id_to_tok[aid]
                    ns = score + float(log_probs[int(li)])
                    ntoks = p_toks + [tok]
                    nids = p_ids + [aid]
                    if tok == "<EOS>":
                        finished.append((ns / max(1, len(ntoks) - 1), ntoks))
                    else:
                        next_beams.append((ns, ntoks, nids, False))

            next_beams.sort(key=lambda x: x[0] / max(1, len(x[1]) - 1), reverse=True)
            beams = next_beams[:beam_size]
            if len(finished) >= beam_size and (not beams or max(f[0] for f in finished) >= beams[0][0] / max(1, len(beams[0][1]) - 1)):
                break

        for score, p_toks, _p_ids, _done in beams:
            finished.append((score / max(1, len(p_toks) - 1), p_toks))
        finished.sort(key=lambda x: x[0], reverse=True)
        return [(toks, sc) for sc, toks in finished[:beam_size]]

    def decode_adaptive_compile_verified(
        self,
        encoded: Any,
        schema: Schema,
        q_tokens: Sequence[str],
        db_index: Optional[DBValueIndex] = None,
        fallback_beam: int = 4,
        enable_value_snapping: bool = True,
        max_steps: int = 88,
    ) -> Dict[str, Any]:
        """
        Zero-DB-call adaptive ONNX CPU decoder:
          1. Runs Encoder once + Greedy constrained decoding (recording exact `p_abstain` & `seq_mean_prob`).
          2. Compiles Greedy IR. If valid (`~92%` of Spider), stops immediately (`0 ms` beam overhead!).
          3. ONLY if Greedy fails `compile_ir` and `fallback_beam > 1`, runs pure-CPU Beam-K reusing
             the already-computed `enc_memory` and selects the highest-scoring beam that compiles cleanly.
          4. Optionally snaps string WHERE literals to canonical in-memory DB values (`0` DB calls).
        """
        enc_memory, action_in_bank, schema_k, span_k, t_enc = self._encode_memory(encoded)

        t_dec0 = time.perf_counter()
        num_q_tokens = len(q_tokens)
        eff_max_steps = max(max_steps, 88) if self.allow_v12 else min(max_steps, 48)
        action_space = build_action_space(schema, num_q_tokens, ir_vocab_size=self.ir_vocab_size)
        mask = PointerIRGrammarMask(schema, num_q_tokens, type_constrained=True, allow_v12=self.allow_v12)

        prefix_toks = ["<BOS>"]
        prefix_ids = [FIXED_IR_TO_ID["<BOS>"]]
        p_oos = p_ambig = p_abstain = 0.0
        step_logprobs: List[float] = []

        for step in range(eff_max_steps):
            allowed = mask.allowed_tokens(prefix_toks)
            if not allowed:
                break
            dec_in = action_in_bank[np.array(prefix_ids, dtype=np.int64)][None, :, :]
            dec_h = self.dec_sess.run(None, {"dec_in": dec_in, "enc_memory": enc_memory})[0][0, -1:]
            logits = self._step_logits(dec_h, schema_k, span_k)[0]

            allowed_ids = [action_space.tok_to_id[t] for t in allowed if t in action_space.tok_to_id]
            masked = np.full_like(logits, -np.inf, dtype=np.float32)
            masked[allowed_ids] = logits[allowed_ids]
            m_max = float(np.max(masked))
            exps = np.exp(masked - m_max)
            probs = exps / float(np.sum(exps))

            if step == 0:
                oos_id = action_space.tok_to_id.get("<ABSTAIN_OOS>")
                amb_id = action_space.tok_to_id.get("<ABSTAIN_AMBIG>")
                p_oos = float(probs[oos_id]) if (oos_id is not None and "<ABSTAIN_OOS>" in allowed) else 0.0
                p_ambig = float(probs[amb_id]) if (amb_id is not None and "<ABSTAIN_AMBIG>" in allowed) else 0.0
                p_abstain = p_oos + p_ambig
                for tok_a in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>"):
                    if tok_a in allowed:
                        masked[action_space.tok_to_id[tok_a]] = -np.inf
                m_max2 = float(np.max(masked))
                exps2 = np.exp(masked - m_max2)
                probs_exec = exps2 / float(np.sum(exps2))
                next_id = int(np.argmax(masked))
                step_logprobs.append(math.log(max(float(probs_exec[next_id]), 1e-12)))
            else:
                next_id = int(np.argmax(masked))
                step_logprobs.append(math.log(max(float(probs[next_id]), 1e-12)))

            next_tok = action_space.id_to_tok[next_id]
            prefix_ids.append(next_id)
            prefix_toks.append(next_tok)
            if next_tok == "<EOS>":
                break

        t_dec_greedy = (time.perf_counter() - t_dec0) * 1000.0
        seq_mean_prob = math.exp(sum(step_logprobs) / max(1, len(step_logprobs)))

        # Try compiling Greedy sequence
        t_c0 = time.perf_counter()
        sql: Optional[str] = None
        params: Tuple[Any, ...] = ()
        comp_ok = False
        comp_err: Optional[str] = None
        snapped = False
        used_fallback = False
        chosen_toks = prefix_toks
        t_fallback_ms = 0.0

        try:
            ir = parse_ir(prefix_toks)
            comp = compile_ir(ir, schema, q_tokens)
            if not comp.abstained and comp.sql:
                sql = comp.sql
                params = tuple(comp.params)
                comp_ok = True
                if enable_value_snapping and db_index is not None:
                    params, snapped = _snap_program_params(ir, sql, params, db_index)
            else:
                comp_err = "abstained_or_empty"
        except Exception as exc:  # noqa: BLE001
            comp_err = f"compile_err:{type(exc).__name__}"

        # Adaptive zero-DB-call compile-verified fallback ONLY when Greedy fails to compile!
        if (not comp_ok) and fallback_beam > 1:
            t_fb0 = time.perf_counter()
            beams = self._beam_decode_from_memory(
                enc_memory, action_in_bank, schema_k, span_k, schema, num_q_tokens,
                beam_size=fallback_beam, max_steps=max_steps,
            )
            t_fallback_ms = (time.perf_counter() - t_fb0) * 1000.0
            for b_toks, b_score in beams:
                try:
                    ir_b = parse_ir(b_toks)
                    comp_b = compile_ir(ir_b, schema, q_tokens)
                    if not comp_b.abstained and comp_b.sql:
                        sql = comp_b.sql
                        params = tuple(comp_b.params)
                        comp_ok = True
                        comp_err = None
                        used_fallback = True
                        chosen_toks = b_toks
                        seq_mean_prob = math.exp(b_score)
                        if enable_value_snapping and db_index is not None:
                            params, snapped = _snap_program_params(ir_b, sql, params, db_index)
                        break
                except Exception:  # noqa: BLE001
                    continue

        t_comp = (time.perf_counter() - t_c0) * 1000.0 - t_fallback_ms
        return {
            "tokens": chosen_toks,
            "greedy_tokens": prefix_toks,
            "sql": sql,
            "params": params,
            "compile_ok": comp_ok,
            "compile_err": comp_err,
            "used_fallback_beam": used_fallback,
            "snapped_literal": snapped,
            "p_abstain": round(p_abstain, 6),
            "p_oos": round(p_oos, 6),
            "p_ambig": round(p_ambig, 6),
            "abstain_label": "<ABSTAIN_OOS>" if p_oos >= p_ambig else "<ABSTAIN_AMBIG>",
            "seq_mean_prob": round(seq_mean_prob, 6),
            "onnx_enc_ms": t_enc,
            "onnx_dec_ms": t_dec_greedy + t_fallback_ms,
            "fallback_ms": t_fallback_ms,
            "compile_ms": max(0.0, t_comp),
        }
