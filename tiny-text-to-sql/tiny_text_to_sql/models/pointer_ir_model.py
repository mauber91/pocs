"""
Pointer-IR Neural Architectures for Phase 2 Pilot:
  - Family A (P2): From-Scratch Factorized-Embedding RAT-SQL Encoder + Pointer-IR Decoder (~30M)
  - Family B (P3a/P3b): Pretrained Tiny Encoder (ELECTRA-small ~17M / MiniLM-L6 ~30M) + RAT Adapter + Pointer-IR Decoder
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..grammar_mask import PointerIRGrammarMask
from ..schema import Schema
from .encoding import (
    ActionSpace,
    EncodedInput,
    FIXED_IR_TO_ID,
    FIXED_IR_VOCAB,
    NUM_RAT_RELATIONS,
    V11_IR_VOCAB_SIZE,
    build_action_space,
)


@dataclass
class PointerIRModelConfig:
    mode: str = "scratch"  # "scratch" or "pretrained"
    pretrained_name: Optional[str] = None
    vocab_size: int = 16384
    emb_dim: int = 192
    d_model: int = 384
    d_ff: int = 1536
    n_heads: int = 6
    n_enc_layers: int = 8
    n_dec_layers: int = 5
    n_rat_adapter_layers: int = 2  # used in pretrained mode on top of HF encoder
    max_seq_len: int = 384
    max_dec_len: int = 64
    dropout: float = 0.1
    freeze_encoder: bool = False
    use_aux_linking: bool = False  # training-only auxiliary table/column linking heads (0 inference params)
    pretrained_num_layers: Optional[int] = None  # optional structured layer pruning for pretrained backbone
    num_rat_relations: int = 16  # 16 for v1..H7 legacy checkpoints; 18 for H8+ value-grounded checkpoints
    ir_vocab_size: int = V11_IR_VOCAB_SIZE  # 54 for legacy v1.1 checkpoints; 71 for v1.2 Tier-1.5 checkpoints


class RATMultiHeadAttention(nn.Module):
    """Multi-head self-attention with RAT-SQL learned per-head discrete relation biases."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, num_rels: int = NUM_RAT_RELATIONS) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Embedding(num_rels, n_heads)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rel_ids: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (B, S, D), rel_ids: (B, S, S), key_padding_mask: (B, S) True where padded
        B, S, D = x.shape
        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, S, H, d_h)
        q = q.transpose(1, 2)  # (B, H, S, d_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, S, S)
        # Add RAT-SQL per-head relation bias: (B, S, S, H) -> (B, H, S, S)
        bias = self.rel_bias(rel_ids).permute(0, 3, 1, 2)
        scores = scores + bias

        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)


class RATEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int,
        dropout: float = 0.1,
        num_rels: int = NUM_RAT_RELATIONS,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = RATMultiHeadAttention(d_model, n_heads, dropout=dropout, num_rels=num_rels)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rel_ids: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), rel_ids, key_padding_mask=key_padding_mask))
        x = x + self.ffn(self.ln2(x))
        return x


class FactorizedRATEncoder(nn.Module):
    """Family A from-scratch encoder with ALBERT-style factorized embeddings + RAT-SQL biases."""

    def __init__(self, cfg: PointerIRModelConfig) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=0)
        self.emb_proj = nn.Linear(cfg.emb_dim, cfg.d_model, bias=False) if cfg.emb_dim != cfg.d_model else nn.Identity()
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(
            [
                RATEncoderLayer(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.dropout, num_rels=cfg.num_rat_relations)
                for _ in range(cfg.n_enc_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        rel_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0).expand(B, S)
        x = self.drop(self.emb_proj(self.tok_emb(input_ids)) + self.pos_emb(pos))
        key_padding_mask = attention_mask == 0
        for layer in self.layers:
            x = layer(x, rel_ids, key_padding_mask=key_padding_mask)
        return self.final_ln(x)


class PretrainedRATEncoder(nn.Module):
    """Family B pretrained encoder (e.g. ELECTRA-small / MiniLM-L6) + lightweight RAT-SQL adapter."""

    def __init__(self, cfg: PointerIRModelConfig) -> None:
        super().__init__()
        import os
        from transformers import AutoModel

        assert cfg.pretrained_name is not None
        cache_dir = os.environ.get("HF_HOME")
        self.backbone = AutoModel.from_pretrained(
            cfg.pretrained_name,
            cache_dir=cache_dir,
            local_files_only=bool(cache_dir),
            use_kernels=False,
        )
        # Always maintain FP32 master weights (modern HF checkpoints like EdgeCoder/Ettin/UltraBERT
        # often ship in bf16/fp16; keeping FP32 master weights ensures AMP stability, eval parity, and ONNX export).
        self.backbone = self.backbone.float()
        if hasattr(self.backbone, "set_use_kernels"):
            self.backbone.set_use_kernels(False)
        if cfg.pretrained_num_layers is not None and hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            self.backbone.encoder.layer = nn.ModuleList(
                list(self.backbone.encoder.layer)[: cfg.pretrained_num_layers]
            )
            if hasattr(self.backbone.config, "num_hidden_layers"):
                self.backbone.config.num_hidden_layers = cfg.pretrained_num_layers
        enc_hidden = int(self.backbone.config.hidden_size)
        if cfg.freeze_encoder:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.proj = nn.Linear(enc_hidden, cfg.d_model) if enc_hidden != cfg.d_model else nn.Identity()
        self.rat_layers = nn.ModuleList(
            [
                RATEncoderLayer(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.dropout, num_rels=cfg.num_rat_relations)
                for _ in range(cfg.n_rat_adapter_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        rel_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = self.proj(out)
        key_padding_mask = attention_mask == 0
        for layer in self.rat_layers:
            x = layer(x, rel_ids, key_padding_mask=key_padding_mask)
        return self.final_ln(x)


class PointerIRModel(nn.Module):
    """Schema-conditioned Encoder + Dynamic Pointer-IR Autoregressive Decoder."""

    def __init__(self, cfg: PointerIRModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.mode == "scratch":
            self.encoder: nn.Module = FactorizedRATEncoder(cfg)
        elif cfg.mode == "pretrained":
            self.encoder = PretrainedRATEncoder(cfg)
        else:
            raise ValueError(f"Unknown mode: {cfg.mode}")

        d = cfg.d_model
        # Decoder stack
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.n_dec_layers)
        self.dec_ln = nn.LayerNorm(d)
        self.dec_pos_emb = nn.Embedding(cfg.max_dec_len, d)

        # Input embeddings for decoder steps (fixed IR tokens + dynamic pointer projections)
        self.ir_emb = nn.Embedding(cfg.ir_vocab_size, d, padding_idx=0)
        self.table_in_proj = nn.Linear(d, d)
        self.col_in_proj = nn.Linear(d, d)
        self.fk_combine = nn.Linear(2 * d, d)
        self.span_in_proj = nn.Linear(d, d)

        # Output scoring heads over unified dynamic action space
        self.ir_out = nn.Linear(d, cfg.ir_vocab_size)
        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.span_q = nn.Linear(d, d)
        self.span_k = nn.Linear(d, d)

        # Optional training-only auxiliary schema-item linking heads (0 inference latency/export cost)
        if cfg.use_aux_linking:
            self.aux_table_link: Optional[nn.Linear] = nn.Linear(d, 1)
            self.aux_col_link: Optional[nn.Linear] = nn.Linear(d, 1)
        else:
            self.aux_table_link = None
            self.aux_col_link = None

    def _build_dynamic_banks(
        self,
        enc_h: torch.Tensor,
        encoded: EncodedInput,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract table, column, FK, and question-word representation banks for one item."""
        # enc_h: (S, D)
        device = enc_h.device
        t_idx = torch.tensor(encoded.t_anchor_pos, dtype=torch.long, device=device)
        c_idx = torch.tensor(encoded.c_anchor_pos, dtype=torch.long, device=device)
        q_idx = torch.tensor(encoded.q_anchor_pos, dtype=torch.long, device=device)

        h_tables = enc_h[t_idx]  # (M, D)
        h_cols = enc_h[c_idx]    # (N, D)
        h_q = enc_h[q_idx]       # (L, D)

        if encoded.fk_pairs:
            f_from = torch.tensor([p[0] for p in encoded.fk_pairs], dtype=torch.long, device=device)
            f_to = torch.tensor([p[1] for p in encoded.fk_pairs], dtype=torch.long, device=device)
            h_fks = self.fk_combine(torch.cat([enc_h[f_from], enc_h[f_to]], dim=-1))  # (F, D)
        else:
            h_fks = enc_h.new_zeros((0, enc_h.size(-1)))
        return h_tables, h_cols, h_fks, h_q

    def _embed_action_ids(
        self,
        action_ids: torch.Tensor,
        action_space: ActionSpace,
        h_tables: torch.Tensor,
        h_cols: torch.Tensor,
        h_fks: torch.Tensor,
        h_q: torch.Tensor,
    ) -> torch.Tensor:
        """Embed a sequence of dynamic action IDs into (T, D) decoder input vectors."""
        # Build unified lookup bank of size (A, D) for this example
        fixed_bank = self.ir_emb.weight  # (V_ir, D)
        parts = [
            fixed_bank,
            self.table_in_proj(h_tables),
            self.col_in_proj(h_cols),
        ]
        if h_fks.size(0) > 0:
            parts.append(h_fks)
        parts.append(self.span_in_proj(h_q))
        action_bank = torch.cat(parts, dim=0)  # (A, D)
        return action_bank[action_ids]

    def _score_actions(
        self,
        dec_h: torch.Tensor,
        h_tables: torch.Tensor,
        h_cols: torch.Tensor,
        h_fks: torch.Tensor,
        h_q: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unified logits (T, A) over fixed IR vocab + @T* + @C* + @FK* + q_pos."""
        scale = 1.0 / math.sqrt(self.cfg.d_model)
        fixed_logits = self.ir_out(dec_h)  # (T, V_ir)

        schema_parts = [h_tables, h_cols]
        if h_fks.size(0) > 0:
            schema_parts.append(h_fks)
        schema_bank = torch.cat(schema_parts, dim=0)  # (M+N+F, D)
        schema_logits = torch.matmul(self.ptr_q(dec_h), self.ptr_k(schema_bank).transpose(-2, -1)) * scale
        span_logits = torch.matmul(self.span_q(dec_h), self.span_k(h_q).transpose(-2, -1)) * scale
        return torch.cat([fixed_logits, schema_logits, span_logits], dim=-1)  # (T, A)

    def forward_batch_loss(
        self,
        input_ids: torch.Tensor,
        rel_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        encoded_list: Sequence[EncodedInput],
        action_spaces: Sequence[ActionSpace],
        target_action_seqs: Sequence[List[int]],
        label_smoothing: float = 0.05,
        aux_table_targets: Optional[Sequence[List[float]]] = None,
        aux_col_targets: Optional[Sequence[List[float]]] = None,
        aux_loss_weight: float = 0.5,
        rat_lex_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        """
        Batched encoder forward + batched padded decoder forward + per-example dynamic action CE loss
        + optional training-only auxiliary schema-linking BCE loss and RAT lexical-match dropout.
        """
        device = input_ids.device
        # Optional RAT lexical-match edge dropout (rel IDs 7..13 are exact/stem/partial lexical links)
        if self.training and rat_lex_drop_prob > 0.0:
            is_lex = (rel_ids >= 7) & (rel_ids <= 13)
            drop_mask = is_lex & (torch.rand_like(rel_ids.float()) < rat_lex_drop_prob)
            rel_ids = rel_ids.masked_fill(drop_mask, 0)

        enc_memory = self.encoder(input_ids, rel_ids, attention_mask)  # (B, S, D)
        B = enc_memory.size(0)

        # Build decoder inputs (teacher forcing: seq[:-1] -> predict seq[1:])
        dec_in_vecs: List[torch.Tensor] = []
        banks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        lengths: List[int] = []

        for b in range(B):
            h_t, h_c, h_fk, h_q = self._build_dynamic_banks(enc_memory[b], encoded_list[b])
            banks.append((h_t, h_c, h_fk, h_q))
            inp_ids = torch.tensor(target_action_seqs[b][:-1], dtype=torch.long, device=device)
            lengths.append(inp_ids.numel())
            dec_in_vecs.append(self._embed_action_ids(inp_ids, action_spaces[b], h_t, h_c, h_fk, h_q))

        max_t = max(lengths)
        D = enc_memory.size(-1)
        padded_dec_in = enc_memory.new_zeros((B, max_t, D))
        tgt_key_padding_mask = torch.ones((B, max_t), dtype=torch.bool, device=device)
        for b, vec in enumerate(dec_in_vecs):
            L_b = vec.size(0)
            padded_dec_in[b, :L_b] = vec
            tgt_key_padding_mask[b, :L_b] = False

        pos = torch.arange(max_t, device=device).unsqueeze(0).expand(B, max_t)
        padded_dec_in = padded_dec_in + self.dec_pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(max_t, device=device)
        mem_key_padding_mask = attention_mask == 0

        dec_out = self.dec_ln(
            self.decoder(
                tgt=padded_dec_in,
                memory=enc_memory,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=mem_key_padding_mask,
            )
        )  # (B, max_t, D)

        losses: List[torch.Tensor] = []
        aux_losses: List[torch.Tensor] = []
        pos_w_t = torch.tensor(2.0, device=device)
        pos_w_c = torch.tensor(3.0, device=device)

        for b in range(B):
            L_b = lengths[b]
            h_t, h_c, h_fk, h_q = banks[b]
            logits = self._score_actions(dec_out[b, :L_b], h_t, h_c, h_fk, h_q)  # (L_b, A_b)
            targets = torch.tensor(target_action_seqs[b][1:], dtype=torch.long, device=device)
            losses.append(F.cross_entropy(logits, targets, label_smoothing=label_smoothing))

            if (
                self.aux_table_link is not None
                and self.aux_col_link is not None
                and aux_table_targets is not None
                and aux_col_targets is not None
            ):
                t_logits = self.aux_table_link(h_t).squeeze(-1)
                c_logits = self.aux_col_link(h_c).squeeze(-1)
                y_t = torch.tensor(aux_table_targets[b], dtype=t_logits.dtype, device=device)
                y_c = torch.tensor(aux_col_targets[b], dtype=c_logits.dtype, device=device)
                lt = F.binary_cross_entropy_with_logits(t_logits, y_t, pos_weight=pos_w_t)
                lc = F.binary_cross_entropy_with_logits(c_logits, y_c, pos_weight=pos_w_c)
                aux_losses.append(0.5 * (lt + lc))

        dec_loss = torch.stack(losses).mean()
        if aux_losses and aux_loss_weight > 0.0:
            return dec_loss + aux_loss_weight * torch.stack(aux_losses).mean()
        return dec_loss

    def forward_batch_logits(
        self,
        input_ids: torch.Tensor,
        rel_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        encoded_list: Sequence[EncodedInput],
        action_spaces: Sequence[ActionSpace],
        target_action_seqs: Sequence[List[int]],
        rat_lex_drop_prob: float = 0.0,
    ) -> List[torch.Tensor]:
        """Return per-example step logit tensors `(L_b, A_b)` for soft-logit KL knowledge distillation."""
        device = input_ids.device
        if self.training and rat_lex_drop_prob > 0.0:
            is_lex = (rel_ids >= 7) & (rel_ids <= 13)
            drop_mask = is_lex & (torch.rand_like(rel_ids.float()) < rat_lex_drop_prob)
            rel_ids = rel_ids.masked_fill(drop_mask, 0)
        enc_memory = self.encoder(input_ids, rel_ids, attention_mask)
        B = enc_memory.size(0)

        dec_in_vecs: List[torch.Tensor] = []
        banks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        lengths: List[int] = []
        for b in range(B):
            h_t, h_c, h_fk, h_q = self._build_dynamic_banks(enc_memory[b], encoded_list[b])
            banks.append((h_t, h_c, h_fk, h_q))
            inp_ids = torch.tensor(target_action_seqs[b][:-1], dtype=torch.long, device=device)
            lengths.append(inp_ids.numel())
            dec_in_vecs.append(self._embed_action_ids(inp_ids, action_spaces[b], h_t, h_c, h_fk, h_q))

        max_t = max(lengths)
        D = enc_memory.size(-1)
        padded_dec_in = enc_memory.new_zeros((B, max_t, D))
        tgt_key_padding_mask = torch.ones((B, max_t), dtype=torch.bool, device=device)
        for b, vec in enumerate(dec_in_vecs):
            L_b = vec.size(0)
            padded_dec_in[b, :L_b] = vec
            tgt_key_padding_mask[b, :L_b] = False

        pos = torch.arange(max_t, device=device).unsqueeze(0).expand(B, max_t)
        padded_dec_in = padded_dec_in + self.dec_pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(max_t, device=device)
        mem_key_padding_mask = attention_mask == 0

        dec_out = self.dec_ln(
            self.decoder(
                tgt=padded_dec_in,
                memory=enc_memory,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=mem_key_padding_mask,
            )
        )

        out_logits: List[torch.Tensor] = []
        for b in range(B):
            L_b = lengths[b]
            h_t, h_c, h_fk, h_q = banks[b]
            out_logits.append(self._score_actions(dec_out[b, :L_b], h_t, h_c, h_fk, h_q))
        return out_logits

    @torch.no_grad()
    def decode_constrained(
        self,
        encoded: EncodedInput,
        schema: Schema,
        num_q_tokens: int,
        device: torch.device,
        type_constrained: bool = True,
        max_steps: int = 48,
        abstain_threshold: Optional[float] = None,
    ) -> List[str]:
        """Greedy autoregressive decoding strictly constrained by PointerIRGrammarMask."""
        self.eval()
        input_ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
        rel_ids = torch.tensor([encoded.rel_matrix], dtype=torch.long, device=device)
        attn_mask = torch.ones_like(input_ids)

        enc_memory = self.encoder(input_ids, rel_ids, attn_mask)  # (1, S, D)
        h_t, h_c, h_fk, h_q = self._build_dynamic_banks(enc_memory[0], encoded)
        allow_v12 = self.cfg.ir_vocab_size > V11_IR_VOCAB_SIZE
        eff_max_steps = min(max_steps if not allow_v12 else max(max_steps, 88), self.cfg.max_dec_len - 1)
        action_space = build_action_space(schema, num_q_tokens, ir_vocab_size=self.cfg.ir_vocab_size)
        mask = PointerIRGrammarMask(
            schema, num_q_tokens, type_constrained=type_constrained, allow_v12=allow_v12
        )

        prefix_toks: List[str] = ["<BOS>"]
        prefix_ids: List[int] = [FIXED_IR_TO_ID["<BOS>"]]

        for step in range(eff_max_steps):
            allowed = mask.allowed_tokens(prefix_toks)
            if not allowed:
                break
            inp = torch.tensor(prefix_ids, dtype=torch.long, device=device)
            dec_in = self._embed_action_ids(inp, action_space, h_t, h_c, h_fk, h_q).unsqueeze(0)
            T = dec_in.size(1)
            pos = torch.arange(T, device=device).unsqueeze(0)
            dec_in = dec_in + self.dec_pos_emb(pos)
            causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=device)
            dec_h = self.dec_ln(self.decoder(tgt=dec_in, memory=enc_memory, tgt_mask=causal_mask))
            logits = self._score_actions(dec_h[0, -1:], h_t, h_c, h_fk, h_q)[0]  # (A,)

            # Apply exact grammar mask
            allowed_ids = [action_space.tok_to_id[t] for t in allowed if t in action_space.tok_to_id]
            masked = torch.full_like(logits, float("-inf"))
            idx_t = torch.tensor(allowed_ids, dtype=torch.long, device=device)
            masked[idx_t] = logits[idx_t]

            # Optional calibrated abstention threshold at step 0 (right after <BOS>)
            if step == 0 and abstain_threshold is not None:
                probs = F.softmax(masked.float(), dim=-1)
                abs_ids = [
                    action_space.tok_to_id[t]
                    for t in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>")
                    if t in allowed
                ]
                p_abstain = float(sum(probs[i].item() for i in abs_ids))
                if p_abstain < abstain_threshold:
                    for i in abs_ids:
                        masked[i] = float("-inf")

            next_id = int(torch.argmax(masked).item())
            next_tok = action_space.id_to_tok[next_id]
            prefix_ids.append(next_id)
            prefix_toks.append(next_tok)
            if next_tok == "<EOS>":
                break

        return prefix_toks

    @torch.no_grad()
    def decode_beam(
        self,
        encoded: EncodedInput,
        schema: Schema,
        num_q_tokens: int,
        device: torch.device,
        beam_size: int = 4,
        type_constrained: bool = True,
        max_steps: int = 48,
        abstain_threshold: Optional[float] = None,
        length_penalty: float = 0.6,
    ) -> Tuple[List[Tuple[List[str], float]], float]:
        """
        Grammar-masked beam search returning:
          - sorted list of (token_sequence, length_normalized_score)
          - p_abstain (total probability mass on <ABSTAIN_*> at step 0 for risk-coverage analysis)
        """
        self.eval()
        input_ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
        rel_ids = torch.tensor([encoded.rel_matrix], dtype=torch.long, device=device)
        attn_mask = torch.ones_like(input_ids)

        enc_memory = self.encoder(input_ids, rel_ids, attn_mask)  # (1, S, D)
        h_t, h_c, h_fk, h_q = self._build_dynamic_banks(enc_memory[0], encoded)
        allow_v12 = self.cfg.ir_vocab_size > V11_IR_VOCAB_SIZE
        eff_max_steps = min(max_steps if not allow_v12 else max(max_steps, 88), self.cfg.max_dec_len - 1)
        action_space = build_action_space(schema, num_q_tokens, ir_vocab_size=self.cfg.ir_vocab_size)
        mask = PointerIRGrammarMask(
            schema, num_q_tokens, type_constrained=type_constrained, allow_v12=allow_v12
        )

        # Beam item: (sum_logprob, prefix_toks, prefix_ids, finished)
        beams: List[Tuple[float, List[str], List[int], bool]] = [
            (0.0, ["<BOS>"], [FIXED_IR_TO_ID["<BOS>"]], False)
        ]
        p_abstain = 0.0

        for step in range(eff_max_steps):
            if all(b[3] for b in beams):
                break
            candidates: List[Tuple[float, List[str], List[int], bool]] = []
            for score, p_toks, p_ids, done in beams:
                if done:
                    candidates.append((score, p_toks, p_ids, True))
                    continue
                allowed = mask.allowed_tokens(p_toks)
                if not allowed:
                    candidates.append((score, p_toks, p_ids, True))
                    continue
                inp = torch.tensor(p_ids, dtype=torch.long, device=device)
                dec_in = self._embed_action_ids(inp, action_space, h_t, h_c, h_fk, h_q).unsqueeze(0)
                T = dec_in.size(1)
                pos = torch.arange(T, device=device).unsqueeze(0)
                dec_in = dec_in + self.dec_pos_emb(pos)
                causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=device)
                dec_h = self.dec_ln(self.decoder(tgt=dec_in, memory=enc_memory, tgt_mask=causal_mask))
                logits = self._score_actions(dec_h[0, -1:], h_t, h_c, h_fk, h_q)[0]

                allowed_ids = [action_space.tok_to_id[t] for t in allowed if t in action_space.tok_to_id]
                masked = torch.full_like(logits, float("-inf"))
                idx_t = torch.tensor(allowed_ids, dtype=torch.long, device=device)
                masked[idx_t] = logits[idx_t]
                log_probs = F.log_softmax(masked.float(), dim=-1)

                if step == 0:
                    abs_ids = [
                        action_space.tok_to_id[t]
                        for t in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>")
                        if t in allowed
                    ]
                    p_abstain = float(sum(math.exp(log_probs[i].item()) for i in abs_ids))
                    if abstain_threshold is not None:
                        if p_abstain < abstain_threshold:
                            for i in abs_ids:
                                masked[i] = float("-inf")
                            log_probs = F.log_softmax(masked.float(), dim=-1)
                        else:
                            # Force abstention beam to win cleanly if above threshold
                            for i in allowed_ids:
                                if i not in abs_ids:
                                    masked[i] = float("-inf")
                            log_probs = F.log_softmax(masked.float(), dim=-1)

                k = min(beam_size, len(allowed_ids))
                top_vals, top_idx = torch.topk(log_probs, k=k)
                for lp, aid in zip(top_vals.tolist(), top_idx.tolist()):
                    if not math.isfinite(lp):
                        continue
                    tok = action_space.id_to_tok[aid]
                    candidates.append((score + lp, p_toks + [tok], p_ids + [aid], tok == "<EOS>"))

            # Rank by length-normalized score
            candidates.sort(
                key=lambda item: item[0] / (max(1, len(item[1]) - 1) ** length_penalty),
                reverse=True,
            )
            beams = candidates[:beam_size]

        ranked = [
            (toks, score / (max(1, len(toks) - 1) ** length_penalty))
            for score, toks, _ids, _done in beams
        ]
        return ranked, p_abstain


def warm_start_v11_into_v12(model: PointerIRModel, v11_state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """
    Losslessly warm-start a Pointer-IR v1.2 model (ir_vocab_size=71, max_dec_len=96)
    from a trained v1.1 checkpoint (ir_vocab_size=54, max_dec_len=64).
    Copies all identical tensors verbatim and slices prefix rows for expanded IR/position tables.
    """
    cur = model.state_dict()
    exact_copied = 0
    sliced_copied = 0
    skipped = 0
    with torch.no_grad():
        for k, src in v11_state_dict.items():
            if k not in cur:
                skipped += 1
                continue
            dst = cur[k]
            if src.shape == dst.shape:
                dst.copy_(src.to(dtype=dst.dtype, device=dst.device))
                exact_copied += 1
            elif src.ndim == dst.ndim and all(s <= d for s, d in zip(src.shape, dst.shape)):
                slices = tuple(slice(0, s) for s in src.shape)
                dst[slices].copy_(src.to(dtype=dst.dtype, device=dst.device))
                sliced_copied += 1
            else:
                skipped += 1
    model.load_state_dict(cur, strict=True)
    return {"exact_copied": exact_copied, "sliced_copied": sliced_copied, "skipped": skipped}


def count_parameters_breakdown(model: nn.Module) -> Dict[str, int]:
    """Exact parameter accounting with zero omitted embeddings, norms, or heads."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = 0
    enc = 0
    dec = 0
    heads = 0
    for name, p in model.named_parameters():
        n = p.numel()
        if "tok_emb" in name or "emb_proj" in name or "embeddings" in name or "pos_emb" in name:
            emb += n
        elif name.startswith("encoder."):
            enc += n
        elif name.startswith("decoder.") or name.startswith("dec_"):
            dec += n
        else:
            heads += n
    return {
        "total": total,
        "trainable": trainable,
        "embeddings": emb,
        "encoder_body": enc,
        "decoder_body": dec,
        "heads": heads,
    }
