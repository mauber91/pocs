"""
P1 Direct-SQL Encoder-Decoder Control (~30M total params).

Uses the exact same FactorizedRATEncoder backbone as P2 (EncDec-30M-Scratch), but decodes
SQLite SQL text tokens directly via BPE vocabulary instead of Pointer-IR — providing a clean
controlled A/B test of H1-v2 (Pointer-IR vs. Direct SQL at matched ~30M parameter budget).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pointer_ir_model import FactorizedRATEncoder, PointerIRModelConfig


@dataclass
class DirectSQLModelConfig:
    vocab_size: int = 16384
    emb_dim: int = 192
    d_model: int = 384
    d_ff: int = 1536
    n_heads: int = 6
    n_enc_layers: int = 8
    n_dec_layers: int = 5
    max_seq_len: int = 384
    max_dec_len: int = 160
    dropout: float = 0.1
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2


class DirectSQLModel(nn.Module):
    """Matched-capacity ~30M Factorized-Embedding Enc-Dec generating SQLite SQL tokens directly."""

    def __init__(self, cfg: DirectSQLModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        enc_cfg = PointerIRModelConfig(
            mode="scratch",
            vocab_size=cfg.vocab_size,
            emb_dim=cfg.emb_dim,
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            n_heads=cfg.n_heads,
            n_enc_layers=cfg.n_enc_layers,
            n_dec_layers=cfg.n_dec_layers,
            max_seq_len=cfg.max_seq_len,
            max_dec_len=cfg.max_dec_len,
            dropout=cfg.dropout,
        )
        self.encoder = FactorizedRATEncoder(enc_cfg)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.n_dec_layers)
        self.dec_ln = nn.LayerNorm(cfg.d_model)
        self.dec_pos_emb = nn.Embedding(cfg.max_dec_len, cfg.d_model)
        # Weight-tied factorized LM head (reuses encoder.tok_emb + projects d_model -> emb_dim -> vocab)
        self.lm_proj = nn.Linear(cfg.d_model, cfg.emb_dim, bias=False)

    def _lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(self.lm_proj(h), self.encoder.tok_emb.weight)

    def forward_loss(
        self,
        input_ids: torch.Tensor,
        rel_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_ids: torch.Tensor,
        label_smoothing: float = 0.05,
    ) -> torch.Tensor:
        enc_memory = self.encoder(input_ids, rel_ids, attention_mask)
        dec_in_ids = target_ids[:, :-1]
        labels = target_ids[:, 1:]

        B, T = dec_in_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        dec_in = self.encoder.emb_proj(self.encoder.tok_emb(dec_in_ids)) + self.dec_pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=input_ids.device)
        tgt_pad = dec_in_ids == self.cfg.pad_token_id
        mem_pad = attention_mask == 0

        dec_out = self.dec_ln(
            self.decoder(
                tgt=dec_in,
                memory=enc_memory,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=tgt_pad,
                memory_key_padding_mask=mem_pad,
            )
        )
        logits = self._lm_logits(dec_out)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=self.cfg.pad_token_id,
            label_smoothing=label_smoothing,
        )

    @torch.no_grad()
    def decode_greedy(
        self,
        input_ids: torch.Tensor,
        rel_ids: torch.Tensor,
        max_steps: int = 128,
    ) -> List[int]:
        self.eval()
        device = input_ids.device
        attn_mask = torch.ones_like(input_ids)
        enc_memory = self.encoder(input_ids, rel_ids, attn_mask)
        gen: List[int] = [self.cfg.bos_token_id]
        for _ in range(max_steps):
            cur = torch.tensor([gen], dtype=torch.long, device=device)
            T = cur.size(1)
            pos = torch.arange(T, device=device).unsqueeze(0)
            dec_in = self.encoder.emb_proj(self.encoder.tok_emb(cur)) + self.dec_pos_emb(pos)
            causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=device)
            dec_h = self.dec_ln(self.decoder(tgt=dec_in, memory=enc_memory, tgt_mask=causal_mask))
            next_id = int(torch.argmax(self._lm_logits(dec_h[:, -1, :]), dim=-1).item())
            gen.append(next_id)
            if next_id == self.cfg.eos_token_id:
                break
        return gen
