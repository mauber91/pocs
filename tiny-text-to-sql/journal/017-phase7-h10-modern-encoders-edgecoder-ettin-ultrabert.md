# Journal Entry #017 — Phase 7 (`H10`): Modern 2025/2026 Encoder Bake-Off (`EdgeCoder`, `Ettin`, `UltraBERT`), GRPO & SwiGLU Weight-Only Quantization

| Field | Value |
| --- | --- |
| **Entry ID** | `017` |
| **Date** | `2026-12-31` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 7 — `H10` Modern Encoder Bake-Off, GRPO & 2-Tier Pure-CPU Pareto Frontier (Post-Capstone) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed (`80.62%` Official Spider Dev Milestone; 2-Tier Pareto Frontier; Sealed Test Frozen)** — Controlled 4-way cold 6-epoch SFT bake-off on the exact `30,607`-row / `16,350`-`db_id` Value-Grounded Pointer-IR v1.1 corpus (strictly `0%` Spider Dev peeking; checkpoint selection on Synthetic v2 `val_unseen_schema + val_cross_synth` only): `M1_EdgeCoder_31M` (`36.51M`), `M2_Ettin_32M` (`37.36M`), `M3_Ettin_68M` (`80.39M`), and `M4_UltraBERT_150M` (`163.37M`), followed by Execution-Verified GRPO (`RLVR`) on compact (`M1_EdgeCoder_31M`) and overall (`M4_UltraBERT_150M`) winners. **`M4_UltraBERT_150M_GRPO`** broke the **`80%`** barrier on Official Spider Dev (`n=583`, 20 unseen `.sqlite` DBs): **`79.07%`** Greedy / **`80.62%`** Compile-Verified Beam-8 Top-1 (`470/583`, **`92.11%`** Orac8, `74.0%` paired-150 = **`94.9%`** of `26.4B` `Inkling-2-Mini` at **`162×`** smaller!), **`64.56%`** Greedy / **`67.19%`** Compile-Verified Beam-8 Spider-Syn (`82.63%` Orac8), **`100.0%`** `H3`, and **`100.0% / 93.0%`** cross-schema safety. **Tier-1 Browser/WASM champion unchanged:** **`P3a_H9_GRPO_19M`** (`21.39 MB` INT8, `17.26 ms`, `72.73%` CPU / `76.84%` `MBR+NE`) beats **`M1_EdgeCoder_31M_GRPO`** (`53.83 MB` INT8, `22.21 ms`, `69.81%` CPU / `73.07%` `MBR+NE`). **Major negative result & fix:** Both naive per-tensor `QUInt8` (`163.71 MB` → **`25.39%`** EX) and per-channel `QInt8` (`164.49 MB` → **`24.87%`** EX) dynamic `A8` activation quantization collapsed 24-layer SwiGLU `UltraBERT-150M`; ORT Block-32 **Weight-Only `W4A32`** (`MatMulNBitsQuantizer`) rescued **`78.90%`** Spider Dev Greedy EX (`-0.17 pp` vs FP32), `100.0%` IID, and `79.33%` Unseen Schema at **`227.29 MB`** / **`94.31 ms`** pure-CPU p50 (**`74×`** smaller and **`114×`** faster than `16.45 GiB` `Inkling-2-Mini`). **`test_sealed.jsonl` remained permanently frozen.** |
| **Prior entries & capstone** | [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) (`H9` `16,350` Schemas & `MBR+NE`) · [`015`](015-phase5-h8-value-grounding-and-execution-verified-grpo.md) (`H8` Value+RLVR) · [`014`](014-final-sealed-test-capstone-evaluation.md) (Final Sealed-Test Capstone, untouched) · [`v2/REPORT.md`](../v2/REPORT.md#L199-L218) (Phase 7 `H10` Addendum) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Core scripts & modules** | [`../scripts/train_h10_encoder_bakeoff.py`](../scripts/train_h10_encoder_bakeoff.py) · [`../scripts/train_h10_grpo_winners.py`](../scripts/train_h10_grpo_winners.py) · [`../scripts/eval_h10_eg_beam8.py`](../scripts/eval_h10_eg_beam8.py) · [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py) · [`../scripts/quantize_ultrabert_weight_only.py`](../scripts/quantize_ultrabert_weight_only.py) · [`../tiny_text_to_sql/models/tokenization.py`](../tiny_text_to_sql/models/tokenization.py) · [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py) |
| **Checkpoints & result artifacts** | [`../data/results/h10_modern_encoders_results.json`](../data/results/h10_modern_encoders_results.json) (`32,836` B) · [`../data/results/h10_edgecoder31m_onnx_report.json`](../data/results/h10_edgecoder31m_onnx_report.json) (`3,788` B) · [`../data/results/h10_ultrabert150m_onnx_report.json`](../data/results/h10_ultrabert150m_onnx_report.json) (`6,611` B) · `checkpoints/h10/M1_EdgeCoder_31M_SFT.pt` (`84,057,192` B, *bf16 backbone*) · `checkpoints/h10/M1_EdgeCoder_31M_GRPO.pt` (`146,129,887` B) · `checkpoints/h10/M2_Ettin_32M_SFT.pt` (`149,489,421` B) · `checkpoints/h10/M3_Ettin_68M_SFT.pt` (`321,626,055` B) · `checkpoints/h10/M4_UltraBERT_150M_SFT.pt` (`653,608,195` B) · `checkpoints/h10/M4_UltraBERT_150M_GRPO.pt` (`653,608,589` B) |
| **Chart & roadmap** | [`../results/charts/12_h10_modern_encoders_frontier.png`](../results/charts/12_h10_modern_encoders_frontier.png) (`654,938` B) · Future encoder-decoder note: [`../v2/REPORT.md`](../v2/REPORT.md#L126) (`google/t5gemma-2-270m-270m` / `T5Gemma-Small`) |

---

## Abstract

In **Phase 7 (`H10`)**, we tested whether modern 2025/2026 open encoder backbones could push our leak-free Value-Grounded Pointer-IR v1.1 pipeline past **`80%`** SQLite execution accuracy (`EX`) on official unseen Spider Dev databases (`n=583`) and establish a stronger compact browser model than `P3a_H9_GRPO_19M` (`21.39 MB`). We executed a controlled 4-way cold 6-epoch SFT bake-off on the exact `30,607`-row / `16,350`-`db_id` H9 corpus (`EdgeCoder-31M`, `Ettin-32M`, `Ettin-68M`, and `UltraBERT-150M`), ran Execution-Verified GRPO (`RLVR`) on the compact (`M1_EdgeCoder_31M`) and overall (`M4_UltraBERT_150M`) winners, ran a clean decoder ablation (`Greedy` vs. `Raw Beam-8` vs. `Compile-Verified Beam-8` vs. `EG-Beam-8` vs. `MBR+NE`), and benchmarked pure-CPU ONNX exports. **`M4_UltraBERT_150M_GRPO`** broke **`80%`** on Spider Dev (**`80.62%`** Compile-Verified Beam-8 Top-1, `79.07%` Greedy, `92.11%` Orac8; `67.19%` Spider-Syn) and — after diagnosing and fixing catastrophic `A8` activation-quantization collapse on 24-layer SwiGLU outliers via ORT Block-32 **Weight-Only `W4A32`** — reached **`78.90%` Greedy pure-CPU EX** at **`227.29 MB`** / **`94.31 ms` p50**. Meanwhile, **`P3a_H9_GRPO_19M` (`21.39 MB`, `17.26 ms`, `72.73%` CPU / `76.84%` `MBR+NE`)** defeated `M1_EdgeCoder_31M_GRPO` (`53.83 MB`, `22.21 ms`, `69.81%` CPU / `73.07%` `MBR+NE`), cleanly locking in a **2-tier local pure-CPU Pareto frontier**.

---

## 1. Research Context & Hypotheses

### 1.1 Starting Point from Phase 6 (`H9`)
Entry [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) left the 2020-era `ELECTRA-small` champion `P3a_H9_GRPO_19M` (`18.86M` params, `21.39 MB` ONNX INT8 CPU) at **`72.73%`** CPU INT8 Greedy / **`74.10%`** GPU Greedy / **`75.81%`** Beam-8 Top-1 / **`76.84%`** `MBR+NE` on Spider Dev (`n=583`, `89.37%` Beam-8 Oracle) and **`59.12%`** CPU / **`65.79%`** `MBR+NE` on Spider-Syn (`n=570`, `79.47%` Beam-8 Oracle). Two hypotheses motivated testing 2025/2026 encoder architectures on the exact same `30,607`-row / `16,350`-`db_id` corpus:

- **`H10a` (Compact Browser Upgrade, `31M–68M`):** Modern pretraining recipes — specifically ModernELECTRA replaced-token detection + DeBERTa-v2 disentangled attention (`knowledgator/EdgeCoder-31M`) or ModernBERT MLM with alternating local sliding-window attention (`jhu-clsp/ettin-encoder-32m`, `jhu-clsp/ettin-encoder-68m`) — could surpass `18.86M` `P3a_H9_GRPO` on Spider Dev & Spider-Syn within a compact `<60 MB` INT8 browser budget. *(**Falsified for `<45 MB` browser deployment**; `P3a_H9_GRPO` retains the Tier-1 crown.)*
- **`H10b` (Local Edge / Desktop `80%+` Tier, `150M`):** Scaling to a modern 24-layer RoPE + SwiGLU full global-attention encoder (`dmis-lab/UltraBERT-150M`, `163.37M` total w/ RAT-SQL adapter + decoder) with Execution-Verified GRPO (`RLVR`) will push unseen Official Spider Dev EX past **`80%+`** while staying runnable in pure-CPU ONNX at `<250 MB` and `<100 ms`. *(**Confirmed!**)*
- **Roadmap note (preserved for follow-up):** We also scouted and logged Google's **`T5Gemma 2`** (`google/t5gemma-2-270m-270m`, `~370M` tied-embedding Gemma 3 encoder-decoder, gated on HF) and `T5Gemma-Small` (`~310M`) in [`v2/REPORT.md`](../v2/REPORT.md#L126) for a future generative encoder-decoder comparison.
- **Strict hygiene preserved:** `0%` Spider Dev peeking during training or checkpoint selection (only Synthetic v2 `val_unseen_schema` loss for SFT, and `0.5 * val_unseen_schema + 0.5 * xSynth` for GRPO). `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `LastWriteTimeUtc: 2026-12-27T04:13:23.5880563Z`) remained **permanently untouched**.

---

## 2. Methodology, Architecture Fixes & Artifacts

### 2.1 Environment & Hardware
- **OS / Runtime:** Windows · Python `3.13.13` · PyTorch `2.14.1+cu126` · Transformers `5.27.1` · SQLite `3.50.4` · ONNX `1.24.0` · ONNX Runtime `1.32.0`
- **GPU (Training / Rollouts):** `NVIDIA GeForce RTX 4090` (`24 GB`, `bfloat16` AMP)
- **CPU Inference Benchmark:** `ONNX Runtime CPUExecutionProvider`, `intra_op_num_threads=4`, `ORT_ENABLE_ALL`, pure NumPy + ONNX Runtime (zero PyTorch at inference time).
- **Seed:** `seed = 42` (`seed + 200` GRPO, `seed + 31` rollouts, `seed + 9` anchor, `seed + 100/+101` cross-schema negatives).

### 2.2 Infrastructure Bugs Caught & Fixed
1. **Missing `cls_token_id` in `UltraBERT-150M` tokenizer ([`tokenization.py`](../tiny_text_to_sql/models/tokenization.py#L73-L81)):**
   `UltraBERT-150M` ships with `cls_token_id = None` (using `bos_token_id = 0`, `sep/eos = 15`, `pad = 0`). `HFWordPieceWrapper` previously assumed `cls_token_id` and `pad_token_id` were always defined; fixed with safe fallbacks: `cls_id = cls_token_id ?? bos_token_id`, `sep_id = sep_token_id ?? eos_token_id`, `pad_id = pad_token_id ?? sep_id`.
2. **Native `bfloat16` master-weight mismatch ([`pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py#L172-L174)):**
   Modern HF checkpoints (`EdgeCoder`, `Ettin`, `UltraBERT`) can load in native `bfloat16` rather than `float32`, breaking AMP master-weight expectations, eval parity, and ONNX export. Added `self.backbone = self.backbone.float()` inside `PretrainedRATEncoder.__init__` so master weights stay in FP32 while autocast handles `bfloat16` compute.
   - *Transparency note on `M1_EdgeCoder_31M_SFT.pt`:* That checkpoint completed its 6 SFT epochs (`best_sel_loss = 0.1780`, epoch `5`, `1,072.0s`) *prior* to the FP32 cast fix — confirmed directly on disk by its smaller checkpoint size (`84,057,192` B vs. `146,129,887` B for FP32 `M1_EdgeCoder_31M_GRPO.pt`). It was cast to `.float()` (`train_h10_encoder_bakeoff.py` line `256`) for evaluation and loaded into FP32 master weights for GRPO.
3. **ONNX export compatibility & circular import fix ([`export_p3a_onnx.py`](../scripts/export_p3a_onnx.py#L312-L321), [`#L460-L463`](../scripts/export_p3a_onnx.py#L460-L463)):**
   Added `backbone.set_attn_implementation("eager")` and `backbone.config.reference_compile = False` so `ModernBERT`/`DeBERTa-v2`/`UltraBERT` export cleanly via `torch.onnx.export(..., opset_version=18, dynamo=True, external_data=False)`. Added `--eval-spider-exec` with a lazy `from scripts.eval_spider_exec import SpiderGoldCache` import to break a circular import with `eval_spider_exec.py`.
4. **Discrepancy caught in parameter accounting heuristic:**
   In `count_parameters_breakdown` (`pointer_ir_model.py` lines `655–662`), `embeddings` matches only parameter names containing `"tok_emb"`, `"emb_proj"`, `"embeddings"`, or `"pos_emb"`. Consequently, `M4_UltraBERT_150M`'s JSON breakdown logs `embeddings = 24,576` (`dec_pos_emb` = `64 × 384`) and folds its `49,152 × 768` token embedding table into `encoder_body = 154,877,784`. Total parameter count (`163,374,606`) is exact.

### 2.3 Stage 1 — 4-Way Cold 6-Epoch SFT Bake-Off ([`train_h10_encoder_bakeoff.py`](../scripts/train_h10_encoder_bakeoff.py))
All 4 contenders trained from scratch on the adapter/decoder + pretrained encoder weights over `30,607` rows (`16,350` unique `db_id`s), `max_seq_len=512`, `value_dropout_prob=0.15`, `epochs=6`, `dropout=0.10`, `num_rat_relations=18`, `n_rat_adapter_layers=2`, `n_dec_layers=3`, `label_smoothing=0.03`, `wd=0.01`, cosine decay w/ 8% warmup (`min 0.05×`), effective batch size `32`:

| Contender | HF Backbone | `d_model / d_ff / n_h` | `bs × ga` | `lr_enc / lr_other` | Params (`emb / enc / dec / heads`) | Best Ep (`sel_loss`) | Train Time |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_EdgeCoder_31M` | `knowledgator/EdgeCoder-31M` | `256 / 1024 / 4` | `32 × 1` | `8e-5 / 4e-4` | **`36.51M`** (`16.86 / 15.88 / 3.16 / 0.62M`) | `5` (`0.1780`) | `1,072.0s` |
| `M2_Ettin_32M` | `jhu-clsp/ettin-encoder-32m` | `256 / 1024 / 4` | `32 × 1` | `8e-5 / 4e-4` | **`37.36M`** (`19.36 / 14.22 / 3.16 / 0.62M`) | `2` (`0.2267`) | `897.3s` |
| `M3_Ettin_68M` | `jhu-clsp/ettin-encoder-68m` | `384 / 1536 / 6` | `32 × 1` | `6e-5 / 3.5e-4` | **`80.39M`** (`25.81 / 46.10 / 7.10 / 1.37M`) | `2` (`0.2016`) | `1,125.4s` |
| `M4_UltraBERT_150M` | `dmis-lab/UltraBERT-150M` | `384 / 1536 / 6` | `16 × 2` | `4e-5 / 3.5e-4` | **`163.37M`** (`0.02* / 154.88* / 7.10 / 1.37M`) | `3` (`0.2674`) | `1,732.7s` |

*\*Word embeddings of `UltraBERT-150M` are folded into `encoder_body` by the name-matching heuristic noted in §2.2.4.*

### 2.4 Stage 2 — Execution-Verified GRPO (`RLVR`) on Winners ([`train_h10_grpo_winners.py`](../scripts/train_h10_grpo_winners.py))
Applied the exact H9 clean joint Synthetic selection gate (`0.5 * val_unseen_schema + 0.5 * xSynth`, zero Spider Dev peeking) with `beam_size=6`, `max_synth_rows=900`, `kl_beta=0.04`, `clip_eps=0.20`, `sft_anchor_weight=0.20`, `groups_per_step=8`, `epochs=2`, balanced SFT anchor (`770` `comp_h3` + `750` `bal_abstain` + `1,200` `synth_train` + `1,400` `para_train` = `4,120` rows, `value_dropout_prob=0.10`), `lr_other=3e-5`, `lr_enc=8e-6` (`<50M`) or `5e-6` (`≥50M`), `anchor_bs=16` (`M1`) or `12` (`M4`):

- **`M1_EdgeCoder_31M_GRPO`:** `queries_rolled_out=4,714`, `contrastive_groups=4,266`, `rollout_seconds=952.6s` (`train_top1=89.82%`, `train_oracle=97.73%`).
  - **Ep1 (selected):** `pg=-0.0379`, `kl_k3=0.0569`, `us=77.67%`, `xSynth=95.0%`, **`joint=86.34`** (`656.8s` total RL).
  - Ep2: `pg=-0.0594`, `kl_k3=0.0758`, `us=77.33%`, `xSynth=93.0%`, `joint=85.16`.
- **`M4_UltraBERT_150M_GRPO`:** `queries_rolled_out=4,718`, `contrastive_groups=4,488`, `rollout_seconds=1,059.8s` (`train_top1=94.34%`, `train_oracle=99.03%`).
  - **Ep1 (selected):** `pg=-0.0917`, `kl_k3=0.0592`, `us=79.33%`, **`xSynth=100.0%`**, **`joint=89.66`** (`1,058.6s` total RL).
  - Ep2: `pg=-0.1080`, `kl_k3=0.0735`, `us=77.33%`, `xSynth=100.0%`, `joint=88.66`.

### 2.5 Stage 3 — Quantization Rescue Script ([`quantize_ultrabert_weight_only.py`](../scripts/quantize_ultrabert_weight_only.py))
Benchmarked three alternatives to naive per-tensor dynamic `QUInt8` on `M4_UltraBERT_150M_GRPO`'s FP32 ONNX graph:
1. Per-channel symmetric dynamic `QInt8` (`per_channel=True, reduce_range=True`).
2. ORT `MatMulNBitsQuantizer` **Weight-Only `W8A32`** (`bits=8, block_size=32, is_symmetric=True`, activations stay FP32).
3. ORT `MatMulNBitsQuantizer` **Weight-Only `W4A32`** (`bits=4, block_size=32, is_symmetric=True`, activations stay FP32).

---

## 3. Verification & Results

### 3.1 Official Spider Dev (`n=583`) & Spider-Syn (`n=570`) — 4-Way SFT Bake-Off + GRPO Winners vs. `H9` Reference
All metrics read verbatim from [`h10_modern_encoders_results.json`](../data/results/h10_modern_encoders_results.json), [`h9_expanded_reranker_results.json`](../data/results/h9_expanded_reranker_results.json), and [`p3a_h9_grpo_onnx_report.json`](../data/results/p3a_h9_grpo_onnx_report.json):

| Model | Params | Spider Dev Greedy | Dev **CV-B8*** | Dev `MBR+NE` | Dev Orac4 / Orac8 | Dev `p150` (B8 / MBR) | Syn Greedy | Syn **CV-B8*** | Syn `MBR+NE` | Syn Orac8 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H9_SFT` *(H9 ref)* | `18.86M` | `71.01%` | `72.73%` | `73.58%` | `83.88% / 88.51%` | `70.67% / 69.33%` | `58.42%` | `61.23%` | `63.16%` | `78.95%` |
| `P3a_H9_GRPO` *(H9 ref)* | `18.86M` | `74.10%` | `75.81%` | **`76.84%`** | `83.19% / 89.37%` | `74.00% / 73.33%` | `60.00%` | `62.46%` | **`65.79%`** | `79.47%` |
| `M1_EdgeCoder_31M` *(SFT)* | `36.51M` | `68.95%` | `71.18%` | `70.50%` | `85.25% / 88.34%` | `71.33% / 70.00%` | `56.49%` | `59.65%` | `60.35%` | `81.40%` |
| `M2_Ettin_32M` *(SFT)* | `37.36M` | `66.72%` | `68.78%` | `67.24%` | `81.82% / 87.99%` | `66.00% / 62.67%` | `48.25%` | `51.05%` | `50.88%` | `75.09%` |
| `M3_Ettin_68M` *(SFT)* | `80.39M` | `70.15%` | `71.87%` | `69.81%` | `81.30% / 86.45%` | `68.00% / 64.00%` | `55.44%` | `57.19%` | `55.09%` | `78.60%` |
| `M4_UltraBERT_150M` *(SFT)* | `163.37M` | `76.16%` | `78.39%` | `75.47%` | **`88.68% / 92.97%`** | `73.33% / 68.67%` | `61.75%` | `64.21%` | `63.86%` | **`82.81%`** |
| **`M1_EdgeCoder_31M_GRPO`** | `36.51M` | `71.36%` | `72.38%` | `73.07%` | `83.88% / 88.16%` | `71.33% / 70.00%` | `56.32%` | `59.30%` | `61.75%` | `79.65%` |
| **`M4_UltraBERT_150M_GRPO`** | **`163.37M`** | **`79.07%`** | **`80.62%`** (`470/583`) | `78.56%` | `87.65% / 92.11%` | **`74.00%`** / `72.67%` | **`64.56%`** | **`67.19%`** | `65.61%` | `82.63%` |
| *`Inkling-2-Mini` (`26.4B`)* | *`26,400M`* | — | — | — | — | *`78.00%` (`117/150`)* | — | — | — | *`75.33%` (`p150`)* |

*\*`CV-B8` = Compile-Verified Beam-8 Top-1 (`unsnapped[0]` from `extract_candidate_features`, which skips any beam failing `parse_ir`/`compile_ir`/abstention).*

**Key comparisons:**
- **Within the `31M–68M` SFT bake-off:** `M1_EdgeCoder_31M` (ModernELECTRA RTD + DeBERTa-v2 disentangled attention) beat `M2_Ettin_32M` (ModernBERT MLM + local sliding-window attention) by **`+2.23 pp` Greedy / `+2.40 pp` CV-B8 / `+3.26 pp` MBR+NE** on Spider Dev and **`+8.24 pp` Greedy / `+9.47 pp` MBR+NE** on Spider-Syn — and even beat **2.2× larger** `M3_Ettin_68M` on Spider-Syn (`56.49%` vs. `55.44%` Greedy, `60.35%` vs. `55.09%` MBR+NE), Orac8 (`88.34%` vs. `86.45%` Dev; `81.40%` vs. `78.60%` Syn), and `val_unseen_paraphrase` (`55.97%` vs. `47.10%`).
- **`M4_UltraBERT_150M` pre-GRPO surge:** Even before RLVR, 24-layer RoPE + SwiGLU full global attention surged to **`76.16%` Greedy / `78.39%` CV-B8 / `92.97%` Orac8 (`542/583`)** on Spider Dev.
- **`M4_UltraBERT_150M_GRPO` milestone:** Execution-Verified GRPO lifted Greedy **`+2.91 pp`** (`76.16% → 79.07%`), CV-B8 **`+2.23 pp`** (`78.39% → 80.62%`, **`470/583`**), and Spider-Syn CV-B8 **`+2.98 pp`** (`64.21% → 67.19%`), reaching **`74.00%`** on `paired_150` (**`94.9%`** of `26.4B` `Inkling-2-Mini`'s `78.00%` at **`162×`** fewer parameters!).

### 3.2 Synthetic v2 Validation & Cross-Schema Safety (`τ=0.85`)

| Model | `val_iid` (`n=194`) | `val_unseen_skeleton` (`H3`, `n=90`) | `val_unseen_schema` (`n=300`) | `val_unseen_paraphrase` (`n=293`) | `xSynth` (`n=100`) | `xSpider` (`n=100`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H9_GRPO` *(ref)* | `100.00%` | `100.00%` | `77.00%` (`fa=60, fc=0`) | **`60.41%`** (`fa=84, fc=1`) | `100.0%` | `92.0%` |
| `M1_EdgeCoder_31M` *(SFT)* | `100.00%` | `100.00%` | `78.33%` (`fa=56, fc=1`) | `55.97%` (`fa=109, fc=0`) | `94.0%` | `71.0%` |
| `M1_EdgeCoder_31M_GRPO` | `100.00%` | `100.00%` | `77.67%` (`fa=55, fc=1`) | `53.58%` (`fa=120, fc=0`) | `95.0%` | `81.0%` |
| `M2_Ettin_32M` *(SFT)* | `100.00%` | `100.00%` | `76.33%` (`fa=57, fc=0`) | `36.86%` (`fa=143, fc=3`) | `94.0%` | `76.0%` |
| `M3_Ettin_68M` *(SFT)* | `100.00%` | `100.00%` | `77.67%` (`fa=52, fc=0`) | `47.10%` (`fa=109, fc=4`) | `100.0%` | `71.0%` |
| `M4_UltraBERT_150M` *(SFT)* | `100.00%` | `100.00%` | `77.67%` (`fa=51, fc=0`) | `55.63%` (`fa=101, fc=0`) | `100.0%` | `93.0%` |
| **`M4_UltraBERT_150M_GRPO`** | **`100.00%`** | **`100.00%`** | **`79.33%`** (`fa=53, fc=0`) | `54.27%` (`fa=111, fc=0`) | **`100.0%`** | **`93.0%`** |

Every single H10 contender hit **`100.00%`** on both `val_iid` and unseen `H3` compositional skeletons (`90/90`). Notably, **`M4_UltraBERT_150M_GRPO`** also achieved **`0` false-confident errors (`fc=0`)** across all four Synthetic v2 splits and `99.94%` / `95.61%` mean `p_abstain` on `xSynth` / `xSpider` (5/5 exact on the qualitative probe suite).

### 3.3 Decoder Ablation on GRPO Winners (`eval_h10_eg_beam8.py` vs. `eval_spider_beam8_full`)

| Model & Split | Greedy | Raw Beam-8 Top-1* | **Compile-Verified Beam-8 Top-1** | `EG-Beam-8` (`margin=2.5`) | `MBR+NE` | Snapped (`EG`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H9_GRPO` — Spider Dev | `74.10%` | — | `75.81%` | — | **`76.84%`** | — |
| `M1_EdgeCoder_31M_GRPO` — Spider Dev | `71.36%` | — | `72.38%` | `71.53%` (`p150: 70.00%`) | **`73.07%`** | `5` |
| `M1_EdgeCoder_31M_GRPO` — Spider-Syn | `56.32%` | — | `59.30%` | `58.77%` (`p150: 57.33%`) | **`61.75%`** | `7` |
| **`M4_UltraBERT_150M_GRPO` — Spider Dev** | `79.07%` | `79.42%`* | **`80.62%`** (`470/583`) | `79.07%` (`p150: 71.33%`) | `78.56%` | `4` |
| **`M4_UltraBERT_150M_GRPO` — Spider-Syn** | `64.56%` | — | **`67.19%`** | `66.67%` (`p150: 62.00%`) | `65.61%` | `10` |

*\*`Raw Beam-8 Top-1 = 79.42%` is from the `eval_h10_eg_beam8.py` stdout log (the script persists `eg_beam8_ex_pct` and `eg_snapped_count` to JSON, not `b8_ok`). Note also a minor docstring/code mismatch in [`eval_h10_eg_beam8.py`](../scripts/eval_h10_eg_beam8.py#L3-L80): the module docstring says `max_logprob_margin=1.5`, while the inline comment and actual call pass `max_logprob_margin=2.5`.*

**Clean decoder finding:** Smaller, higher-variance encoders (`P3a_H9_GRPO`, `M1_EdgeCoder_31M_GRPO`) consistently gain **`+0.7` to `+2.5 pp`** from execution-consensus voting (`MBR+NE` over `CV-B8`). By contrast, well-calibrated **`M4_UltraBERT_150M_GRPO`** peaks with **`Compile-Verified Beam-8 Top-1` (`80.62%` Dev / `67.19%` Syn)**, outperforming `EG-Beam-8` (`-1.55 pp` Dev / `-0.52 pp` Syn) and `MBR+NE` (`-2.06 pp` Dev / `-1.58 pp` Syn) because the `0.15` empty/zero/NULL penalty occasionally overrides legitimate empty-result queries when the model's top-1 ranking is already sharp.

### 3.4 Pure-CPU ONNX Export, Parity & SwiGLU Quantization Collapse/Rescue
From [`h10_edgecoder31m_onnx_report.json`](../data/results/h10_edgecoder31m_onnx_report.json), [`h10_ultrabert150m_onnx_report.json`](../data/results/h10_ultrabert150m_onnx_report.json), and [`p3a_h9_grpo_onnx_report.json`](../data/results/p3a_h9_grpo_onnx_report.json):

| Model & Precision (`CPUExecutionProvider`, `4T`) | Bundle MB (incl. Tok) | Enc / Dec / Heads / Tok MB | Parity (Enc / Dec) | `val_iid` | `val_unseen` | Spider Dev EX Raw / IR (`p50 ms`) | Spider-Syn EX Raw / IR (`p50 ms`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H9_GRPO` INT8** *(Tier-1 Champ)* | **`21.39`** | `16.23 / 3.29 / 1.19 / 0.68` | `1.57e-5 / 9.54e-7` | `100.0%` | `76.00%` | **`72.73%`** / `73.24%` (**`17.26`**) | **`59.12%`** / `59.47%` (**`16.71`**) |
| `M1_EdgeCoder_31M_GRPO` FP32 | `149.74` | `126.77 / 12.35 / 2.37 / 8.25` | `3.40e-6 / 9.54e-7` | `100.0%` | `77.00%` | `71.36%` / `72.56%` (`24.57`) | `56.32%` / `56.67%` (`24.69`) |
| `M1_EdgeCoder_31M_GRPO` INT8 (`QUInt8`) | `53.83` | `41.10 / 3.29 / 1.19 / 8.25` | — | `100.0%` | `76.33%` | `69.81%` / `71.36%` (`22.21`) | `55.79%` / `56.14%` (`21.62`) |
| `M4_UltraBERT_150M_GRPO` FP32 | `629.95` | `593.94 / 27.41 / 5.24 / 3.36` | `8.58e-6 / 1.19e-6` | `100.0%` | `79.00%` | **`79.07%` / `80.10%`** (`92.19`) | **`64.56%` / `64.74%`** (`89.36`) |
| *`M4_UltraBERT_150M` Dynamic `QUInt8` (per-tensor)* | *`163.71`* | `150.66 / 7.07 / 2.62 / 3.36` | — | **`40.21%`** | **`26.00%`** | **`25.39%` / `26.59%`** (`82.73`) | **`18.42%` / `19.30%`** (`82.50`) |
| *`M4_UltraBERT_150M` Dynamic `QInt8` (per-channel)* | *`164.49`* | `151.37 / 7.14 / 2.62 / 3.36` | — | **`41.24%`** | **`26.00%`** | **`24.87%` / `25.90%`** (`51.78`) | **`17.02%` / `17.54%`** (`50.88`) |
| `M4_UltraBERT_150M_GRPO` **`W8A32`** (Block-32) | `286.49` | `272.54 / 7.97 / 2.62 / 3.36` | — | `100.0%` | `79.00%` | `78.90%` / `79.93%` (`272.59`) | `64.39%` / `64.56%` (`275.31`) |
| **`M4_UltraBERT_150M_GRPO` `W4A32`** (Block-32) | **`227.29`** | `216.71 / 4.60 / 2.62 / 3.36` | — | **`100.0%`** | **`79.33%`** | **`78.90%` / `79.93%`** (**`94.31`**) | **`62.81%` / `63.16%`** (**`94.04`**) |

*(Note: `M4_UltraBERT_150M_GRPO` `W4A32` Spider Dev `p95 = 190.40 ms`, Spider-Syn `p95 = 190.44 ms`; `W8A32` `p95 = 369.73 / 386.65 ms`; FP32 `p95 = 174.00 / 186.83 ms`. On `val_iid` and `val_unseen_schema`, `W4A32` ran at `79.67 ms` and `86.80 ms` p50.)*

**Why `W4A32` is `227.29 MB` (and `2.9×` faster than `W8A32`):**
- `MatMulNBitsQuantizer` compresses only `MatMul` weights, leaving `UltraBERT-150M`'s `49,152 × 768` FP32 `Gather` embedding table (`~144.00 MB`) untouched! Quantizing that embedding table to INT8 would cut the `W4A32` bundle to **`~115 MB`**.
- `W4A32` (`94.31 ms` p50) matched FP32 latency (`92.19 ms`) and ran **`2.9×` faster** than `W8A32` (`272.59 ms`) because ORT's CPU `MatMulNBits` 4-bit kernel is heavily optimized while 8-bit falls back to slower unpacking paths.

*(Visualization: [`12_h10_modern_encoders_frontier.png`](../results/charts/12_h10_modern_encoders_frontier.png), `654,938` B.)*

---

## 4. Discussion & Limitations

1. **Why `P3a_H9_GRPO` (`21.39 MB`) still dominates `<45 MB` browser/WASM:**
   - **`Ettin` (`32M/68M`, ModernBERT):** Alternating local sliding-window attention hurts global question-to-schema cross-referencing across distant columns and synonyms (leading to poor Spider-Syn: `48.25%` / `55.44%` and `val_unseen_paraphrase`: `36.86%` / `47.10%`).
   - **`EdgeCoder-31M` (DeBERTa-v2 ModernELECTRA):** Stronger attention pattern than `Ettin`, but its **128k-token vocabulary** inflates both total parameter count (`16.86M` embeddings alone) and disk tokenizer overhead (`8.25 MB` tokenizer directory vs. `0.68 MB` for `ELECTRA-small`!). Moreover, `P3a_H9_GRPO` benefited from multi-stage H6→H7→H8→H9 curriculum training, whereas `M1`–`M4` trained cold for 6 SFT epochs on `H9`.
2. **Catastrophic `A8` activation-quantization failure on SwiGLU backbones:**
   Per-channel weight quantization (`QInt8`, `per_channel=True, reduce_range=True`) performed *even worse* (`24.87%`) than per-tensor `QUInt8` (`25.39%`), proving the failure originates from **dynamic `A8` activation quantization** clipping heavy-tailed outlier channels across 24 SwiGLU layers rather than weight-scale variance. Preserving FP32 activations (`W4A32` / `W8A32`) completely eliminated the collapse (`+53.51 pp` recovery!).
3. **Paraphrase false-abstention persists under GRPO:** All H10 models show high `false_abstain` on `val_unseen_paraphrase` (`fa = 101–143`, `overall = 36.86%–55.97%`), lower than `P3a_H9_GRPO` (`60.41%`, `fa=84`) and `P3a_H9_SFT` (`74.06%`, `fa=41`), though `M4_UltraBERT_150M_GRPO` achieved **`fc = 0`** across every split.
4. **Honesty check on `M1_EdgeCoder_31M_SFT.pt` & `eval_h10_eg_beam8.py`:**
   - `M1_EdgeCoder_31M_SFT.pt` trained its 6 SFT epochs with bf16 backbone weights (`84.06 MB` on disk) before the FP32 cast fix in `PretrainedRATEncoder`; GRPO and all reported evaluations ran with FP32 master weights.
   - `raw_b8 = 79.42%` for `M4_UltraBERT_150M_GRPO` comes from stdout rather than a persisted JSON field; `Compile-Verified Beam-8 Top-1 = 80.62%` (`470/583`) is persisted in `h10_modern_encoders_results.json`.
   - `test_sealed.jsonl` was untouched (`298,863` B, `2026-12-27T04:13:23.5880563Z`).

---

## 5. Next Steps / Open Questions

1. **Compress `UltraBERT-150M` `Gather` embedding table (`227 MB → ~115 MB`):** Quantize the `49,152 × 768` FP32 token embedding table (`~144 MB`) to INT8 (or FP16) alongside `W4A32` `MatMulNBits` weights, and measure Spider Dev / Spider-Syn EX retention and latency.
2. **Distill `M4_UltraBERT_150M_GRPO` (`80.62%`) → `P3a_H9` (`21.39 MB`):** Run tokenizer-agnostic sequence/soft-target distillation + Round-2 online GRPO from our `163.37M` `80.62%` teacher into the `18.86M` (`21.39 MB`) Tier-1 browser champion to test if the `21 MB` model can break **`79%–80%`** Spider Dev EX.
3. **Evaluate Generative Pretrained Encoder-Decoder (`T5Gemma 2`):** Once HF access to **`google/t5gemma-2-270m-270m`** (`~370M` tied-embedding Gemma 3 encoder-decoder) or `T5Gemma-Small` (`~310M`) is configured (as logged in [`v2/REPORT.md`](../v2/REPORT.md#L126)), benchmark full generative encoder-decoder decoding directly against our `M4_UltraBERT_150M_GRPO` (`80.62%`) and `P3a_H9_GRPO` (`76.84%`) frontier.
4. **Paraphrase-preserving threshold & RLVR:** Test `τ` calibration on `val_unseen_paraphrase` and verify whether adding hard in-domain paraphrases into GRPO lifts `val_unseen_paraphrase` from `54%–60%` back above `72%` while preserving `≥95%` cross-schema safety (`fc = 0`).
