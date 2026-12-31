# Journal Entry #009 — Downward Size Frontier (`5.23M` → `13.07M`) via Tokenizer-Agnostic Soft-Logit KD, Structured Layer Pruning & Sub-`15 MB` Pure-CPU ONNX INT8 Bundles

| Field | Value |
| --- | --- |
| **Entry ID** | `009` |
| **Date** | `2026-12-30` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 3 — Downward Size Frontier & Edge-CPU Deployment Ladder |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed** — 4 distilled students trained (`S1`–`S4`, `5.23M`–`13.07M`, `54m1s` on RTX 4090) from frozen `18.86M` `P3a_H6` teacher; `24/24` tests passing (`8.693s`); verified pure-CPU ONNX INT8 ladder spans **`10.56 MB` (`6.00–7.32 ms` p50)** → **`14.95 MB` (`7.43–9.79 ms` p50)** → **`21.39 MB` (`11.64–14.80 ms` p50)**. **`S4_PrunedEL_13M_KD` (`14.95 MB` INT8)** hits the Pareto knee: beats its `18.86M` teacher on Synthetic v2 unseen splits (`72.76%` schema, `67.38%` para, `100.0%` abstain), matches `34.76M` `P3b_MiniLM` on Spider (`53.69%` vs. `53.34%`), and leads `P3b_MiniLM` by **`+9.48 pp`** on Spider-Syn (`45.44%` vs. `35.96%`). |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`005-p3a-diagnostics-quantization-and-onnx-cpu.md`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) · [`006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) · [`007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md) · [`008-inkling2mini-teacher-baseline-and-visual-summary.md`](008-inkling2mini-teacher-baseline-and-visual-summary.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts created / modified** | [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py) · [`../scripts/train_size_frontier.py`](../scripts/train_size_frontier.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) |
| **Data, checkpoint & visual artifacts** | [`../data/results/size_frontier_results.json`](../data/results/size_frontier_results.json) · [`../data/results/s4_13m_onnx_report.json`](../data/results/s4_13m_onnx_report.json) · [`../data/results/s2_9m_onnx_report.json`](../data/results/s2_9m_onnx_report.json) · [`../checkpoints/frontier/`](../checkpoints/frontier/) · [`../checkpoints/onnx_s4_13m/`](../checkpoints/onnx_s4_13m/) · [`../checkpoints/onnx_s2_9m/`](../checkpoints/onnx_s2_9m/) · [`../results/charts/05_downward_size_frontier.png`](../results/charts/05_downward_size_frontier.png) |

---

## Abstract

After establishing our `21.39 MB` (`18.86M`) pure-CPU ONNX INT8 champion (`P3a_H6`) against `26.4B` `Inkling-2-Mini` in Entries [`007`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md)–[`008`](008-inkling2mini-teacher-baseline-and-visual-summary.md), we mapped the **downward size frontier from `5.23M` to `13.07M` parameters** using **tokenizer-agnostic step-level soft-logit KL + CE distillation** (`alpha=0.5`, `T=2.0`) and **Minitron/DistilBERT-style structured layer pruning** directly from fine-tuned `P3a_H6_full131_Inkling2Mini.pt` on the `10,367`-row training corpus (strict checkpoint selection on `val_unseen_schema` CE loss, zero peeking at Spider/Spider-Syn dev or `test_sealed.jsonl`). Three quantitative findings emerge: (1) cross-vocabulary soft-logit KD works cleanly across incompatible tokenizers — our `5.23M` BPE scratch student **`S1_Scratch_5M_KD`** outperforms the **`5.58×`-larger `29.18M` Phase 2 scratch model (`P2`)** on every single split (`+13.01 pp` unseen schema, `+13.73 pp` unseen paraphrase, `+4.63 pp` Spider Beam-4+rerank / `+3.09 pp` greedy); (2) adding pretrained WordPiece embeddings and `2` ELECTRA layers (`S1 → S2`, `9.12M`) drives a **`+37.77 pp` leap on `val_unseen_paraphrase`** (`24.46% → 62.23%`), already surpassing `26.4B` `Inkling-2-Mini` (`56.22%`); and (3) real multi-domain Spider/Spider-Syn accuracy exhibits razor-sharp monotonic depth scaling (`+6.58 pp` / `+8.30 pp` per `+2L` up to `6L`) before flattening to **`+0.83 pp` / `+0.56 pp` per layer** from `6L → 12L`, pinpointing **`S4_PrunedEL_13M_KD` (`13.07M`)** as the Pareto knee. Exported to pre-split Dynamic INT8 ONNX (`14.95 MB` with tokenizer — half the `30 MB` budget, `1,126.7×` smaller than `Inkling-2-Mini`), `S4` runs in **`7.43–9.79 ms` p50 pure CPU** (`val_unseen_schema` **`73.98%`**, `spider_dev_tier1` **`54.03%`**), though Dynamic INT8 incurs a **`-2.11 pp` dip on `spider_syn_dev_tier1`** (`45.09% → 42.98%`).

---

## 1. Research Context & Hypotheses

Entries [`007`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md)–[`008`](008-inkling2mini-teacher-baseline-and-visual-summary.md) proved that an `18.86M` (`21.39 MB` ONNX INT8) specialist trained on verified `Inkling-2-Mini` paraphrases beats its `787.5×`-larger teacher on `val_iid` and `val_unseen_paraphrase` at `~684–953×` lower CPU latency. The natural scientific follow-up is: **how far below `18.86M` / `21.39 MB` can we compress a Pointer-IR Text-to-SQL model before schema linking or paraphrase robustness collapses?**

Three concrete hypotheses guided this study:
1. **Tokenizer-agnostic dynamic-ActionSpace KD (`S1`):** Because Pointer-IR's `ActionSpace` depends solely on `(schema, num_q_tokens)` — never on the encoder's subword vocabulary — soft action logits from the WordPiece `P3a_H6` teacher should transfer directly to a custom-BPE `5.23M` from-scratch student (`S1_Scratch_5M_KD`), allowing it to surpass the `29.18M` Phase 2 scratch baseline (`P2`).
2. **Pretrained lexical capacity vs. transformer depth (`S1 → S2 → S3 → S4 → P3a_H6`):** Pretrained WordPiece embeddings + shallow depth (`2L`) should disproportionately recover synonym/paraphrase generalization (`val_unseen_paraphrase`), while deeper layers (`4L → 6L → 12L`) should govern multi-domain relational schema linking on Spider and Spider-Syn.
3. **Sub-`15 MB` Pareto knee & ONNX INT8 edge viability (`S4`, `S2`):** Structured layer pruning + KD healing should locate a sub-`15 MB` INT8 checkpoint that retains near-teacher accuracy inside the `30 MB` browser budget with sub-`10 ms` pure-CPU latency.

All earlier entries (`001`–`008`), checkpoints, and JSON reports remain strictly immutable.

---

## 2. Methodology & Artifacts

### 2.1 Code Changes
- **[`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py):**
  - Added `pretrained_num_layers: Optional[int] = None` to `PointerIRModelConfig`. In `PretrainedRATEncoder.__init__`, when set, slices `self.backbone.encoder.layer` to `[:cfg.pretrained_num_layers]` and updates `self.backbone.config.num_hidden_layers`.
  - Added `PointerIRModel.forward_batch_logits(...)`, returning per-example step logit tensors `(L_b, A_b)` over each example's dynamic `ActionSpace` to enable step-level soft-logit KL distillation without coupling student and teacher tokenizers.
- **[`../scripts/train_size_frontier.py`](../scripts/train_size_frontier.py):**
  - Implemented `init_pruned_student_from_teacher(...)` for Minitron/DistilBERT-style structured layer pruning directly from fine-tuned `P3a_H6_full131_Inkling2Mini.pt`: copies ELECTRA embeddings (and `embeddings_project` if present), evenly spaced ELECTRA encoder layers, selected RAT adapter layers, `encoder.final_ln`, selected decoder layers, `dec_ln`, `dec_pos_emb`, and all dynamic pointer/span/IR heads (`ir_emb`, `table_in_proj`, `col_in_proj`, `fk_combine`, `span_in_proj`, `ir_out`, `ptr_q`, `ptr_k`, `span_q`, `span_k`).
  - Implemented `kd_loss_step(...)`: per-example loss `(1 - alpha) * CE(label_smoothing=0.03) + alpha * KL(softmax(t_log / T), log_softmax(s_log / T), reduction="batchmean") * T^2` with **`alpha=0.5`, `T=2.0`**.
  - Selection hygiene: checkpoint selection uses pure CE loss on Synthetic v2 `val_unseen_schema` only — **0% peeking** at `spider_dev_tier1`, `spider_syn_dev_tier1`, or `data/synthetic_v2/test_sealed.jsonl`.
  - Optimization: `AdamW` (`weight_decay=0.01`), cosine LR schedule with `8%` linear warmup and `5%` floor, BF16 autocast, gradient clipping `1.0`, `batch_size=32`, `seed=42`.
- **[`../scripts/generate_charts.py`](../scripts/generate_charts.py):**
  - Added `chart_05_downward_size_frontier(...)` reading `pilot_results.json`, `p3a_h6_teacher_results.json`, `p3a_h6_onnx_report.json`, `size_frontier_results.json`, `s4_13m_onnx_report.json`, `s2_9m_onnx_report.json`, and `inkling_baseline_results.json`.

### 2.2 Student Architectures & Training Setup
All four students were distilled from frozen **`P3a_H6_full131_Inkling2Mini.pt`** (`18,859,958` params; `12L` ELECTRA-small + `2L` RAT + `3L` Dec, WordPiece `V=16,384` configured / `google/electra-small-discriminator` embeddings) on **`10,367` training rows** (`5,170` base + `5,197` Inkling paraphrases).

| Model | Mode / Tokenizer | Pruned Teacher Layer Indices (`enc` / `rat` / `dec`) | Total Params (`emb` / `enc` / `dec` / `heads`) | Epochs / `lr_enc` / `lr_other` | Best Ep (`unseen_val_loss`) | Train+Eval Wall (s) | Peak VRAM (MB) | PyTorch `.pt` Size (B) |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `S1_Scratch_5M_KD` | Scratch / BPE (`V=7,982`, `E=96`, `d=192`, `d_ff=768`, `5L+3L`) | None (from scratch) | **`5,230,646`** (`0.87M` / `2.23M` / `1.78M` / `0.35M`) | `15` / `4e-4` / `4e-4` | `6` (`0.5110`) | `1,097.1` | `1,580.8` | `20,969,139` |
| `S2_PrunedEL_9M_KD` | Pruned ELECTRA / WordPiece (`2L+1R+2D`, `d=256`, `d_ff=1024`) | `[0, 11]` / `[0]` / `[0, 2]` | **`9,119,094`** (`4.02M` / `2.37M` / `2.11M` / `0.62M`) | `8` / `8e-5` / `2e-4` | `6` (`0.2410`) | `467.8` | `950.1` | `36,513,659` |
| `S3_PrunedEL_11M_KD` | Pruned ELECTRA / WordPiece (`4L+1R+2D`, `d=256`, `d_ff=1024`) | `[0, 3, 7, 11]` / `[0]` / `[0, 2]` | **`10,698,614`** (`4.02M` / `3.95M` / `2.11M` / `0.62M`) | `8` / `7e-5` / `2e-4` | `2` (`0.2543`) | `484.7` | `1,231.5` | `42,842,897` |
| `S4_PrunedEL_13M_KD` | Pruned ELECTRA / WordPiece (`6L+2R+2D`, `d=256`, `d_ff=1024`) | `[0, 2, 4, 6, 8, 11]` / `[0, 1]` / `[0, 2]` | **`13,067,958`** (`4.02M` / `6.32M` / `2.11M` / `0.62M`) | `8` / `6e-5` / `1.5e-4` | `3` (`0.2148`) | `505.4` | `1,762.7` | `52,335,526` |

*Note:* The script docstring in `train_size_frontier.py` originally estimated `S1` at `4.97M`; exact `count_parameters_breakdown` reports **`5,230,646` (`5.23M`)**.

### 2.3 Software & Hardware Versions
- **Training GPU:** `NVIDIA GeForce RTX 4090`, PyTorch `2.14.1+cu126`, `seed=42`, `batch_size=32`, summed `train_seconds` = `2,555.0 s` (`42m35.0s`), full script wall-clock = **`54m1s`**.
- **ONNX Export & Pure-CPU Benchmarking:** `onnx 1.24.0`, `onnxruntime 1.32.0`, `4` intra-op CPU threads, pre-split decoder Q/K/V (`presplit_decoder_qkv=true`), FP32 + Dynamic INT8 (with FP16 heads), full export + CPU benchmark wall-clock = **`2m57s`**.

### 2.4 Exact Commands Executed
```powershell
# 1. Regression test suite (Ran 24 tests in 8.693s — OK)
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql'; .venv\Scripts\python.exe -m unittest discover -s tests -q

# 2. Downward size-frontier training & soft-logit KD (54m1s on RTX 4090)
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql'; .venv\Scripts\python.exe -u scripts\train_size_frontier.py --models S1 S2 S3 S4 --batch-size 32 --seed 42

# 3. Pre-split ONNX FP32 + Dynamic INT8 export & pure-CPU benchmark (2m57s)
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql'; .venv\Scripts\python.exe -u scripts\export_p3a_onnx.py --ckpt checkpoints\frontier\S4_PrunedEL_13M_KD.pt --out-dir checkpoints\onnx_s4_13m --report data\results\s4_13m_onnx_report.json --model-label S4_PrunedEL_13M_KD; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe -u scripts\export_p3a_onnx.py --ckpt checkpoints\frontier\S2_PrunedEL_9M_KD.pt --out-dir checkpoints\onnx_s2_9m --report data\results\s2_9m_onnx_report.json --model-label S2_PrunedEL_9M_KD }

# 4. Publication chart regeneration (includes 05_downward_size_frontier.png)
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql'; .venv\Scripts\python.exe scripts\generate_charts.py
```

---

## 3. Verification & Results

### 3.1 Regression Tests & Complete Size-Frontier Table (BF16 GPU Eval)
- Unit test suite: **`Ran 24 tests in 8.693s — OK`**.
- Sources: [`../data/results/size_frontier_results.json`](../data/results/size_frontier_results.json), [`../data/results/p3a_h6_teacher_results.json`](../data/results/p3a_h6_teacher_results.json), [`../data/results/pilot_results.json`](../data/results/pilot_results.json), and [`../data/results/inkling_baseline_results.json`](../data/results/inkling_baseline_results.json).

#### Synthetic v2 Validation (3-Fixture SQLite Exec Accuracy & Abstention, `877` Non-Sealed Queries)
| Model | Params | `val_iid` Exec (`154`) | `val_unseen_schema` Exec (`246`) | `val_unseen_paraphrase` Exec (`233`) | `val_unseen_skeleton` Exec (`90`) | `abstain_acc` (`iid` / `us` / `up`) | `false_abs` (`us` / `up`) | `false_conf` (`us` / `up`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `P2_Scratch` *(no KD)* | `29.18M` | `98.05%` | `46.75%` | `10.73%` | `1.11%` | `100%` / `66.67%` / `1.67%` | `2` / `30` | `16` / `42` |
| `P3b_MiniLM` *(no KD)* | `34.76M` | `100.0%` | `67.07%` | `51.93%` | `21.11%` | `100%` / `70.37%` / `30.00%` | `0` / `0` | `14` / `37` |
| **`S1_Scratch_5M_KD`** | **`5.23M`** | `98.70%` | `59.76%` | `24.46%` | `16.67%` | `100%` / `83.33%` / `46.67%` | `0` / `13` | `9` / `28` |
| **`S2_PrunedEL_9M_KD`** | **`9.12M`** | `98.70%` | `71.14%` | `62.23%` | `11.11%` | `100%` / `90.74%` / `91.67%` | `1` / `8` | `5` / `5` |
| **`S3_PrunedEL_11M_KD`** | **`10.70M`** | `96.75%` | `67.07%` | `56.22%` | `17.78%` | `100%` / **`100.0%`** / **`100.0%`** | `0` / `16` | **`0` / `0`** |
| **`S4_PrunedEL_13M_KD`** | **`13.07M`** | `98.70%` | **`72.76%`** | **`67.38%`** | `17.78%` | **`100%` / `100.0%` / `100.0%`** | `0` / `16` | **`0` / `0`** |
| `P3a_H6` *(Teacher)* | `18.86M` | `99.35%` | `69.11%` | `65.67%` | `16.67%` | `100%` / `85.19%` / `55.00%` | `2` / `3` | `8` / `23` |
| `Inkling-2-Mini` | `26.4B` | `89.61%` | `78.86%` | `56.22%` | **`77.78%`** | `100%` / `100.0%` / `100.0%`\* | `12` / `31` | `0` / `0` |

*\*Prompt-guided synthetic abstention (see Entry [`008`](008-inkling2mini-teacher-baseline-and-visual-summary.md) Section 4). Compile-OK rates for `S1`–`S4`: `val_iid` `100.0%` all; `val_unseen_schema` `98.67%` / `99.67%` / `99.00%` / `95.67%`; `val_unseen_paraphrase` `93.17%` / `99.32%` / `98.63%` / `95.90%`; `val_unseen_skeleton` `97.78%` / `100.0%` / `100.0%` / `97.78%`. `mask_valid_pct` is `100.0%` across every model and split.*

#### Real Multi-Domain Spider (`n=583`) & Spider-Syn (`n=570`) Tier-1 Depth Scaling
| Model (ELECTRA Depth) | Params | Spider Greedy (`%`) | Spider Beam-4+Rerank (`%`) | Spider Δ vs. Prior Depth | Spider Compile (G / B4) | Spider-Syn Greedy (`%`) | Spider-Syn Beam-4+Rerank (`%`) | Syn Δ vs. Prior Depth | Spider-Syn `table_set` (G) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `P2_Scratch` *(no KD)* | `29.18M` | `29.33%` (`171`) | `—` | `—` | `91.60%` / `—` | `17.54%` (`100`) | `—` | `—` | `49.65%` |
| `P3b_MiniLM` *(no KD)* | `34.76M` | `53.34%` (`311`) | `—` | `—` | `98.63%` / `—` | `35.96%` (`205`) | `—` | `—` | `68.77%` |
| **`S1_Scratch_5M_KD` (`0L`)** | `5.23M` | `32.42%` (`189`) | **`33.96%`** (`198`) | `—` | `93.14%` / `97.77%` | `18.95%` (`108`) | **`20.53%`** (`117`) | `—` | `54.04%` |
| **`S2_PrunedEL_9M_KD` (`2L`)** | `9.12M` | `39.97%` (`233`) | **`40.48%`** (`236`) | **`+6.52 pp`** | `95.20%` / `98.46%` | `29.30%` (`167`) | **`29.12%`** (`166`) | **`+8.59 pp`** | `51.40%` |
| **`S3_PrunedEL_11M_KD` (`4L`)** | `10.70M` | `45.97%` (`268`) | **`46.83%`** (`273`) | **`+6.35 pp`** | `96.40%` / `98.46%` | `35.26%` (`201`) | **`36.14%`** (`206`) | **`+7.02 pp`** | `68.60%` |
| **`S4_PrunedEL_13M_KD` (`6L`)** | `13.07M` | `53.34%` (`311`) | **`53.69%`** (`313`) | **`+6.86 pp`** | `96.74%` / `99.14%` | `44.91%` (`256`) | **`45.44%`** (`259`) | **`+9.30 pp`** | `77.37%` |
| `P3a_H6` *(Teacher, `12L`)* | `18.86M` | `58.49%` (`341`) | **`58.66%`** (`342`) | `+4.97 pp` | `98.46%` / `98.97%` | `47.72%` (`272`) | **`48.77%`** (`278`) | `+3.33 pp` | `77.37%` |

*Greedy `select_agg` / `select_col` / `table_set` progression on `spider_dev_tier1`: `S1` (`77.87%` / `60.55%` / `71.18%`) → `S2` (`81.82%` / `68.10%` / `64.32%`) → `S3` (`80.45%` / `75.13%` / `82.16%`) → `S4` (`83.70%` / `78.04%` / `82.85%`) → `P3a_H6` (`85.93%` / `80.96%` / `85.08%`).*

#### Beam-4+Rerank Failure Taxonomy (`SCHEMA_LINK_SELECT_COL` / `SCHEMA_LINK_TABLE_OR_JOIN` / Total Schema-Linking Errors)
| Model | Spider Schema-Link Errors (`%`) | Spider Top Categories (`TAB_OR_JOIN` / `SEL_COL` / `AGG` / `ORD_LIM` / `W_LIT`) | Spider-Syn Schema-Link Errors (`%`) | Spider-Syn Top Categories (`TAB_OR_JOIN` / `SEL_COL` / `AGG` / `ORD_LIM` / `W_LIT`) |
| --- | ---: | --- | ---: | --- |
| `S1_Scratch_5M_KD` | `281` (`48.20%`) | `141` / `123` / `31` / `16` / `22` | `385` (`67.54%`) | `239` / `128` / `15` / `11` / `14` |
| `S2_PrunedEL_9M_KD` | `245` (`42.02%`) | `187` / `46` / `39` / `17` / `23` | `331` (`58.07%`) | `253` / `66` / `20` / `9` / `15` |
| `S3_PrunedEL_11M_KD` | `199` (`34.13%`) | `89` / `95` / `39` / `29` / `20` | `286` (`50.18%`) | `161` / `110` / `21` / `19` / `18` |
| **`S4_PrunedEL_13M_KD`** | **`171` (`29.33%`)** | `88` / `65` / `35` / `28` / `16` | **`230` (`40.35%`)** | `117` / `99` / `26` / `28` / `8` |
| `P3a_H6` *(Teacher)* | `146` (`25.04%`) | `77` / `56` / `36` / `32` / `6` | `206` (`36.14%`) | `114` / `83` / `28` / `27` / `5` |

### 3.2 Verified Pre-Split ONNX FP32 & Dynamic INT8 Pure-CPU Ladder
Sources: [`../data/results/s2_9m_onnx_report.json`](../data/results/s2_9m_onnx_report.json), [`../data/results/s4_13m_onnx_report.json`](../data/results/s4_13m_onnx_report.json), and [`../data/results/p3a_h6_onnx_report.json`](../data/results/p3a_h6_onnx_report.json).

#### Bundle Disk Footprint & Numerical Parity (FP32 PyTorch vs. FP32 ONNX)
| Bundle | FP32 Total w/ Tok (MB) | **INT8 Total w/ Tok (MB)** | Breakdown: `enc` / `dec` / `heads_fp16` / `tok` (MB) | `×` Smaller vs. `Inkling` (`16,844.8 MB`) | Parity `enc` / `dec` Max Abs Diff |
| --- | ---: | ---: | --- | ---: | --- |
| **`S2_PrunedEL_9M_KD`** | `36.05` | **`10.56`** | `6.49` / `2.20` / `1.19` / `0.68` | **`1,595.2×`** | `4.35e-06` / `9.54e-07` |
| **`S4_PrunedEL_13M_KD`** | `51.75` | **`14.95`** | `10.88` / `2.20` / `1.19` / `0.68` | **`1,126.7×`** | `4.47e-06` / `9.54e-07` |
| `P3a_H6` *(Teacher)* | `74.77` | **`21.39`** | `16.23` / `3.29` / `1.19` / `0.68` | `787.5×` | `1.69e-05` / `8.34e-07` |

*Exact ONNX INT8 component bytes on disk: `onnx_s2_9m/` (`6,808,409` enc + `2,306,742` dec + `1,244,116` heads_fp16); `onnx_s4_13m/` (`11,412,067` enc + `2,306,739` dec + `1,244,116` heads_fp16).*

#### Pure-CPU Accuracy & Latency (`4` Intra-Op Threads; FP32 vs. Dynamic INT8)
| Split | `S2_9M` FP32 → **INT8** (`p50`/`p95` ms) | `S4_13M` FP32 → **INT8** (`p50`/`p95` ms) | `P3a_H6` FP32 → **INT8** (`p50`/`p95` ms) | `S4` INT8 Speedup vs. `Inkling` |
| --- | --- | --- | --- | ---: |
| `val_iid` exec (`154`) | `98.70%` → **`98.70%`** (`6.05`/`12.60`) | `98.70%` → **`98.70%`** (`7.81`/`13.30`) | `99.35%` → `98.05%` (`11.65`/`23.88`) | **`1,020.2×`** |
| `val_unseen_schema` exec (`246`) | `70.73%` → **`72.36%`** (`6.38`/`12.54`) | `72.36%` → **`73.98%`** (`8.46`/`14.07`) | `69.51%` → `70.73%` (`12.16`/`25.64`) | **`1,133.0×`** |
| `val_unseen_paraphrase` exec (`233`) | `62.66%` → **`60.94%`** (`6.00`/`12.17`) | `66.95%` → **`66.52%`** (`7.43`/`12.59`) | `65.67%` → `64.81%` (`11.64`/`21.90`) | **`1,492.7×`** |
| **Mean(Unseen Schema, Unseen Para)** | `66.70%` → `66.65%` | `69.66%` → **`70.25%`** | `67.59%` → `67.77%` | *(vs. `Inkling` `67.54%`)* |
| `spider_dev_tier1` IR exact (`583`) | `39.62%` → **`39.11%`** (`7.32`/`15.45`) | `53.52%` → **`54.03%`** (`9.79`/`21.43`) | `58.32%` → `59.01%` (`14.80`/`34.89`) | **`1,096.7×`** |
| `spider_syn_dev_tier1` IR exact (`570`) | `28.95%` → **`28.77%`** (`6.85`/`16.68`) | `45.09%` → **`42.98%`** (`9.73`/`24.04`) | `47.54%` → `47.02%` (`14.66`/`36.84`) | **`1,255.5×`** |

### 3.3 Key Visual Artifact (`05_downward_size_frontier.png`, `655,241 B` / `639.9 KiB`)
Visually verified with clean spacing and zero label overlaps:

![](../results/charts/05_downward_size_frontier.png)

---

## 4. Discussion & Limitations

1. **Why tokenizer-agnostic KD works & beats `5.58×`-larger scratch:** Operating over Pointer-IR's schema-and-question-word `ActionSpace` decouples logit distillation from subword vocabularies. `S1_Scratch_5M_KD` (`5.23M` BPE) absorbed relational/structural preferences from the WordPiece `18.86M` `P3a_H6` teacher and outperformed `P2_PointerIR_30M_Scratch` (`29.18M`, no KD) across every single split — including `+13.01 pp` on `val_unseen_schema`, `+13.73 pp` on `val_unseen_paraphrase` (`24.46%` vs. `10.73%` verified in `pilot_results.json`), `+15.56 pp` on `val_unseen_skeleton`, `+3.09 pp` greedy / `+4.63 pp` Beam-4+rerank on Spider, and `+1.41 pp` greedy / `+2.99 pp` Beam-4+rerank on Spider-Syn.
2. **Pretraining buys paraphrase robustness; depth buys Spider schema linking:** The sharpest regime transition occurs from `S1 (0L scratch) → S2 (2L ELECTRA)`: **`+37.77 pp`** on `val_unseen_paraphrase` (`24.46% → 62.23%`), beating `26.4B` `Inkling-2-Mini` (`56.22%`) with just `9.12M` params. Thereafter, real multi-domain Spider/Spider-Syn scales almost linearly up to `6L` (`+6.58 pp` and `+8.30 pp` per `+2L`), then flattens sharply (`+0.83 pp` / `+0.56 pp` per layer from `6L → 12L`). Thus **`S4_PrunedEL_13M_KD` (`13.07M`, `14.95 MB` INT8)** sits cleanly at the Pareto knee, scoring **`70.25%`** mean unseen synthetic exec (exceeding both `21.39 MB` `P3a_H6` at `67.77%` and `26.4B` `Inkling-2-Mini` at `67.54%`) in **`7.43–9.79 ms` p50 CPU**.
3. **Honest limitations, anomalies & threats to validity:**
   - **`S4` INT8 quantization dip on `spider_syn_dev_tier1` (`-2.11 pp`):** Dynamic INT8 dropped `S4` from `45.09%` (`257/570`) to `42.98%` (`245/570`) on synonym-perturbed queries while slightly improving `val_unseen_schema` (`+1.62 pp`, `72.36% → 73.98%`) and `spider_dev_tier1` (`+0.51 pp`, `53.52% → 54.03%`), and nudging `val_unseen_paraphrase` down `-0.43 pp`. By comparison, `S2` dipped `-1.72 pp` on `val_unseen_paraphrase` (`62.66% → 60.94%`) and `P3a_H6` dipped only `-0.52 pp` on `spider_syn_dev_tier1`. Shallower `2L–6L` encoders appear more sensitive to Dynamic INT8 rounding under lexical perturbation; QAT or keeping sensitive attention/projection layers in FP16/FP32 is a concrete mitigation.
   - **`S2` vs. `S3` synthetic validation inversion (early-stopping variance, single seed `42`):** `S2` (`9.12M`) beat `S3` (`10.70M`) on Synthetic v2 (`val_unseen_schema` `71.14%` vs. `67.07%`; `val_unseen_paraphrase` `62.23%` vs. `56.22%`; `val_iid` `98.70%` vs. `96.75%`) because `val_unseen_schema` CE loss early-stopping selected **epoch `6` (`0.2410`)** for `S2` vs. **epoch `2` (`0.2543`)** for `S3`. Meanwhile, `S3` cleanly outperformed `S2` on Spider (`+6.35 pp`), Spider-Syn (`+7.02 pp`), `val_unseen_skeleton` (`17.78%` vs. `11.11%`), and zero false-confident abstentions (`0/0` vs. `5/5`). Multi-seed runs (`≥3` seeds) are needed to quantify variance.
   - **Persistent `H3` structural ceiling:** All distilled students remain stuck at `11.11%–17.78%` on `val_unseen_skeleton` vs. `Inkling-2-Mini`'s `77.78%`.
   - **Evaluation gaps:** Spider/Spider-Syn scores remain IR exact match (no local Spider `.sqlite` DBs yet). `P2`/`P3b` comparisons on Spider use greedy decoding because Beam-4+rerank logs exist only for `S1`–`S4` and `P3a`/`P3a_H6`. ONNX reports for `S2`, `S4`, and `P3a_H6` omit `val_unseen_skeleton`. `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remains strictly sealed and untouched.
   - **Correction logged against summary prompt:** `P2_PointerIR_30M_Scratch` `val_unseen_paraphrase` execution accuracy is verified as **`10.73%`** (`25/233`, `overall_acc_pct=8.87%`) in [`../data/results/pilot_results.json`](../data/results/pilot_results.json) (consistent with Entry [`004`](004-phase2-neural-pilot-rtx4090.md)), not `19.3%`.

---

## 5. Next Steps / Open Questions

1. **Quantization-aware healing / selective FP16 exclusion for `S4` (`14.95 MB`):** Test keeping `S4`'s encoder Layer-0/embedding or Q/K/V projections in FP16 (or brief INT8 QAT) to recover the `-2.11 pp` `spider_syn_dev_tier1` drop (`42.98% → ≥45.0%`) while staying well under `18 MB`.
2. **Attack `H3` (`val_unseen_skeleton`, `17.78%` → `50%+`):** Synthesize grammar-valid compositional AST skeletons (top-k ties, 3-hop joins, `HAVING`, multi-predicate `AND`/`OR`) and reverse-verbalize on GX10 — keeping validation templates strictly disjoint — then re-distill the `S4` (`6L`) Pareto knee and `P3a_H6` (`12L`).
3. **Add `val_unseen_skeleton` to ONNX eval & run ≥3 seeds on `S3`/`S4`:** Confirm whether `S2 > S3` on Synthetic v2 disappears with multi-seed averaging or cosine/patience tuning, and run `tau` abstention calibration on `S4` (checking whether `16` false abstains on `val_unseen_paraphrase` can be recovered without breaking `0` false-confident).
4. **Acquire Spider `.sqlite` DBs & unseal `test_sealed.jsonl` only at freeze:** Replace IR exact match with true SQLite execution accuracy before any final model selection.
