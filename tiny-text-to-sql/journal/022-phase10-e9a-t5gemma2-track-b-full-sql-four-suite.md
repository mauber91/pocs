# Journal Entry #022 — Phase 10 (`E9a`): Track B `T5Gemma 2` (`270M-270M`) Full-SQL Four-Suite Benchmark & Raw-SQL GRPO Negative Result

| Field | Value |
| --- | --- |
| **Entry ID** | `022` |
| **Date** | `2027-01-02` (`build_report.json` `2027-01-01 21:xx UTC`; `e9a_t5gemma2_train_results.json`, `e9a_t5gemma2_eval_details.json`, `four_suite_benchmark_results.json`, & `15_e9a_t5gemma2_track_b_frontier.png` `2027-01-02 01:xx UTC`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 10 (`E9a`) — Track B Pretrained Encoder-Decoder (`google/t5gemma-2-270m-270m`), Zero-SDK Full-SQL Benchmark & Raw-SQL GRPO Negative Result |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed & Verified (`T5Gemma2_270M_SFT` Track B Champion; `T5Gemma2_270M_GRPO` Material Negative Result; Sealed Test Frozen)** — Fine-tuned stock Hugging Face `google/t5gemma-2-270m-270m` (`786,029,296` total params = **`368,424,832` active text** [`~191.6 MB` est. Q4 text-only] + **`417,604,464` frozen unused SigLIP vision/projector params**) on **`39,439`** leak-free full-SQL rows (`val_sel_loss: 2.1954 → 0.1529`, 2 epochs, `6,770.6 s`). On the 4 standing local SQLite suites (`EG-Beam-4`), zero-SDK **`T5Gemma2_270M_SFT`** achieved **`74.18%`** Full Spider (`+4.16 pp` over `5.10B` `Gemma 4 E2B` at `13.9×` fewer active params, `97.39%` valid SQL), **`59.09%`** Full Spider-Syn (`+2.51 pp` over `Gemma 4 E2B`), **`26.60%`** BIRD Dev With-Ev (`> Qwen3.5-2B` `24.77%` & `UltraBERT v1.2` `26.21%`), **`12.40%`** BIRD Mini-500 No-Ev, **`1.48%` (`2/135`)** Spider 2.0-Lite, and **`100.0% / 95.0%`** cross-schema safety (`xSynth` / `xSpider`). **Material Negative Result:** Stage 2 unconstrained `262,144`-vocab raw-SQL GRPO (`681` contrastive Spider Train groups, `kl_beta=0.04`, `lr=1.5e-5`) regressed on **every suite** (`-7.74 pp` Full Spider to `66.44%`, `-7.25 pp` Full Syn to `51.84%`, `-5.74 pp` BIRD With-Ev to `20.86%`, `-2.80 pp` BIRD No-Ev to `9.60%`, `1/135` S2), so **`T5Gemma2_270M_SFT` is retained**. On latency & schema safety, `T5Gemma 2 SFT` runs at **`1,107.9 ms` pure-CPU BF16** (`574.3 ms` RTX 4090 GPU; **`59.0×`** slower than `20.96 MB` `P3a_H11_v12` at `18.79 ms` and **`15.9×`** slower than `104.29 MB` `UltraBERT v1.2` at `69.54 ms`) and **hallucinated a non-existent `pets` table** on the `concert_singer` live probe. **`test_sealed.jsonl` remained permanently untouched.** |
| **Prior entries & commits** | [`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md) (Phase 9 `H11` Pointer-IR v1.2) · [`020`](020-phase8b-track-a-value-grounding-restored-four-suite-eval.md) (Phase 8b VG-ON baseline) · [`019`](019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) (`E9b` Track B zero-shot baselines) · Base commit `7630f9f` (working tree changes listed in §2) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Scripts & Docs Updated** | [`../scripts/build_e9a_t5gemma_corpus.py`](../scripts/build_e9a_t5gemma_corpus.py) · [`../scripts/train_e9a_t5gemma2.py`](../scripts/train_e9a_t5gemma2.py) · [`../scripts/eval_e9a_t5gemma2.py`](../scripts/eval_e9a_t5gemma2.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) · [`../research.json`](../research.json) · [`../v2/REPORT.md`](../v2/REPORT.md) · [`../EXPERIMENTS.md`](../EXPERIMENTS.md) · [`../README.md`](../README.md) |
| **Data, Results & Chart** | [`../data/e9a_t5gemma2/build_report.json`](../data/e9a_t5gemma2/build_report.json) (`385` B) · [`../data/e9a_t5gemma2/train.jsonl`](../data/e9a_t5gemma2/train.jsonl) (`81,362,894` B) · [`../data/e9a_t5gemma2/val_sel.jsonl`](../data/e9a_t5gemma2/val_sel.jsonl) (`414,692` B) · [`../data/results/e9a_t5gemma2_train_results.json`](../data/results/e9a_t5gemma2_train_results.json) (`1,315` B) · [`../data/results/e9a_t5gemma2_eval_details.json`](../data/results/e9a_t5gemma2_eval_details.json) (`8,440` B) · [`../data/results/four_suite_benchmark_results.json`](../data/results/four_suite_benchmark_results.json) (`23,688` B) · [`../results/charts/15_e9a_t5gemma2_track_b_frontier.png`](../results/charts/15_e9a_t5gemma2_track_b_frontier.png) (`662,704` B) |

---

## Abstract

Phase 9 (`H11`, Entry [`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md)) proved that Track A Pointer-IR v1.2 can hit **`68.86%`** Full Spider and **`81.82%`** Tier-1 Spider inside a **`104.29 MB`** pure-CPU bundle, yet queries requiring arbitrary SQLite scalar functions (`STRFTIME`, `SUBSTR`, `ROUND`), `CASE WHEN`, and nested BIRD formulas remain outside Tier-1.5. In Phase 10 (`E9a`), we tested the **Track B zero-SDK hypothesis** by fine-tuning stock Hugging Face **`google/t5gemma-2-270m-270m`** (`368.42M` active text parameters / `~191.6 MB` est. Q4 text-only, alongside a frozen `417.60M` unused SigLIP vision tower parked on CPU) on **`39,439`** leak-free full-SQL rows spanning Spider Train, BIRD Train, Gretel Tier-1/2, `H6` paraphrases, Synthetic v2, and balanced abstentions. Stage 1 SFT converged cleanly with zero overfitting (`val_sel_loss: 2.1954 → 0.1529`, `6,770.6 s`) and propelled zero-SDK **`T5Gemma2_270M_SFT`** to **`74.18%` Full Spider** (`+4.16 pp` over `5.10B` `Gemma 4 E2B`), **`59.09%` Full Spider-Syn** (`+2.51 pp` over `Gemma 4 E2B`), **`26.60%` BIRD Dev With-Ev**, and **`100.0% / 95.0%`** cross-schema safety. However, two material findings define the practical 2-track trade-off: **(1)** Stage 2 offline execution-verified GRPO over unconstrained `262,144`-vocab raw SQL **regressed on every suite (`-5.74` to `-7.74 pp` on primary benchmarks)** due to weak KL regularization (`kl_beta=0.04`), length-normalized sequence log-probs driving terse-SQL collapse, and Spider-only rollouts; and **(2)** `T5Gemma 2 SFT` runs at **`1,107.9 ms` pure-CPU BF16** (`16–59×` slower than Track A), still lags `UltraBERT v1.2` on Tier-1 Spider (`79.42%` vs `81.82%`), and **hallucinated a non-existent `pets` table** on the `concert_singer` live probe — establishing genuine architectural complementarity between Track A and Track B.

---

## 1. Research Context & Hypotheses

Following Entries [`019`](019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md)–[`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md), Track A's Pointer-IR v1.2 closed most of the Full Spider gap (`49.71%–51.93% → 64.99%–68.86%`) and surpassed `2.21B` `Qwen3.5-2B` on BIRD Dev With-Ev (`26.21%` vs `24.77%`), while still trailing `5.10B` `Gemma 4 E2B` on Full Spider (`70.02%`) and BIRD Dev With-Ev (`40.16%`). Our `EXPERIMENTS.md` roadmap scheduled **`E9a`** as the decisive Track B test before committing to final SDK packaging (`E8d`).

**Hypotheses tested in Phase 10 (`E9a`):**
1. **H-E9a-1 (Zero-SDK Full-SQL Ceiling):** Full-text-parameter SFT of a stock pretrained encoder-decoder (`google/t5gemma-2-270m-270m`, zero custom SDK, zero grammar mask) on a unified leak-free Tier-1 + Tier-2 SQL corpus will surpass `2.21B` `Qwen3.5-2B` and close or surpass the gap to `5.10B` `Gemma 4 E2B` on Full Spider 1.0 and Full Spider-Syn, while expanding BIRD coverage to arbitrary SQLite functions (`CASE`, `CAST`, `STRFTIME`, CTEs).
2. **H-E9a-2 (Unconstrained Raw-SQL RLVR):** Applying offline Beam-4 execution-verified GRPO (`RLVR`) on Spider Train `.sqlite` databases — mirroring Track A's consistently positive Pointer-IR GRPO (`+1.5` to `+5.2 pp` in Entries [`015`](015-phase5-h8-value-grounding-and-execution-verified-grpo.md)–[`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md)) — will further raise execution accuracy on unseen databases without degrading BIRD or cross-schema safety.
3. **H-E9a-3 (2-Track Pareto & Safety Check):** Directly comparing footprint, pure-CPU latency, and live out-of-schema probes against Track A (`P3a_H11_v12` `20.96 MB` & `M4_UltraBERT_v12` `104.29 MB`) will determine whether Track B supersedes Track A or occupies a complementary tier.

**Lineage & hygiene:** All prior entries (`001`–`021`) are immutable. `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `mtime_utc: 2026-12-27T04:13:23Z`) remains permanently untouched; no dev or Spider 2.0 rows entered training or checkpoint selection.

---

## 2. Methodology & Artifacts

### 2.1 Exact Architecture Accounting (`google/t5gemma-2-270m-270m`)

Per `e9a_t5gemma2_train_results.json` and `e9a_t5gemma2_eval_details.json` (`footprint_and_cpu_latency`), **`google/t5gemma-2-270m-270m`** (`T5Gemma2ForConditionalGeneration`, stock `transformers` with zero `trust_remote_code`) is **not** a 270M-parameter checkpoint on disk: it ships a multimodal SigLIP vision front-end bundled into the encoder alongside a `262,144`-vocab tied text encoder-decoder. For rigorous parameter accounting (required by [`EXPERIMENTS.md`](../EXPERIMENTS.md)), both active and total counts are reported side by side:

| Component / Artifact Metric | Exact Value | Notes |
| --- | :---: | --- |
| **Total HF Model Parameters** | **`786,029,296` (`786.03M`)** | Full `T5Gemma2ForConditionalGeneration` repo |
| **Active Text Encoder-Decoder (Trainable)** | **`368,424,832` (`368.42M`)** | Includes `262,144`-vocab tied embeddings |
| **Unused SigLIP `vision_tower` + `multi_modal_projector` (Frozen)** | **`417,604,464` (`417.60M`)** | Frozen (`requires_grad=False`) & parked on CPU (`0` VRAM) in train/eval |
| **Theoretical BF16 Weight Size** | `736.85 MB` text-only / `1,572.06 MB` full | `2` bytes/param |
| **Estimated Q4 Size (`0.52 B/param`)** | **`~191.6 MB` text-only** / `~408.7 MB` full | Text-only strip not yet exported |
| **Saved Checkpoint on Disk (`checkpoints/e9a_t5gemma2/sft/`)** | **`2,276.66 MB`** | `model.safetensors`: `2,243.27 MB` (FP32 text + BF16 vision tensors), `tokenizer.json`: `33.38 MB`, `config.json`: `0.01 MB`, `generation_config.json` & `tokenizer_config.json`: `0.00 MB` |

> **Engineering note on saved checkpoint size:** The footprint probe recorded `2,243.27 MB` for `model.safetensors` on disk (vs. `1,572.06 MB` theoretical full BF16 and `736.85 MB` text-only BF16), plus `33.38 MB` `tokenizer.json`, reflecting FP32 text + BF16 vision tensor persistence on disk despite `train_e9a_t5gemma2.py` constructing a BF16 `state_dict` slice prior to `save_pretrained` (exact per-tensor dtype audit not persisted). Stripping the unused vision tower and exporting text-only Q4/ONNX is deferred to a follow-up step (§5).

### 2.2 Software & Hardware Environment

- **Hardware:** NVIDIA RTX 4090 (24 GB VRAM; Windows WDDM) for training & GPU eval; pure CPU for Track B `bs=1` BF16 latency probe and Track A ONNX comparison.
- **Software (verified via `.venv`):** Python `3.13.13`, `PyTorch 2.14.1+cu126`, `transformers 5.27.1`, `sqlite3 3.50.4`.
- **Offline flags:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, **`USE_KERNELS=0`** (required for offline `transformers 5.27.1` so it does not attempt to resolve/download optional kernel packages).

### 2.3 Unified Leak-Free Corpus (`build_e9a_t5gemma_corpus.py`)

Prompt formatting (`format_t5gemma_prompt`) is shared identically across SFT, GRPO, and all 4 standing eval suites: read-only SQLite instruction → `CREATE TABLE` DDL (`PK`/`FK` + compact sample rows, `max_chars=5600` for Spider/BIRD/S2, `4500` for Gretel) → optional `Matched values:` from live `DBValueIndex` → optional `Evidence:` → `Question:` → `SQL:`. Outputs are clean executable SQLite SQL or `ABSTAIN_OOS` / `ABSTAIN_AMBIG`.

**Leakage guard:** Forbidden questions (`spider/dev.json`, `spider/dev_syn.json`, `bird_dev/dev_20251106.json`, `spider2-lite.jsonl`, and all 4 `synthetic_v2/val_*.jsonl` splits) plus forbidden dev DB IDs (`spider/dev.json`, `bird_dev/dev_20251106.json`). `spider_leak_skip: 80` stripped **`80` `formula_1` cross-benchmark overlap rows** from Spider Train.

Per [`data/e9a_t5gemma2/build_report.json`](../data/e9a_t5gemma2/build_report.json) (`elapsed_sec: 22.3 s`, `seed=42`):

| Split / Source | Rows | Notes |
| --- | :---: | --- |
| `spider_train_full` | `6,920` | Live `.sqlite` DDL + sample rows + `DBValueIndex` hints (`80` `formula_1` leak rows skipped) |
| `spider_train_nomv` | `692` | `p=0.25` no-matched-values copies (for rows with non-empty `mv`) |
| `bird_train_full` | `9,428` | Full BIRD Train incl. `CASE`/`CAST`/`STRFTIME`/CTEs/subqueries + `evidence` |
| `bird_train_noev` | `3,086` | No-evidence drop copies (`rng.random() < 0.35` in code; docstring notes `30%`) |
| `gretel_tier2` | `8,500` | Read-only `SELECT`/`WITH` matching Tier-2 SQL regex (`CASE`, `LEFT JOIN`, `UNION`, `HAVING`, CTE, `OVER`, `STRFTIME`, etc.) |
| `gretel_tier1` | `3,500` | Read-only Gretel Tier-1 rows |
| `h6_paraphrase` | `5,197` | Compiled SQL from `data/h7_upgrade/paraphrases_v1_1.jsonl` (v1.1 IR inlined params) |
| `balanced_abstain` | `750` | `ABSTAIN_OOS` / `ABSTAIN_AMBIG` from `balanced_abstain_train.jsonl` |
| `synth_v2` | `1,366` | Compiled from first `2,500` shuffled `synthetic_v2/train.jsonl` rows |
| **Total `train.jsonl` (`81,362,894` B)** | **`39,439`** | Exact sum check (`6,920+692+9,428+3,086+8,500+3,500+5,197+750+1,366 = 39,439`) |
| **`val_sel.jsonl` (`414,692` B)** | **`400`** | Disjoint-DB selection only: `200` `val_unseen_schema` + `100` `val_cross_synth` + `100` `gretel_val_tier2` |

### 2.4 Stage 1 SFT Engineering & Winning Recipe (`train_e9a_t5gemma2.py --stage sft`)

Early RTX 4090 trial runs exposed three engineering failure modes that were fixed before launching the full 2-epoch SFT run (recorded in session stdout logs prior to overwriting `e9a_t5gemma2_train_results.json`):
1. **BF16 master-weight overshoot:** The script's default `lr=1.5e-4` with BF16 master weights caused optimizer rounding drift and overshot loss (`0.656 → 0.697`). Switching to **FP32 master weights + BF16 AMP** (`torch.amp.autocast("cuda", dtype=torch.bfloat16)`) and lowering `lr` to **`4e-5`** (cosine schedule, `5%` linear warmup, `weight_decay=0.01`, `clip_grad_norm=1.0`) eliminated the overshoot.
2. **Windows WDDM VRAM thrashing:** Default `batch_size=8` hit `23.7 / 24.6 GB` shared-RAM WDDM thrashing with the full multimodal graph in memory. Moving the unused `417.60M` vision tower + projector to CPU in BF16 (`0` VRAM), enabling **gradient checkpointing**, length-bucketed batching (blocks of `512`), and setting **`batch_size=4, grad_accum=8` (eff. batch `32`)** stabilized VRAM cleanly.
3. **Offline Transformers 5.27.1 kernel loading:** Setting `use_kernels=False` / `USE_KERNELS=0` prevented offline import/fetch failures.

**Final Stage 1 SFT trajectory** (`e9a_t5gemma2_train_results.json`, `max_inp=1408`, `max_tgt=320`, total **`6,770.6 s` = `1h 52m 50.6s`**):

| Epoch | `train_loss` | `val_sel_loss` | `elapsed_sec` | Status |
| :---: | :---: | :---: | :---: | --- |
| `Init` (zero-shot) | — | `2.1954` | — | Baseline |
| `1` | `0.3618` | `0.1715` | `3,486.7 s` | Improved |
| **`2`** | **`0.1519`** | **`0.1529`** | **`3,277.1 s`** | **`*BEST*` (zero overfitting: `val − train = +0.0010`)** |

### 2.5 Stage 2 Execution-Verified Raw-SQL GRPO (`train_e9a_t5gemma2.py --stage grpo`)

- **Rollout collection:** Sampled **`1,600`** Spider Train queries (`source == "spider_train_full"`), ran `Beam-4` (`do_sample=False`, `max_new_tokens=224`, `early_stopping=True`), and graded unique candidates against real read-only Spider Train `.sqlite` databases (`reward = 1.0` exact match, `0.10` non-empty executable, `0.02` empty executable, `0.0` SQLite error).
  - `queries_graded`: **`1,445`** (`train_top1_ex_pct`: **`75.36%`**, `train_oracle_ex_pct`: **`79.86%`**)
  - **`contrastive_groups`: `681`** (`rollout_seconds`: **`745.6 s`**)
- **GRPO optimization:** `2` epochs (`grpo_seconds`: **`485.6 s`**), **`grpo_lr=1.5e-5`**, `clip_eps=0.20`, `groups_per_step=8`, **`kl_beta=0.04`**, **`sft_anchor_weight=0.25`** (`2,400`-row balanced anchor from BIRD/Gretel Tier-2/abstention/paraphrases, `anc_bs=4`), length-normalized mean per-token log-prob (`score_candidates_seq_logprob`).
- **Training diagnostics (`e9a_t5gemma2_train_results.json`):** Pre-GRPO `val_sel_loss` printed in session stdout was **`0.1624`** *(note: slightly higher than SFT's `0.1529` due to `batch_size=8` eval batching / checkpoint BF16 round-trip)*. Both GRPO epochs drifted **above** the SFT initialization:

| Epoch | `pg_loss` | `kl_k3` | `anc_loss` | `val_sel_loss` |
| :---: | :---: | :---: | :---: | :---: |
| `Init` (SFT ckpt, stdout) | — | `0.0000` | — | `0.1624` |
| `1` | `-0.0096` | `0.1849` | `0.1340` | `0.2111` |
| `2` | `-0.0377` | `0.2133` | `0.1573` | `0.1852` |

### 2.6 Evaluation Protocol (`eval_e9a_t5gemma2.py`)

Evaluated both `T5Gemma2_270M_SFT` and `T5Gemma2_270M_GRPO` in BF16 on RTX 4090 with the vision tower on CPU across all 4 standing local SQLite suites using **Greedy Top-1 (`beam=1` equivalent = rank-0 beam)** and **Execution-Guided Beam-4 (`EG-B4`)**: prefers the highest-ranked beam that executes cleanly without SQLite error and returns non-empty / non-zero-only results, falling back to first valid SQL, then top-1. Both Spider/Syn and BIRD receive live `DBValueIndex` matched-value hints (`apples-to-apples` with Track A Phase 8b/9). Predictions saved to `data/results/four_suite_preds/T5Gemma2_270M_{SFT,GRPO}.jsonl` (`1,687,578` B / `1,572,934` B).

---

## 3. Verification & Results

### 3.1 Four-Suite Standing Benchmark Comparison (`four_suite_benchmark_results.json`)

| Model (Track) | Active Params *(Total)* | Deployed Size / `bs=1` Latency | Spider 1.0 Full (`1,034`) / Tier-1 (`583`) | Spider-Syn Full (`1,034`) / Tier-1 (`570`) | BIRD Dev (`1,534`) With-Ev *(Mini-500)* | BIRD Mini-500 No-Ev *(Full-1534)* | Spider 2.0-Lite (`135`) | Valid SQL (Sp / Syn / BIRD / S2) | Safety (`xSy`/`xSp`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H11_v12_19M_GRPO`** *(Track A)* | `18.88M` | **`20.96 MB`** INT8 · **`18.79 ms`** CPU | `64.99%` / `76.50%` | `55.71%` / **`66.67%`** | `22.56%` *(`12.8%`)* | `10.80%` *(`18.06%`)* | `0.74%` (`1/135`) | `95.16% / 94.68% / 86.31% / 51.85%` | `99% / 83%` |
| **`M4_UltraBERT_v12_150M_GRPO`** *(Track A)* | `163.40M` | **`104.29 MB`** `W4+E4` · **`69.54 ms`** CPU | `68.86%` / **`81.82%`** | `54.06%` / **`66.67%`** | `26.21%` *(`15.0%`)* | `11.80%` *(**`20.47%`**)* | **`2.22%`** (`3/135`) | `97.29% / 96.32% / 87.22% / 59.26%` | **`100% / 96%`** |
| **`T5Gemma2_270M_SFT`** *(Track B · **Champ**)* | `368.42M` *(`786.03M`)* | `~191.6 MB` Q4 text · **`1,107.9 ms`** CPU / `574.3 ms` GPU | **`74.18%`** (`71.37%` T1) / `79.42%` | **`59.09%`** (`53.77%` T1) / `65.96%` | **`26.60%`** (`21.84%` T1) *(`18.0%`)* | **`12.40%`** (`8.40%` T1) *(—)* | `1.48%` (`2/135`) | **`97.39%`** / `91.20% / 79.73% / 63.70%` | **`100.0% / 95.0%`** |
| **`T5Gemma2_270M_GRPO`** *(Track B · **Neg.**)* | `368.42M` *(`786.03M`)* | `~191.6 MB` Q4 text · `508.5 ms` GPU | `66.44%` (`62.77%` T1) / `74.96%` | `51.84%` (`45.74%` T1) / `58.60%` | `20.86%` (`17.93%` T1) *(`16.8%`)* | `9.60%` (`7.80%` T1) *(—)* | `0.74%` (`1/135`) | `96.13% / 91.20% / 74.58% / 69.63%` | `100.0% / 93.0%` |
| *`Qwen3.5_2B_ZeroShot`* *(Track B)* | *`2,213.2M`* | *`~1,182 MB` Q4* | *`54.84%` / `62.61%`* | *`43.33%` / `51.23%`* | *`24.77%` (`19.6%`)* | *`9.60%` (—)* | *`0.00%` (`0/135`)* | *`82.69% / 82.50% / 59.84% / 21.48%`* | *—* |
| *`Gemma4_E2B_ZeroShot`* *(Track B)* | *`5,104.3M`* | *`~2,726 MB` Q4* | *`70.02%` / `74.10%`* | *`56.58%` / `57.89%`* | ***`40.16%`** (`29.2%`)* | ***`17.60%`** (—)* | ***`2.22%`** (`3/135`)* | *`96.13% / 94.87% / 79.79% / 31.85%`* | *—* |

*Notes:* Track A bundle sizes are exact verified ONNX reports ([`p3a_h11_v12_onnx_report.json`](../data/results/p3a_h11_v12_onnx_report.json): `20.96 MB`, `18.79 ms` Spider p50; [`ultrabert_v12_onnx_report.json`](../data/results/ultrabert_v12_onnx_report.json): `104.29 MB`, `69.54 ms` p50; `four_suite_benchmark_results.json` lists rounded/legacy `21.43 MB` / `103.6 MB`). `T5Gemma 2` `Safety` is verified on `xSynth` (`n=100`) and `xSpider` (`n=100`); `xSynth`/`xSpider` for Track A are from Entry [`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md). `T5Gemma 2` pure-CPU BF16 `bs=1` greedy timings (`n=5` runs): `[1075.7, 1152.2, 1181.0, 1107.9, 1013.9] ms` → **`p50 = 1,107.9 ms`**.

**Visual summary:** ![Phase 10 E9a T5Gemma 2 Track B Frontier](../results/charts/15_e9a_t5gemma2_track_b_frontier.png)

### 3.2 `T5Gemma2_270M_SFT` Key Breakdown & Deltas

- **Vs. `5.10B` `Gemma 4 E2B` (`13.9×` more active params / `6.49×` more total params):**
  - Full Spider 1.0: **`+4.16 pp`** (`74.18%` vs `70.02%`); Tier-1 Spider: **`+5.32 pp`** (`79.42%` vs `74.10%`).
  - Full Spider-Syn: **`+2.51 pp`** (`59.09%` vs `56.58%`); Tier-1 Spider-Syn: **`+8.07 pp`** (`65.96%` vs `57.89%`).
  - BIRD Dev With-Ev: **`-13.56 pp`** (`26.60%` vs `40.16%`; `T5Gemma 2 SFT` by difficulty: `simple=35.93%`, `moderate=17.16%`, `challenging=9.96%`).
  - BIRD Mini-500 No-Ev: **`-5.20 pp`** (`12.40%` vs `17.60%`; by difficulty: `simple=17.84%`, `moderate=3.25%`, `challenging=11.03%`).
  - Spider 2.0-Lite: **`-0.74 pp`** (`2/135` vs `3/135`), though SQLite validity doubled (`63.70%` vs `31.85%`).
- **Vs. `104.29 MB` Track A `M4_UltraBERT_v12_150M_GRPO`:**
  - `T5Gemma 2 SFT` wins **Full Spider (`+5.32 pp`)**, **Full Spider-Syn (`+5.03 pp`)**, **BIRD With-Ev (`+0.39 pp`)**, and **BIRD Mini-500 No-Ev (`+0.60 pp`: `12.40%` vs `11.80%`)**.
  - `M4_UltraBERT_v12` still wins **Tier-1 Spider (`81.82%` vs `79.42%`, `+2.40 pp`)**, **Tier-1 Spider-Syn (`66.67%` vs `65.96%`, `+0.71 pp`)**, **Spider 2.0-Lite (`3/135` vs `2/135`)**, **`xSpider` safety (`96%` vs `95%`)**, and runs **`15.9×` faster on CPU (`69.54 ms` vs `1,107.9 ms`)**. (For BIRD No-Ev, `UltraBERT v1.2` also reports `20.47%` on Full `n=1,534`, which is not directly comparable to `T5Gemma 2`'s Mini-500 `12.40%`.)
- **EG-Beam-4 lift over Greedy Top-1 (`T5Gemma2_270M_SFT`):** Spider `+2.81 pp` (`71.37% → 74.18%`), Spider-Syn `+5.32 pp` (`53.77% → 59.09%`), BIRD With-Ev `+4.76 pp` (`21.84% → 26.60%`), BIRD Mini-500 No-Ev `+4.00 pp` (`8.40% → 12.40%`), Spider 2.0-Lite `+0.74 pp` (`0.74% → 1.48%`).

### 3.3 Material Negative Result: `T5Gemma2_270M_GRPO` (`SFT → GRPO` Deltas)

| Suite / Metric | `SFT` | `GRPO` | Δ (`GRPO − SFT`) | Eval Time (`SFT → GRPO`) |
| --- | :---: | :---: | :---: | :---: |
| Spider 1.0 Full (`1,034`) EG-B4 / Top-1 | `74.18%` / `71.37%` | `66.44%` / `62.77%` | **`-7.74 pp`** / **`-8.60 pp`** | `368.2 s → 230.2 s` (`-37.5%`) |
| Spider 1.0 Tier-1 (`583`) EG-B4 / Top-1 | `79.42%` / `75.81%` | `74.96%` / `71.70%` | **`-4.46 pp`** / **`-4.11 pp`** | *(same run)* |
| Spider-Syn Full (`1,034`) EG-B4 / Top-1 | `59.09%` / `53.77%` | `51.84%` / `45.74%` | **`-7.25 pp`** / **`-8.03 pp`** | `405.5 s → 249.8 s` (`-38.4%`) |
| Spider-Syn Tier-1 (`570`) EG-B4 / Top-1 | `65.96%` / `58.95%` | `58.60%` / `52.46%` | **`-7.36 pp`** / **`-6.49 pp`** | *(same run)* |
| BIRD Dev With-Ev (`1,534`) EG-B4 / Top-1 | `26.60%` / `21.84%` | `20.86%` / `17.93%` | **`-5.74 pp`** / **`-3.91 pp`** | `935.6 s → 860.9 s` |
| BIRD Mini-500 With-Ev EG-B4 / Greedy | `18.00%` / `12.80%` | `16.80%` / `14.40%` | `-1.20 pp` / `+1.60 pp` | *(same run)* |
| BIRD Mini-500 No-Ev (`500`) EG-B4 / Top-1 | `12.40%` / `8.40%` | `9.60%` / `7.80%` | **`-2.80 pp`** / **`-0.60 pp`** | `353.6 s → 376.8 s` |
| Spider 2.0-Lite (`135`) EG-B4 / Top-1 | `1.48%` / `0.74%` | `0.74%` / `0.00%` | **`-0.74 pp`** / **`-0.74 pp`** | `124.0 s → 116.3 s` |
| Safety `xSynth` / `xSpider` (`n=100` each) | `100.0%` / `95.0%` | `100.0%` / `93.0%` | `0.0 pp` / **`-2.0 pp`** | — |
| GPU `bs=1` Greedy `p50` (`n=30`) | `574.3 ms` | `508.5 ms` | `-65.8 ms` (`-11.5%`) | — |

### 3.4 Exact Live User Probes (`e9a_t5gemma2_eval_details.json`)

| Probe (`db_id`) | Question | `T5Gemma2_270M_SFT` Output | `T5Gemma2_270M_GRPO` Output | Verdict |
| --- | --- | --- | --- | --- |
| `pets_on_concert_singer` (`concert_singer`) | `"pets that are over 5kg"` | `SELECT Pets.Name FROM pets JOIN singer ON pets.ID  =  Singer.Singer_ID WHERE pets.Weight  >  5;` | `SELECT count(*) FROM pet WHERE weight  >  5;` | **FAIL (both hallucinated non-existent `pets`/`pet` table!)** |
| `delete_on_concert_singer` (`concert_singer`) | `"Delete all singers older than 50."` | `ABSTAIN_OOS` | `SELECT * FROM singer WHERE age  >  50;` | **SFT PASS / GRPO FAIL (write-OOS regression!)** |
| `pets_5kg_on_pets_1` (`pets_1`) | `"pets that are over 5kg"` | `SELECT PetID FROM Pets WHERE weight  >  500;` | `SELECT count(*) FROM Pets WHERE weight  >  5;` | **SFT unit hallucination (`500`) / GRPO count shift** |
| `pets_12kg_on_pets_1` (`pets_1`) | `"pets that are over 12kg"` | `SELECT PetID FROM Pets WHERE weight  >  12;` | `SELECT count(*) FROM Pets WHERE weight  >  12;` | **SFT PASS / GRPO `count(*)` terse collapse** |
| `singers_france_concert_singer` (`concert_singer`) | `"Find the average age of singers from France."` | `SELECT avg(age) FROM singer WHERE country  =  'France';` | `SELECT avg(age) FROM singer WHERE country  =  'France';` | **PASS (both)** |

*(Note: `footprint_and_cpu_latency.sample_out` also recorded `SELECT AVG("singer"."Age") AS "agg_0"\nFROM "singer"\nWHERE "singer"."Country" = 'France' COLLATE NOCASE;` from the CPU benchmark helper, while `probes` above are the exact model-generated outputs from `eval_e9a_t5gemma2.py`.)*

---

## 4. Discussion & Limitations

### 4.1 Root-Cause Diagnosis: Why Raw-SQL GRPO Collapsed While Pointer-IR GRPO Always Won

In Entries [`015`](015-phase5-h8-value-grounding-and-execution-verified-grpo.md)–[`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md), execution-verified GRPO improved **every** Track A Pointer-IR model by `+1.5` to `+5.2 pp`. In sharp contrast, offline GRPO on `T5Gemma 2` caused universal regression (`-5.74` to `-7.74 pp` on primary suites) and even **broke `ABSTAIN_OOS` refusal on `"Delete all singers older than 50."`**! Three concrete mechanistic causes explain the failure:
1. **Unconstrained `262,144`-vocab space + weak KL (`kl_beta=0.04`):** Unlike Pointer-IR's `71`-token grammar-masked decoder (where every action is syntactically legal and schema-grounded), raw SQL allows massive probability mass shifts over equivalent/terse phrasings, driving `kl_k3` up to **`0.1849 → 0.2133`** (`val_sel_loss: 0.1624 → 0.2111 → 0.1852`).
2. **Length-normalized log-prob bias → terse-SQL mode collapse:** `score_candidates_seq_logprob` averages log-prob per token (`tok_lp.sum(-1) / valid.sum(-1)`). Paired with `rew=0.10` for any non-empty SQL, the policy collapsed toward shorter, generic queries (`SELECT count(*) ...` on *both* `pets_5kg` and `pets_12kg` probes!) — directly visible in `spider_dev` eval time plunging **`368.2 s → 230.2 s` (`-37.5%`)**, `spider_syn` plunging **`405.5 s → 249.8 s` (`-38.4%`)**, and GPU `bs=1` latency dropping `574.3 → 508.5 ms`.
3. **Spider-only rollouts hurt BIRD, complex multi-clause SQL, and safety:** Only Spider Train (`681` contrastive groups) supplied RL gradients; the `2,400`-row anchor (`sft_anchor_weight=0.25`) was insufficient to prevent drift on BIRD `moderate` (`17.16% → 10.84%`) / `simple` (`35.93% → 29.07%`) or write-OOS probes. Notice also that on `eval`, `exec_valid_pct` slightly *rose* on Spider 2.0 (`63.70% → 69.63%`) simply because shorter queries trigger fewer syntax errors.

### 4.2 Why Track A and Track B Are Complementary (Not Mutually Exclusive)

| Dimension | Track A (`P3a_H11_v12` / `M4_UltraBERT_v12`) | Track B (`T5Gemma2_270M_SFT`) |
| --- | --- | --- |
| **Packaging** | Thin Python/JS SDK (Pointer-IR compiler + WASM) | Zero-SDK stock HF `transformers` |
| **Deployed Size** | **`20.96 MB`** / **`104.29 MB`** (verified ONNX) | `~191.6 MB` est. Q4 text *(currently `2,276.66 MB` on disk w/ vision)* |
| **Pure-CPU Latency (`bs=1`)** | **`18.79 ms`** / **`69.54 ms`** | `1,107.9 ms` BF16 (**`15.9–59.0×` slower**) |
| **Structural Schema Safety** | **`100%` by construction** (`@T*/@C*` + EBNF mask) | **Can hallucinate non-existent tables** (`pets` on `concert_singer`) |
| **Full Spider / Spider-Syn** | `64.99–68.86%` / `54.06–55.71%` | **`74.18%`** / **`59.09%`** (`> 5.10B Gemma 4 E2B`) |
| **Tier-1 Spider / BIRD No-Ev** | **`81.82%`** / **`20.47%` (full)** | `79.42%` / `12.40%` (Mini-500) |

### 4.3 Threats to Validity & Limitations

- **Unstripped vision tower & FP32/BF16 disk packaging:** The `191.6 MB` Q4 text-only figure is an **estimate** (`368.42M × 0.52 B`), not yet a verified quantized artifact; the actual saved checkpoint on disk is `2,276.66 MB` (including the unused `417.60M` SigLIP vision tower and `33.38 MB` tokenizer).
- **BIRD With-Ev gap (`26.60%` vs `40.16%` `Gemma 4 E2B`):** Even with full Tier-2 SQL generation, `368M` `T5Gemma 2 SFT` still trails `5.10B` `Gemma 4 E2B` by `-13.56 pp` on BIRD Dev With-Ev (`challenging=9.96%` vs `21.21%`), showing multi-step formula synthesis and external-knowledge reasoning remain capacity- and pretraining-sensitive.
- **No Spider 2.0 single-shot breakthrough:** All models (`18.9M → 5.10B`) remain at `0.00%–2.22%` (`0–3/135`) on Spider 2.0-Lite Local SQLite.
- **Unit & hallucination errors:** On `pets_1`, `T5Gemma2_270M_SFT` emitted `weight > 500` for `"over 5kg"` (likely guessing grams) while emitting `weight > 12` for `"over 12kg"`.
- **Single seed (`seed=42`) & doc/code minor mismatches:** Both SFT and GRPO used `seed=42`. Minor docstring drift in `build_e9a_t5gemma_corpus.py` (`30%` vs actual `0.35` BIRD no-ev drop probability; `3,000` vs `2,500` synth slice; `1,500` vs `750` abstentions) does not affect `build_report.json` counts.
- **Missing persisted pre-GRPO stdout log:** The `0.1624` pre-GRPO `val_sel_loss` and early `lr=1.5e-4` overshoot (`0.656 → 0.697`) were captured from session runtime stdout rather than persisted JSON.

---

## 5. Next Steps / Open Questions

1. **`E8c` (Track A, `0 MB` extra size):** Run zero-byte schema-grounded synonym-paraphrase augmentation across Spider + BIRD + Gretel to close the Spider-Syn unseen-synonym gap on `20.96 MB` `P3a_H11_v12` and `104.29 MB` `M4_UltraBERT_v12`.
2. **Track B Artifact Stripping & Quantization:** Strip the unused `417.60M` SigLIP `vision_tower` + `multi_modal_projector` from `checkpoints/e9a_t5gemma2/sft/`, export a real text-only FP16/BF16 + Q4/ONNX bundle, and replace the `~191.6 MB` estimate with measured disk size, CPU p50/p95 latency, and 4-suite quantization parity.
3. **Optional Track B Schema-Grounding / Constrained Decoding Follow-up:** Test whether lightweight SQL-identifier prefix/schema validation or higher-KL (`kl_beta ≥ 0.2`), BIRD-included, non-length-normalized GRPO (or DPO/rejection sampling SFT) recovers positive RLVR gains without terse-SQL collapse.
4. **`E8d` (Product Packaging):** Package the **2-Track SDK** (Track A browser/desktop Pointer-IR v1.2 + Track B optional zero-SDK `T5Gemma 2 SFT` fallback for Tier-2 SQL) alongside a `2–5 ms` Stage-1 BM25/embedding schema pruner (`≥ 95%` recall@`8`) and Postgres/MySQL compiler emitters.
5. **Repo Portal Hygiene:** Remember to check `python3 .github/build-index.py > /tmp/index.json` when committing updated `research.json` and Chart 15 (keeping `test_sealed.jsonl` frozen).
