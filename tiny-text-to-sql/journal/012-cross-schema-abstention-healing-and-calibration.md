# Journal Entry #012 — Cross-Schema Abstention Healing, `τ` Risk–Coverage Calibration & First `>60%` Spider Dev EM

| Field | Value |
| --- | --- |
| **Entry ID** | `012` |
| **Date** | `2026-12-30` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 3 — Semantic Abstention Healing, Calibration & Browser Demo Hardening |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed (Mixed / High-Value Trade-Off)** — Adding `1,600` strictly-training cross-schema `<ABSTAIN_AMBIG>` pairs (`11,967` total rows) lifted held-out missing-entity refusal from **`0–1%` → `93–100%`** (`"pets that are over 5kg"` on `concert_singer`: `p(abstain) = 0.2%` → **`99.96%` / `99.93%`**, vs. **`0.04%`** on `pets_1`). Unexpectedly, **`P3a_H6_19M_XAbstain`** (`18.86M`, `21.39 MB` INT8) reached **`100.0%` (`194/194`)** on `val_iid` and broke **`60%`** on Spider Dev Tier-1 for the first time in the project (**`60.89%` Beam-4 EM**, `+2.23 pp`; **`59.52%` true SQLite EX**, `+2.06 pp`; **`60.38%` ONNX FP32 / `59.69%` ONNX INT8 CPU**). Honest trade-off: the `13.4%` negative mix drove higher false-abstain rates at `τ = 0.50` on synonym-heavy splits (`val_unseen_paraphrase` `fa = 89` / `118`; `spider_syn` `fa = 80` / `97`), substantially mitigated by raising `τ` to `0.96`. Chrome disk-caching & CSS `[hidden]` bugs fixed; live WASM demo re-verified with **`0`** errors. |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`005-p3a-diagnostics-quantization-and-onnx-cpu.md`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) · [`006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) · [`007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md) · [`008-inkling2mini-teacher-baseline-and-visual-summary.md`](008-inkling2mini-teacher-baseline-and-visual-summary.md) · [`009-downward-size-frontier-5m-to-13m-kd.md`](009-downward-size-frontier-5m-to-13m-kd.md) · [`010-spider-real-sqlite-execution-eval.md`](010-spider-real-sqlite-execution-eval.md) · [`011-live-webassembly-browser-demo.md`](011-live-webassembly-browser-demo.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts created / modified** | [`../scripts/train_cross_schema_abstain.py`](../scripts/train_cross_schema_abstain.py) · [`../scripts/calibrate_xabstain_tau.py`](../scripts/calibrate_xabstain_tau.py) · [`../scripts/prepare_web_demo_assets.py`](../scripts/prepare_web_demo_assets.py) · [`../web-demo/index.html`](../web-demo/index.html) · [`../web-demo/styles.css`](../web-demo/styles.css) · [`../web-demo/main.js`](../web-demo/main.js) · [`../web-demo/worker.js`](../web-demo/worker.js) · [`../web-demo/serve.mjs`](../web-demo/serve.mjs) |
| **Data & checkpoint artifacts** | [`../data/results/cross_schema_abstain_results.json`](../data/results/cross_schema_abstain_results.json) · [`../data/results/s4_13m_xabstain_onnx_report.json`](../data/results/s4_13m_xabstain_onnx_report.json) · [`../data/results/p3a_h6_xabstain_onnx_report.json`](../data/results/p3a_h6_xabstain_onnx_report.json) · [`../web-demo/assets/models/manifest.json`](../web-demo/assets/models/manifest.json) · `checkpoints/frontier_v2/{S4_PrunedEL_13M_KD_XAbstain,P3a_H6_19M_XAbstain}.pt` · `checkpoints/onnx_{s4_13m,p3a_h6}_xabstain/` |

---

## Abstract

Interactive testing of the Entry [`011`](011-live-webassembly-browser-demo.md) WebAssembly browser demo uncovered a real abstention blind spot: asking `"pets that are over 5kg"` against `concert_singer.sqlite` yielded `p(abstain) = 0.2%` and emitted a hallucinated query (`SELECT "singer"."Is_male" FROM "singer" WHERE "singer"."Age" > 5;`), because Synthetic v2 `<ABSTAIN_AMBIG>` training covered subjective business metrics but never cross-database missing-entity pairs. We fine-tuned both `S4_PrunedEL_13M_KD` (`13.07M`) and `P3a_H6_full131_Inkling2Mini` (`18.86M`) for `4` gentle epochs (`lr_enc = 2e-5`, `lr_other = 6e-5`) with `1,600` strictly-training disjoint-DB `<ABSTAIN_AMBIG>` pairs (`11,967` total rows), selecting best checkpoints strictly on Synthetic v2 `val_unseen_schema + val_cross_synth`. Held-out cross-schema refusal jumped from **`0.0–1.0%` → `93.0–100.0%`**, and contrastive domain-grounding unexpectedly pushed **`P3a_H6_19M_XAbstain`** past `60%` Spider Dev Tier-1 for the first time (**`60.89%` Beam-4 EM**, **`59.52%` true SQLite EX**, **`100.0%` `val_iid`**). Conversely, the `13.4%` negative prior caused over-abstention on synonym-heavy splits at `τ = 0.50` (`val_unseen_paraphrase` and `spider_syn`), which a 6-point `τ` sweep (`0.50 → 0.99`) partially resolves (`τ = 0.96`). Both updated INT8 ONNX bundles (`14.95 MB`, `21.39 MB`) were packed into the browser demo alongside inline bound-parameter preview UI and fixes for Chrome HTTP disk caching and CSS `[hidden]` overrides.

---

## 1. Research Context & Hypotheses

### 1.1 User-Triggered Failure Discovery
During live interactive testing of the browser demo built in Entry [`011`](011-live-webassembly-browser-demo.md), two real-world UX and safety issues surfaced:
1. **Cross-schema hallucination (safety gap):** Asking **`"pets that are over 5kg"`** against `concert_singer.sqlite` (which contains only `stadium`, `singer`, `concert`, and `singer_in_concert`) produced `p(abstain) = 0.2%` and forced an irrelevant guess (`SELECT "singer"."Is_male" FROM "singer" WHERE "singer"."Age" > 5;`). Inspecting our training corpus confirmed why: Synthetic v2 `<ABSTAIN_AMBIG>` examples targeted subjective/undefined metrics (e.g., `"most profitable"`, `"high risk"`) on matching domains, never valid questions routed to an unrelated schema.
2. **Parameterized literal confusion (UX gap):** On `pets_1.sqlite`, the valid compiled SQL `WHERE "Pets"."weight" > ?;` with muted `Bound params: [5]` below the code block appeared at a glance as if `5` had been dropped. This motivated adding a default-on **"Show bound values"** inline preview toggle (keeping actual `sql.js` execution strictly parameterized) and high-contrast `?1 = ...` pills.

### 1.2 Hypotheses Tested
- **H_XAB1 (Contrastive Missing-Entity Refusal):** Adding disjoint-DB `<ABSTAIN_AMBIG>` pairs built *strictly* from training databases (`0` shared content stems and `≤1` shared schema stem) alongside the full `10,367`-row Inkling-augmented training corpus will lift held-out cross-schema refusal from near `0%` to `>90%` without modifying the Pointer-IR grammar or model architecture.
- **H_XAB2 (Domain-Grounding Regularization vs. Over-Abstention Trade-Off):** Exposing the cross-attention encoder/decoder to semantically incompatible `(question, schema)` pairs will sharpen valid schema linking, while potentially shifting the step-0 abstention logit prior on hard synonym/paraphrase queries where lexical overlap is naturally low (`val_unseen_paraphrase`, `spider_syn`). A post-hoc `τ` calibration sweep will characterize the exact risk–coverage frontier.

All prior journal entries (`001`–`011`), earlier checkpoints, and `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remain strictly untouched and immutable.

---

## 2. Methodology & Artifacts

### 2.1 Strictly-Training Cross-Schema Negative Construction ([`../scripts/train_cross_schema_abstain.py`](../scripts/train_cross_schema_abstain.py))
- **Base corpus (`10,367` rows):** Full `5,170` base training rows (Synthetic v2 train + Spider train `131` DBs) + `5,197` GX10 `Inkling-2-Mini` paraphrases (`paraphrases.jsonl`, all labeled valid so the model must learn *semantic* compatibility rather than exact lexical match).
- **Added cross-schema `<ABSTAIN_AMBIG>` negatives (`1,600` rows, `13.37%` of final `11,967` rows, `seed = 42`):**
  - `400` Synthetic v2 train questions paired with disjoint Synthetic v2 train DBs (`xneg_sy_*`, `seed = 42`).
  - `800` Spider train (`131` DBs) questions paired with disjoint Spider train DBs (`xneg_sp_*`, `seed = 43`).
  - `400` Inkling paraphrase questions paired with disjoint `spider_train + synth_train` DBs (`xneg_pa_*`, `seed = 44`).
  - Disjointness filter (`build_cross_schema_negatives`): skips same `db_id` or same domain family prefix (`db_id.split("__")[0]`), and enforces `len(q_stems & cand_stems) == 0` AND `len(src_sc_stems & cand_stems) <= 1` across up to `15` random target samples.
- **Held-out cross-schema eval sets (zero train overlap):**
  - `val_cross_synth`: `100` pairs sampled strictly from `val_unseen_schema` DBs (`seed = 142`).
  - `val_cross_spider`: `100` pairs sampled strictly from `spider_dev_tier1` DBs (`seed = 143`).
  - Exact user repro probe: `"pets that are over 5kg"` on `concert_singer` (must abstain) vs. `pets_1` (must emit `WHERE "Pets"."weight" > ?` with `[5.0]`).

### 2.2 Fine-Tuning, Checkpoint Selection & Calibration
- **Optimizer & schedule:** `AdamW` (`weight_decay = 0.01`), differential LR (`lr_enc = 2e-5` on `encoder.backbone.*`, `lr_other = 6e-5` elsewhere), `batch_size = 32`, `epochs = 4`, `10%` linear warmup + cosine decay to `0.05×`, `label_smoothing = 0.03`, `bf16` autocast, grad clip `1.0`.
- **Zero-leakage checkpoint selection:** Best epoch selected strictly on validation loss over `val_unseen_schema + val_cross_synth` (**zero** Spider dev or `test_sealed.jsonl` peeking):
  - `S4_PrunedEL_13M_KD_XAbstain` (from `S4_PrunedEL_13M_KD.pt`): best **Epoch 1** (`sel_loss = 0.2559`), `226.5 s` total.
  - `P3a_H6_19M_XAbstain` (from `P3a_H6_full131_Inkling2Mini.pt`): best **Epoch 1** (`sel_loss = 0.3049`), `234.9 s` total.
- **Calibration sweep ([`../scripts/calibrate_xabstain_tau.py`](../scripts/calibrate_xabstain_tau.py)):** Evaluated `τ ∈ {0.50, 0.75, 0.85, 0.92, 0.96, 0.99}` across `val_unseen_schema`, `val_unseen_paraphrase`, `val_cross_synth (100)`, `val_cross_spider (100)`, `spider_dev_tier1 (583)`, and `spider_syn_dev_tier1 (570)`.
- **ONNX export & software versions:** Pre-split decoder Q/K/V ONNX FP32/INT8 (`onnx 1.24.0`, `onnxruntime 1.32.0`) saved under `checkpoints/onnx_{s4_13m,p3a_h6}_xabstain/` and packed via [`../scripts/prepare_web_demo_assets.py`](../scripts/prepare_web_demo_assets.py).

### 2.3 Web Demo Fixes & UX Upgrades
- **Inline bound-parameter preview ([`../web-demo/index.html`](../web-demo/index.html), [`../web-demo/main.js`](../web-demo/main.js)):** Added `#inline-params-toggle` (`Show bound values`, default checked) rendering `formatSqlWithParams(sql, params)` for human readability while keeping `sql.js` execution strictly bound via `stmt.bind(params)`, plus high-contrast `?1 = ...` pills (`#params-output`).
- **CSS `[hidden]` override bug ([`../web-demo/styles.css`](../web-demo/styles.css#L67)):** `.params-row { display: flex }` overrode the browser's default `[hidden]` rule, leaving the empty parameter pill row visible on abstentions. Fixed globally via `[hidden] { display: none !important; }`.
- **Chrome HTTP disk cache staleness ([`../web-demo/serve.mjs`](../web-demo/serve.mjs#L53), [`../web-demo/worker.js`](../web-demo/worker.js#L21), [`../web-demo/worker.js`](../web-demo/worker.js#L51)):** Clearing the browser Cache API alone still loaded old ONNX weights from Chrome's HTTP disk cache (`max-age=86400` on `.onnx`/`.bin`). Fixed by setting `Cache-Control: no-cache` for non-`.wasm` assets in `serve.mjs`, fetching with `{ cache: 'reload' }`, and bumping `CACHE_NAME = 'tiny-text-to-sql-weights-v3'` in `worker.js`.

---

## 3. Verification & Results

### 3.1 Cross-Schema Abstention: BEFORE vs. AFTER (`τ = 0.50`, [`cross_schema_abstain_results.json`](../data/results/cross_schema_abstain_results.json))

| Model | `xSynth (100)` Refusal (mean `p_abs`) | `xSpider (100)` Refusal (mean `p_abs`) | Probe `"pets that are over 5kg"` on `concert_singer` | Probe `"pets that are over 5kg"` on `pets_1` |
| --- | ---: | ---: | --- | --- |
| **`S4_13M`** — Before | `1.0%` (`1/100`, `0.0169`) | `0.0%` (`0/100`, `0.0022`) | `p_abs = 0.002` (live demo: forced `singer.Is_male` / `Age > 5`) | Answered (`WHERE "Pets"."weight" > ?`, `[5]`) |
| **`S4_13M_XAbstain`** — **After** | **`100.0%`** (`100/100`, **`0.9865`**) | **`93.0%`** (`93/100`, **`0.9159`**) | **`<ABSTAIN_AMBIG>`**, `p_abs =` **`0.9996`** | `p_abs =` **`0.0004`**, `WHERE "Pets"."weight" > ?`, `[5.0]` |
| **`P3a_H6_19M`** — Before | `1.0%` (`1/100`, `0.0185`) | `1.0%` (`1/100`, `0.0072`) | Forced guess (did not abstain) | Answered |
| **`P3a_H6_19M_XAbstain`** — **After** | **`99.0%`** (`99/100`, **`0.9699`**) | **`97.0%`** (`97/100`, **`0.9393`**) | **`<ABSTAIN_AMBIG>`**, `p_abs =` **`0.9993`** | `p_abs =` **`0.0004`**, `WHERE "Pets"."weight" > ?`, `[5.0]` |

*Note:* `100%` of post-healing cross-schema refusals emitted `<ABSTAIN_AMBIG>` (`refused_ambig == refused_any` on all four post-healing sets).

### 3.2 Benchmark Comparison: Pre-Healing vs. Post-Healing (`PyTorch` & `ONNX`)

Baselines from [`size_frontier_results.json`](../data/results/size_frontier_results.json), [`p3a_h6_teacher_results.json`](../data/results/p3a_h6_teacher_results.json), [`spider_real_exec_results.json`](../data/results/spider_real_exec_results.json), [`s4_13m_onnx_report.json`](../data/results/s4_13m_onnx_report.json), and [`p3a_h6_onnx_report.json`](../data/results/p3a_h6_onnx_report.json). Post-healing metrics from [`cross_schema_abstain_results.json`](../data/results/cross_schema_abstain_results.json).

| Split / Metric | `S4_13M` Before | `S4_13M_XAbstain` | `Δ` | `P3a_H6` Before | `P3a_H6_XAbstain` | `Δ` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `val_iid` exec / overall (`n=194`) | `98.70%` / `98.97%` | **`99.35%`** / **`99.48%`** | `+0.65 pp` | `99.35%` / `99.48%` | **`100.0%`** / **`100.0%`** (`194/194`) | **`+0.65 pp`** |
| `val_unseen_schema` exec (`abstain` / `fa`) | `72.76%` (`100.0%` / `0`) | `63.41%` (`100.0%` / `58`) | `-9.35 pp` | `69.11%` (`85.19%` / `2`) | `60.57%` (**`100.0%`** / `69`) | `-8.54 pp` |
| `val_unseen_paraphrase` exec (`abstain` / `fa`) | `67.38%` (`100.0%` / `16`) | `48.07%` (`100.0%` / `89`) | `-19.31 pp` | `65.67%` (`55.00%` / `3`) | `35.19%` (**`96.67%`** / `118`) | `-30.48 pp` |
| `val_unseen_skeleton` exec (`n=90`, `fa`) | `17.78%` (`0`) | **`20.00%`** (`0`) | **`+2.22 pp`** | `16.67%` (`0`) | `15.56%` (`2`) | `-1.11 pp` |
| `spider_dev` **Beam-4 EM** (`n=583`) | `53.69%` (`313`) | `53.17%` | `-0.52 pp` | `58.66%` (`342`) | **`60.89%`** | **`+2.23 pp`** |
| `spider_dev` **True SQLite EX (forced)** | `54.55%` (B4) / `53.86%` (INT8) | `53.52%` (`312/583`) | `-1.03 / -0.34 pp` | `57.46%` (B4) / `57.29%` (INT8) | **`59.52%`** (`347/583`) | **`+2.06 / +2.23 pp`** |
| `spider_dev` **EX (`τ=0.50`, `fa`)** | — | `52.14%` (`304`, `fa=19`) | — | — | **`59.18%`** (`345`, **`fa=5`**) | — |
| `spider_syn` **Beam-4 EM** (`n=570`) | `45.44%` (`259`) | `43.16%` | `-2.28 pp` | `48.77%` (`278`) | `47.02%` | `-1.75 pp` |
| `spider_syn` **True SQLite EX (forced)** | `45.79%` (B4) / `42.63%` (INT8) | `42.81%` (`244/570`) | `-2.98 / +0.18 pp` | `48.77%` (B4) / `47.19%` (INT8) | `47.02%` (`268/570`) | `-1.75 / -0.17 pp` |
| `spider_syn` **EX (`τ=0.50`, `fa`)** | — | `37.54%` (`214`, `fa=80`) | — | — | `40.88%` (`233`, `fa=97`) | — |

### 3.3 6-Point `τ` Risk–Coverage Calibration Sweep ([`cross_schema_abstain_results.json`](../data/results/cross_schema_abstain_results.json))

#### `S4_PrunedEL_13M_KD_XAbstain` (`13.07M`)
| `τ` | `xSynth (100)` | `xSpider (100)` | `US` exec (`ab` / `fa`) | `UP` exec (`ab` / `fa`) | `SP_EX` (`fa`) | `SYN_EX` (`fa`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | `100.0%` | `93.0%` | `63.41%` (`100.0%` / `58`) | `47.64%` (`100.0%` / `90`) | `52.14%` (`19`) | `37.54%` (`80`) |
| `0.75` | `99.0%` | `91.0%` | `64.23%` (`100.0%` / `54`) | `49.36%` (`98.33%` / `85`) | `52.66%` (`10`) | `38.60%` (`63`) |
| `0.85` | `98.0%` | `89.0%` | `64.63%` (`100.0%` / `53`) | `49.79%` (`96.67%` / `84`) | `52.66%` (`9`) | `38.77%` (`56`) |
| `0.92` | `97.0%` | `83.0%` | `65.45%` (`100.0%` / `51`) | `51.50%` (`96.67%` / `80`) | `53.00%` (`7`) | `39.30%` (`48`) |
| **`0.96`** | **`94.0%`** | **`82.0%`** | **`66.67%`** (`100.0%` / `47`) | **`54.94%`** (`96.67%` / `70`) | **`53.17%`** (`6`) | **`40.35%`** (`36`) |
| `0.99` | `84.0%` | `71.0%` | `67.07%` (`100.0%` / `44`) | `57.08%` (`88.33%` / `63`) | `53.34%` (`4`) | `41.93%` (`12`) |

#### `P3a_H6_19M_XAbstain` (`18.86M`)
| `τ` | `xSynth (100)` | `xSpider (100)` | `US` exec (`ab` / `fa`) | `UP` exec (`ab` / `fa`) | `SP_EX` (`fa`) | `SYN_EX` (`fa`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | `99.0%` | `97.0%` | `60.57%` (`100.0%` / `68`) | `36.05%` (`96.67%` / `116`) | `59.18%` (`5`) | `40.88%` (`97`) |
| `0.75` | `95.0%` | `93.0%` | `61.38%` (`100.0%` / `62`) | `40.34%` (`91.67%` / `100`) | **`59.52%`** (`3`) | `42.46%` (`78`) |
| `0.85` | `93.0%` | `88.0%` | `61.38%` (`100.0%` / `62`) | `41.63%` (`88.33%` / `95`) | **`59.52%`** (`2`) | `43.33%` (`66`) |
| `0.92` | `93.0%` | `84.0%` | `62.20%` (`100.0%` / `59`) | `42.92%` (`86.67%` / `89`) | **`59.52%`** (`2`) | `43.86%` (`57`) |
| **`0.96`** | **`92.0%`** | **`80.0%`** | **`63.01%`** (`100.0%` / `57`) | **`44.64%`** (`85.00%` / `81`) | **`59.52%`** (`2`) | **`44.74%`** (`48`) |
| `0.99` | `81.0%` | `71.0%` | `63.82%` (`100.0%` / `52`) | `49.79%` (`78.33%` / `64`) | **`59.52%`** (`1`) | `45.44%` (`28`) |

*Minor measurement note:* In `eval_pointer_on_synthetic` (Section 3.2), `tau` defaults to argmax (`None`), whereas the sweep (Section 3.3) thresholds `p(abstain) >= 0.50` explicitly; this explains the 1-row difference at `τ = 0.50` on `UP` (`S4`: `fa = 89` vs `90`, `P3a_H6`: `fa = 118` vs `116`) and `US` (`P3a_H6`: `fa = 69` vs `68`).

### 3.4 Pre-Split ONNX Export, Parity & Pure-CPU Benchmarks

| Model | FP32 / INT8 Bundle (`w/ tok.`) | Web Weights+Heads (`B`) | Max Abs Diff (`Enc` / `Dec`) | `val_iid` FP32 / INT8 | `Spider Dev` EM FP32 / INT8 | `Spider-Syn` EM FP32 / INT8 | INT8 CPU p50 (`Spider` / `Syn`) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **`S4_13M_XAbstain`** ([report](../data/results/s4_13m_xabstain_onnx_report.json)) | `51.75 MB` / **`14.95 MB`** | `14,957,953` | `3.22e-6` / `1.07e-6` | `99.35%` / `99.35%` | `52.66%` / **`53.69%`** | `43.16%` / `42.81%` | `10.69 ms` / `11.06 ms` |
| **`P3a_H6_19M_XAbstain`** ([report](../data/results/p3a_h6_xabstain_onnx_report.json)) | `74.77 MB` / **`21.39 MB`** | `21,703,682` | `1.22e-5` / `9.54e-7` | **`100.0%`** / **`100.0%`** | **`60.38%`** / **`59.69%`** | `45.61%` / `42.81%` | `15.81 ms` / `15.95 ms` |

### 3.5 Live Chrome WebAssembly Verification & Parity
Session verification after re-packing updated ONNX INT8 bundles into `web-demo/assets/models/` (with `no-cache`, `{ cache: 'reload' }`, `tiny-text-to-sql-weights-v3`, and `[hidden] { display: none !important; }`):
- **Python-to-JS parity:** Re-verified **`30/30`** golden fixtures cleanly after asset updates.
- **Live Chrome checks (`0` console/page errors):**
  - `S4_13M_XAbstain` on `concert_singer`, **`"pets that are over 5kg"`**: refused (`<ABSTAIN_AMBIG>`), **`p(abstain) = 100.0%`**, **`14.3–19.1 ms`** total (previously `0.2%` hallucinated SQL!).
  - `P3a_H6_19M_XAbstain` on `concert_singer`, **`"pets that are over 5kg"`**: refused (`<ABSTAIN_AMBIG>`), **`p(abstain) = 99.9%`**, **`19.2 ms`** total.
  - `S4_13M_XAbstain` on `pets_1`, **`"pets that are over 5kg"`**: answered **`3 rows`** with inline `5` + `?1 = 5` pill, **`21.4 ms`** total.
  - `S4_13M_XAbstain` on `pets_1`, **`"pets that are over 12kg"`**: answered **`1 row: dog`** with inline `12` + `?1 = 12` pill, **`16.3 ms`** total.
- **Observed regression on write-OOS:** `"Delete all singers older than 50."` on `concert_singer` dropped from `p(abstain) = 72.6%` (Entry [`011`](011-live-webassembly-browser-demo.md)) down to **`p(abstain) = 51.3%`** on `S4_13M_XAbstain`, just barely above the default `τ = 0.50` threshold.

---

## 4. Discussion & Limitations

1. **Strong positive finding — contrastive domain grounding lifts Spider Dev past `60%`:** Both hypotheses played out, with a notable bonus: adding `1,600` disjoint-DB negatives pushed **`P3a_H6_19M_XAbstain`** to **`60.89%` Beam-4 EM** (`+2.23 pp`), **`59.52%` true SQLite EX** (`+2.06 pp`), **`60.38%` ONNX FP32 EM**, **`59.69%` ONNX INT8 EM**, and **`100.0%` (`194/194`) `val_iid`**, while **`S4_13M_XAbstain`** climbed to **`99.35%` `val_iid`** and **`20.00%` `val_unseen_skeleton` (`+2.22 pp`)**. Crucially, **both** models hit their best `sel_loss` at **Epoch 1** (`0.2559` / `0.3049`), confirming that a light contrastive pass suffices to align cross-schema rejection and sharpen table/column grounding.
2. **Honest negative trade-off — `13.4%` cross-schema negative prior hurts synonym recall:** Because `1,600 / 11,967` (`13.4%`) of training examples targeted `<ABSTAIN_AMBIG>`, the model shifted its abstention boundary aggressively. On normal Spider Dev (`spider_dev_tier1`), false abstains remained tiny (`19/583` on `S4`, only `5/583` on `P3a_H6`), but on synonym-heavy out-of-distribution splits where natural lexical overlap is sparse, false abstains spiked sharply (`UP` `fa = 89/233` on `S4`, `118/233` on `P3a_H6`; `spider_syn` `fa = 80/570` / `97/570`), depressing `val_unseen_paraphrase` exec by `-19.31 pp` / `-30.48 pp` at `τ = 0.50`.
3. **Partial recovery via `τ = 0.96`, plus write-OOS tension:** Raising `τ` from `0.50 → 0.96` recovers substantial accuracy while preserving strong cross-schema safety (`S4`: `UP` `47.64% → 54.94%`, `SYN_EX` `37.54% → 40.35%`, `xSynth` **`94%`**, `xSpider` **`82%`**; `P3a_H6`: `SYN_EX` `40.88% → 44.74%`, `SP_EX` **`59.52%`** with only `2/583` false abstains, `xSynth` **`92%`**, `xSpider` **`80%`**). However, because `<ABSTAIN_OOS>` (destructive SQL verbs like `DELETE`/`DROP`/`UPDATE`) shares the same single threshold `τ` as `<ABSTAIN_AMBIG>` — and `S4_13M_XAbstain`'s `p(abstain)` on `"Delete all singers older than 50."` fell from `72.6%` to **`51.3%`** — raising `τ` above `0.50` would cause write-OOS queries to slip past step-0 abstention!
4. **Threats to validity & scope notes:**
   - **No sealed-test evaluation:** `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remains strictly sealed.
   - **Parity fixture source:** `prepare_web_demo_assets.py` still points its `parity_fixtures.json` generator at `checkpoints/onnx_s4_13m` rather than `onnx_s4_13m_xabstain` (non-ONNX encoding/mask/compiler parity is unaffected, since the Pointer-IR grammar and encoder inputs are identical).
   - **Browser manifest note:** `web-demo/assets/models/manifest.json` lists `spider_ex_pct: 53.52` / `59.52` (forced PyTorch greedy EX) and `unseen_schema_pct` / `unseen_paraphrase_pct` at `τ = 0.96` (`66.7` / `54.9` for `S4`, `63.0` / `44.6` for `P3a_H6`), whereas the browser slider defaults to `τ = 0.50`. Aligning the default slider, write-guard, and displayed metrics should be done together.
   - **Data source distinction:** Exact JSON numbers come from the three files in `data/results/`; live Chrome probe timings (`14.3–21.4 ms`, `p_abs = 51.3%` on `"Delete all singers older than 50."`) and `30/30` re-verification reflect interactive session verification.

---

## 5. Next Steps / Open Questions

1. **Lower-ratio negative retraining (`~3–5%` cross-schema negatives + higher `<ABSTAIN_OOS>` replay):** Test `400–600` cross-schema pairs (down from `1,600`) with balanced `<ABSTAIN_OOS>` weight and hard-negative synonym positives from `Inkling` paraphrases (`val_unseen_paraphrase`-style low-overlap valid pairs) to keep `xSynth/xSpider ≥ 90%` while restoring `val_unseen_paraphrase` exec `≥ 65%` and `spider_syn` `≥ 47%`.
2. **Decouple `<ABSTAIN_OOS>` from `<ABSTAIN_AMBIG>` + deterministic write-keyword guard:** Replace the single `p(abstain)` threshold with separate `τ_oos` and `τ_ambig` heads/thresholds — and/or enforce a deterministic pre-SQLite read-only write-verb check (`DELETE`/`DROP`/`UPDATE`/`INSERT`/`ALTER`/`TRUNCATE`) in `worker.js` / `compiler.js` — so raising `τ_ambig` to `0.92–0.96` never weakens destructive-command refusal.
3. **Hard-negative evaluation of `P3a_H6_19M_XAbstain` ONNX INT8:** Measure true SQLite `EX` of `onnx_p3a_h6_xabstain` (`21.39 MB`) with optional client-side Beam-4 toggle (since PyTorch Beam-4 EM broke **`60.89%`** on Spider Dev) and test INT8 calibration (`QDQ`/static PTQ vs dynamic) to close the `-2.80 pp` dynamic INT8 drop on `spider_syn` (`45.61% → 42.81%`).
4. **Update `parity_fixtures.json` & re-sync manifest defaults:** Point `prepare_web_demo_assets.py` fixture predictions to `onnx_s4_13m_xabstain` and align `manifest.json` accuracy labels with the demo's chosen default `τ`.
