# Journal Entry #021 — Phase 9 (`H11`): Pointer-IR v1.2 ("Tier-1.5") Upgrade Across Browser (`21.0 MB`) and Desktop (`104.3 MB`) Champions

| Field | Value |
| --- | --- |
| **Entry ID** | `021` |
| **Date** | `2027-01-01` (`build_report.json` `16:32:00Z`; `h11_v12_train_results.json` `18:56:44Z`; `p3a_h11_v12_onnx_report.json` `18:59:20Z`; `ultrabert_v12_onnx_report.json` `19:01:03Z`; `four_suite_benchmark_results.json` `20:12:06Z`; `14_h11_pointer_ir_v12_tier15.png` `20:14:14Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 9 (`H11`) — Pointer-IR v1.2 ("Tier-1.5"), Warm-Started SFT + SQLite GRPO, ONNX Export & Python-to-JS WASM Parity |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed & Verified (`H11` PASSED; `35/35` Python Tests, `50/50` JS Parity Fixtures / `571` Steps; Sealed Test Frozen)** — Upgraded Pointer-IR v1.1 → v1.2 ("Tier-1.5") by appending **+17 fixed tokens** (`IDs 54..70`, `54 → 71`, `max_dec_len: 64 → 96`; **`+16,913`** params / `+0.090%` on `P3a` and **`+25,361`** params / `+0.016%` on `UltraBERT`), warm-starting losslessly (`0` skipped tensors) from `H9`/`H10` checkpoints, and running zero-leakage SFT + SQLite-graded GRPO over **`40,855`** boosted training rows (`38,047` unique + `2,808` v1.2 2× boost). Across the 4 standing local SQLite suites: **`M4_UltraBERT_v12_150M_GRPO`** (**`104.29 MB`** W4A32+Emb4 ONNX; `69.54 ms` CPU p50) jumped to **`68.86%`** Full Spider (`+16.93 pp`, **`81.82%`** Tier-1, **`97.29%`** valid SQL — **`98.3%`** of `5.10B` `Gemma 4 E2B`'s `70.02%`!), **`54.06%`** Full Spider-Syn (`+9.86 pp`), **`26.21%`** BIRD Dev With-Ev (`+8.09 pp`, **beating `2.21B` `Qwen3.5-2B` `24.77%`!**), **`20.47%`** BIRD No-Ev (`+3.19 pp`), and **`2.22%` (`3/135`)** Spider 2.0-Lite (**tying `Gemma 4 E2B` `3/135`!**), while lifting `xSpider` refusal **`93.0% → 96.0%`**. **`P3a_H11_v12_19M_GRPO`** (**`20.96 MB`** INT8 ONNX; `18.79 ms` Spider CPU p50) surged to **`64.99%`** Full Spider (`+15.28 pp`, `76.50%` Tier-1), **`55.71%`** Full Spider-Syn (`+14.32 pp`, **`-0.87 pp`** from `Gemma 4 E2B`'s `56.58%`!), **`22.56%`** BIRD With-Ev (**`+12.00 pp`**, **`2.14×`**), and **`18.06%`** BIRD No-Ev (`+4.11 pp`). Honest trade-offs: `P3a_H11_v12` `xSpider` refusal dipped **`92% → 83%`** and Spider 2.0-Lite dipped `2/135 → 1/135`; `M4_UltraBERT_v12` SFT peaked early (`ep 2/5`) and trailed `P3a_H11_v12` on `val_unseen_paraphrase` (`45.73%` vs `67.92%`) and Full Spider-Syn (`54.06%` vs `55.71%`). **`test_sealed.jsonl` remained permanently untouched.** |
| **Prior entries & commits** | [`020`](020-phase8b-track-a-value-grounding-restored-four-suite-eval.md) (Phase 8b VG-ON 4-suite baseline) · [`019`](019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) (`E9b` Track B baselines) · [`018`](018-phase7b-e8b-ultrabert-embedding-compression-and-roadmap-revision.md) (`E8b` Block-32 INT4 emb) · [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) (`H10` `M4_UltraBERT_150M_GRPO`) · [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) (`H9` `P3a_H9_GRPO_19M`) · Base commit `d549ce6` (working tree changes listed in §2) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Core Python / Tests / Scripts** | [`../tiny_text_to_sql/ir.py`](../tiny_text_to_sql/ir.py) · [`../tiny_text_to_sql/compiler.py`](../tiny_text_to_sql/compiler.py) · [`../tiny_text_to_sql/grammar_mask.py`](../tiny_text_to_sql/grammar_mask.py) · [`../tiny_text_to_sql/__init__.py`](../tiny_text_to_sql/__init__.py) · [`../tiny_text_to_sql/models/encoding.py`](../tiny_text_to_sql/models/encoding.py) · [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py) · [`../tests/test_ir_v12.py`](../tests/test_ir_v12.py) · [`../scripts/build_h11_v12_corpus.py`](../scripts/build_h11_v12_corpus.py) · [`../scripts/train_h11_v12_models.py`](../scripts/train_h11_v12_models.py) · [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py) · [`../scripts/export_ultrabert_v12_onnx.py`](../scripts/export_ultrabert_v12_onnx.py) · [`../scripts/eval_four_suites.py`](../scripts/eval_four_suites.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) |
| **Web Demo / JS Parity** | [`../web-demo/engine/encoding.js`](../web-demo/engine/encoding.js) · [`../web-demo/engine/grammar_mask.js`](../web-demo/engine/grammar_mask.js) · [`../web-demo/engine/compiler.js`](../web-demo/engine/compiler.js) · [`../web-demo/engine/parity_fixtures_v12.json`](../web-demo/engine/parity_fixtures_v12.json) (`175,045` B) · [`../web-demo/engine/parity_test.mjs`](../web-demo/engine/parity_test.mjs) · [`../web-demo/worker.js`](../web-demo/worker.js) |
| **Result JSONs & Chart** | [`../data/h11_v12_corpus/build_report.json`](../data/h11_v12_corpus/build_report.json) (`1,382` B) · [`../data/results/h11_v12_train_results.json`](../data/results/h11_v12_train_results.json) (`19,366` B) · [`../data/results/p3a_h11_v12_onnx_report.json`](../data/results/p3a_h11_v12_onnx_report.json) (`3,771` B) · [`../data/results/ultrabert_v12_onnx_report.json`](../data/results/ultrabert_v12_onnx_report.json) (`260` B) · [`../data/results/four_suite_benchmark_results.json`](../data/results/four_suite_benchmark_results.json) (`18,216` B) · [`../results/charts/14_h11_pointer_ir_v12_tier15.png`](../results/charts/14_h11_pointer_ir_v12_tier15.png) (`575,595` B) |

---

## Abstract

After Entry [`020`](020-phase8b-track-a-value-grounding-restored-four-suite-eval.md) restored Track A SQLite value grounding and confirmed our Tier-1 dominance (`80.62%` Spider Dev / `67.19%` Spider-Syn) alongside a stark **envelope ceiling** on Full Spider (`49.71%–51.93%` vs. `5.10B` `Gemma 4 E2B`'s `70.02%`) and Full BIRD (`10.56%–18.12%` vs. `40.16%`), we executed Phase 9 (`H11`): **Pointer-IR v1.2 ("Tier-1.5")**. Guided strictly by a Train-only AST failure breakdown (zero Dev peeking), we appended **17 fixed IR tokens** (`IDs 54..70`, `54 → 71`, `max_dec_len: 64 → 96`, adding only `16,913–25,361` parameters), extended the deterministic compiler, EBNF grammar mask, and browser JS WASM engine (`50/50` bit-for-bit parity fixtures, `571` steps), built a leak-free v1.2 corpus (`4,590` Spider Train + `24,673` external rows; `40,855` boosted SFT rows), and warm-started both Track A champions through SFT + execution-verified SQLite GRPO. **`M4_UltraBERT_v12_150M_GRPO` (`104.29 MB` W4A32+Emb4 ONNX)** surged **`+16.93 pp`** on Full Spider (`51.93% → 68.86%`, `97.29%` valid SQL), **`+9.86 pp`** on Full Spider-Syn (`44.20% → 54.06%`), **`+8.09 pp`** on BIRD Dev With-Ev (`18.12% → 26.21%`, **surpassing `2.21B` `Qwen3.5-2B` at `24.77%`**), and **`2.22%` (`3/135`)** on Spider 2.0-Lite (**tying `Gemma 4 E2B`**); **`P3a_H11_v12_19M_GRPO` (`20.96 MB` INT8 ONNX)** jumped **`+15.28 pp`** on Full Spider (`49.71% → 64.99%`), **`+14.32 pp`** on Full Spider-Syn (`41.39% → 55.71%`), and **`+12.00 pp` (`2.14×`)** on BIRD Dev With-Ev (`10.56% → 22.56%`). We also verified that `p3a_h11_v12_onnx_report.json`'s `67.92%` INT8 / `68.78%` FP32 figure is **Exact IR Match (`ir_exact_pct`)**, while Greedy SQLite execution accuracy (`ex_raw_gold_pct`) achieves **`76.50%` FP32 (`0.00 pp` PyTorch parity) / `75.13%` INT8 (`-1.37 pp`)**.

---

## 1. Research Context & Hypotheses

In Entry [`020`](020-phase8b-track-a-value-grounding-restored-four-suite-eval.md), Track A's v1.1 Pointer-IR champions dominated Tier-1 Spider (`76.84%–80.62%`) and Tier-1 Spider-Syn (`65.79%–67.19%`), yet automatically scored **`0%`** on every query outside the strict v1.1 Tier-1 envelope (`451/1,034` Spider Dev queries, `464/1,034` Spider-Syn queries, and a large share of BIRD Dev).

Before designing Pointer-IR v1.2, a **Train-only AST failure breakdown** (strictly zero Dev/eval peeking; recorded in this session's pre-implementation diagnostic — not stored as a separate JSON file) quantified why queries fell outside v1.1:
- **Spider Train (`n=7,000`):** `54.7%` v1.1 Tier-1; `7.3%` unprojected `ORDER BY` aggregate; `6.7%` `WHERE` subqueries; `6.5%` set operations (`UNION`/`INTERSECT`/`EXCEPT`); `5.0%` `HAVING`; `2.4%` `OR`; `1.7%` explicit `GROUP BY`; `0.7%` `BETWEEN`/`NOT`.
- **BIRD Train (`n=9,428`):** `48.6%` complex scalar functions (`STRFTIME`, `SUBSTR`, etc.); `15.0%` arithmetic; `10.7%` `GROUP BY`; `9.9%` `CASE`/`IIF`; `8.9%` `CAST`; `7.7%` subquery; `3.1%` `BETWEEN`; `1.8%` `NOT`; `1.6%` `IN`; `1.5%` `HAVING`; `1.1%` `OR`; `0.5%` `LEFT JOIN`; `0.2%` `UNION`.

**Target Hypothesis (`H11`):** Expanding Pointer-IR from v1.1 (`54` fixed tokens) to v1.2 ("Tier-1.5", `71` fixed tokens, `max_dec_len=96`) while keeping subqueries depth `≤ 1` and arithmetic flat 1-level will:
1. Unlock a massive step-change on **Full Spider 1.0 (`n=1,034`)**, **Full Spider-Syn (`n=1,034`)**, and **BIRD Dev (`n=1,534`)** at negligible weight cost (`< 30 KB` FP32).
2. Preserve or improve **Tier-1 accuracy**, **Python-to-JS bit-for-bit parity**, **ONNX CPU footprint** (`~21 MB` browser / `~104 MB` desktop), and **cross-schema abstention safety** (`xSynth`/`xSpider`).
3. Leave complex scalar functions (`STRFTIME`, `SUBSTR`, `CASE WHEN`) and Spider 2.0 multi-CTE workflows explicitly scoped to **Track B (`E9a` `T5Gemma 2`)**.

**Lineage preservation:** Legacy 54-token checkpoints remain **100% backward compatible** (`ir_vocab_size=54`, `allow_v12=False`). Entries [`001`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md)–[`020`](020-phase8b-track-a-value-grounding-restored-four-suite-eval.md) and `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `mtime_utc: 2026-12-27T04:13:23.588056+00:00`) are completely untouched.

---

## 2. Methodology & Artifacts

### 2.1 Pointer-IR v1.2 ("Tier-1.5") Specification & Grammar Invariants

In [`tiny_text_to_sql/models/encoding.py`](../tiny_text_to_sql/models/encoding.py#L18-L92), IDs `0..53` are frozen verbatim (`V11_IR_VOCAB_SIZE = 54`) and **17 fixed tokens** are appended at IDs `54..70` (`71` total):

| IDs | Added Tokens | Purpose / Lowering |
| --- | --- | --- |
| `54–55` | `GROUP`, `HAVING` | Explicit `GROUP BY @C*` (when differing from implicit) and `HAVING` aggregate predicates |
| `56–58` | `OR`, `NOT_IN_LIST`, `NOT_LIKE_CONTAINS` | Disjunctions in `WHERE`/`HAVING`, negated list & negated substring match |
| `59–61` | `UNION`, `INTERSECT`, `EXCEPT` | Top-level compound set operations (`CompoundQueryIR`) |
| `62–65` | `SUBQ`, `IN_SUBQ`, `NOT_IN_SUBQ`, `END_SUBQ` | 1-level `WHERE` scalar and set subqueries |
| `66` | `LEFT_JOIN` | `VIA LEFT_JOIN @T*` outer join attachment |
| `67–70` | `EXPR_ADD`, `EXPR_SUB`, `EXPR_MUL`, `EXPR_DIV` | Flat 1-level binary `SELECT` arithmetic |

Additional **zero-token** upgrades in [`ir.py`](../tiny_text_to_sql/ir.py), [`compiler.py`](../tiny_text_to_sql/compiler.py), and [`build_h11_v12_corpus.py`](../scripts/build_h11_v12_corpus.py):
- **Unprojected `ORDER` aggregates** (`OrderItem.agg`), e.g., `ORDER COUNT_ALL DESC` / `ORDER SUM @C* DESC`.
- **`BETWEEN a AND b` lowering** to `>= a AND <= b` in SQL-to-IR conversion.
- **Single-table `SELECT *` expansion** (`≤ 6` columns) in SQL-to-IR conversion.
- **Automatic `VIA @FK*` disambiguation** on parallel foreign keys.
- **Automatic `CAST(... AS REAL)` division** in `compiler.py` (`EXPR_DIV`) to avoid SQLite integer-division truncation.

**Grammar-mask invariants ([`grammar_mask.py`](../tiny_text_to_sql/grammar_mask.py#L8-L17)):**
- `allow_v12=False` enforces the exact legacy v1.1 grammar for 54-token checkpoints.
- `allow_v12=True` mathematically guarantees: (a) **subquery depth `≤ 1`** with **exactly 1 projected column** and balanced `END_SUBQ`; (b) **matching `SELECT` arity** across `UNION`/`INTERSECT`/`EXCEPT`; and (c) **no `ORDER BY` / `LIMIT` on the left branch** of a compound set query (SQLite rule).

**Lossless warm-start ([`pointer_ir_model.py:655-681`](../tiny_text_to_sql/models/pointer_ir_model.py#L655-L681)):** `warm_start_v11_into_v12` initializes a `ir_vocab_size=71`, `max_dec_len=96`, `max_seq_len=512`, `num_rat_relations=18` model by copying every shape-matched tensor verbatim, slicing prefix rows for expanded tables (`ir_emb`, `ir_out`, `dec_pos_emb`), and verifying `strict=True` load with **`0` skipped tensors**.

### 2.2 Leak-Free v1.2 Corpus & Training Mix

Built by [`scripts/build_h11_v12_corpus.py`](../scripts/build_h11_v12_corpus.py) (`elapsed_sec: 164.7` s; [`build_report.json`](../data/h11_v12_corpus/build_report.json)):

| Source | Kept Rows | Breakdown / Skips |
| --- | :---: | --- |
| `spider_train_v12.jsonl` (`2,581,143` B) | **`4,590`** | `2,943` v1.1-compat + **`1,647` v1.2-new** (`1,712` convert_skip, `53` exec_mismatch, `645` envelope_skip) |
| `bird_train` (in `external_train_v12.jsonl`) | **`7,691`** | `4,130` `bird_train_v12_ev` (`884` ev-only, `622` `uses_v12`) + `3,561` `bird_train_v12` (`539` `uses_v12`; `build_report`: `3,803` v1.1-compat / `642` v1.2-new distinct, `2,279` convert_skip, `2,704` schema_skip) |
| `gretel` (in `external_train_v12.jsonl`) | **`14,982`** | `11,000` v1.1-compat + **`3,982` v1.2-new** (`53,789` convert_skip, `536` exec_mismatch, `465` schema_skip, `3` leak_skip) |
| `sql_create_context` (`scc_v12`) | **`2,000`** | `2,000` v1.1-compat (`63,194` convert_skip, `4,520` leak_skip) |
| **Total `external_train_v12.jsonl` (`12,790,699` B)** | **`24,673`** | **`16,528`** unique external schemas · **`11,789`** external cell DBs (`5,143` rows with `uses_v12=True`) |

**v1.2 feature counts in `build_report.json`:** `GROUP` `1,741` · `SUBQ` `1,438` · `HAVING` `1,154` · `ORDER_UNPROJ_AGG` `611` · `LEFT_JOIN` `495` · `IN_SUBQ` `385` · `NOT_IN_SUBQ` `354` · `INTERSECT` `256` · `OR` `249` · `EXPR_DIV` `165` · `EXPR_SUB` `147` · `UNION` `138` · `EXCEPT` `137` · `EXPR_ADD` `59` · `NOT_IN_LIST` `48` · `EXPR_MUL` `20`.

**Assembled SFT dataset in [`scripts/train_h11_v12_models.py`](../scripts/train_h11_v12_models.py#L190-L232) (`seed=42`):**
- `synth_train`: `1,366`
- `spider_train_v12_merged`: `3,831` canonical v1.1 + `1,732` extra v1.2 = **`5,563`**
- `para_train` (`H6`/`H7`): `5,197`
- `comp_h3_train`: `770`
- `bal_abs_train`: `750`
- `ext_train` (after holding out **`250`** Gretel v1.2 rows from **`250`** disjoint DBs — removing `272` total rows — for `sel_rows`): **`24,401`**
- Unboosted total: **`38,047`**
- 2× upsampling boost on v1.2 rows: **`+1,647`** `spider_v12_boost` + **`+1,161`** `bird_v12_boost` = **`40,855` total SFT rows** (before `max_dec_len=96` filter).
- Selection set (`sel_rows`): `val_unseen_schema` (`300`) + `val_cross_synth` (`100`) + Gretel v1.2 disjoint-DB holdout (`250`). **Zero Spider Dev, Spider-Syn, BIRD Dev, or `test_sealed.jsonl` rows.**

### 2.3 Model Parameter Accounting & Training Hyperparameters

| Model | Warm-Start Base | Total Params (`Δ` vs v1.1) | Breakdown (`emb / enc / dec / heads`) | SFT (`ep / bs×ga / lr_enc, lr_oth`) | GRPO (`ep / lr_enc, lr_oth / anc_bs`) |
| --- | --- | :---: | :---: | :---: | :---: |
| **`P3a_H11_v12_19M`** | `P3a_H9_GRPO_19M.pt` (`18,859,974`) | **`18,876,887`** (`+16,913`, `+0.090%`) | `4,030,464 / 11,057,296 / 3,160,832 / 628,295` | `6 / 32×1 / 6e-5, 3.5e-4` | `2 / 8e-6, 3e-5 / 16` |
| **`M4_UltraBERT_v12_150M`** | `M4_UltraBERT_150M_GRPO.pt` (`163,374,606`) | **`163,399,967`** (`+25,361`, `+0.016%`) | `36,864 / 154,877,784 / 7,100,544 / 1,384,775` | `5 / 16×2 / 3.5e-5, 3.0e-4` | `2 / 5e-6, 3e-5 / 12` |

### 2.4 Environment & Artifacts Created/Modified
- **Hardware:** `NVIDIA GeForce RTX 4090` (CUDA available, Windows)
- **Software stack:** Python `3.13.13` · PyTorch `2.14.1+cu126` · ONNX `1.24.0` · ONNX Runtime `1.32.0` · SQLite `3.50.4` · Offline HF mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_KERNELS=0`)
- **Modified tracked files:** `tiny_text_to_sql/{ir.py,compiler.py,grammar_mask.py,__init__.py}`, `tiny_text_to_sql/models/{encoding.py,pointer_ir_model.py}`, `scripts/{eval_four_suites.py,export_p3a_onnx.py,generate_charts.py}`, `web-demo/engine/{encoding.js,grammar_mask.js,compiler.js,parity_test.mjs}`, `web-demo/worker.js`, `data/results/four_suite_benchmark_results.json`, `EXPERIMENTS.md`, `README.md`, `v2/REPORT.md`, `research.json`.
- **New files created:** `tests/test_ir_v12.py`, `scripts/{build_h11_v12_corpus.py,train_h11_v12_models.py,export_ultrabert_v12_onnx.py}`, `web-demo/engine/parity_fixtures_v12.json` (`175,045` B), `data/h11_v12_corpus/`, `data/results/{h11_v12_train_results.json,p3a_h11_v12_onnx_report.json,ultrabert_v12_onnx_report.json}`, `results/charts/14_h11_pointer_ir_v12_tier15.png` (`575,595` B).

---

## 3. Verification & Results

### 3.1 Unit Tests, Python-to-JS Parity & Sealed-Test Integrity

Verified directly from command output:
- **Python unit tests:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` (in `tiny-text-to-sql/`) → **`Ran 35 tests in 8.907s — OK`** (`28` existing + `7` new v1.2 tests in `test_ir_v12.py`: compound set ops & arity mask, `GROUP`/`HAVING`/unprojected `ORDER` agg, `IN_SUBQ`/`NOT_IN_SUBQ`, `LEFT_JOIN` & `SELECT` arithmetic, legacy v1.1 backward compatibility & warm-start, scalar subquery, `WHERE` `OR`/`NOT_IN`/`NOT_LIKE`).
- **Python-to-JS WASM parity:** `node tiny-text-to-sql/web-demo/engine/parity_test.mjs` →
  - `PASS: 100% bit-for-bit Python-to-JS parity across 30/30 v1.1 fixtures (287 grammar-mask steps, full RAT-SQL matrices, WordPiece IDs, and compiled SQL+params)!`
  - `PASS: 100% bit-for-bit Python-to-JS v1.2 parity across 20/20 Tier-1.5 fixtures (284 grammar-mask steps + compiled SQL+params)!`
  - Combined: **`50/50` fixtures (`571` grammar-mask steps)**.
- **Sealed test check:** `data/synthetic_v2/test_sealed.jsonl` = `298,863` B, `mtime_utc: 2026-12-27T04:13:23.588056+00:00` (unchanged).

### 3.2 SFT & SQLite-Verified GRPO Training Dynamics ([`h11_v12_train_results.json`](../data/results/h11_v12_train_results.json))

| Stage / Model | Time (`s`) | Best Ep | Selection / Joint Metric | Rollout Stats | Synthetic v2 (`iid / us / skel / up`) | Cross-Schema (`xSynth / xSpider`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H11_v12_19M_SFT` | `1,228.6` | `6 / 6` | `sel_loss = 0.2903` *(ep 1–6: `0.3500 → 0.2903`)* | — | `100.0% / 78.67% / 100.0% / 67.58%` (`fa: 52 / 75`, `fc: 0 / 1`) | `99.0% / 89.0%` (`μ_p`: `0.9884 / 0.9018`) |
| **`P3a_H11_v12_19M_GRPO`** | `1,281.9` roll + `806.2` opt | `1 / 2` | `joint = 89.34` (`kl_k3=0.0414`, `anc=0.4775`) | `6,453` q · `97.38%` top-1 · `99.60%` oracle · `6,088` groups | `100.0% / 79.67% / 100.0% / 67.92%` (`fa: 49 / 69`, `fc: 0 / 1`) | `99.0% /` **`83.0%`** (`μ_p`: `0.9866 / 0.8644`) |
| `M4_UltraBERT_v12_150M_SFT` | `2,022.6` | **`2 / 5`** | `sel_loss = 0.3811` *(ep 3–5: `0.3863 → 0.4066`)* | — | `100.0% / 76.33% / 100.0% / 51.19%` (`fa: 49 / 117`, `fc: 1 / 2`) | `100.0% / 91.0%` (`μ_p`: `0.9989 / 0.9256`) |
| **`M4_UltraBERT_v12_150M_GRPO`** | `1,501.7` roll + `1,381.5` opt | `2 / 2` | `joint = 88.16` (`kl_k3=0.0571`, `anc=0.4620`) | `6,437` q · `95.43%` top-1 · `99.04%` oracle · `6,016` groups | `100.0% / 76.33% / 100.0% /` **`45.73%`** (`fa: 56 / 134`, `fc: 0 / 0`) | **`100.0% / 96.0%`** (`μ_p`: `0.9994 / 0.9649`) |

*Reference v1.1 baselines ([`h9_expanded_reranker_results.json`](../data/results/h9_expanded_reranker_results.json), [`h10_modern_encoders_results.json`](../data/results/h10_modern_encoders_results.json)):* `P3a_H9_GRPO_19M` had `us=77.00%`, `up=60.41%`, `xSynth=100.0%`, `xSpider=92.0%`; `M4_UltraBERT_150M_GRPO` had `us=79.33%`, `up=54.27%`, `xSynth=100.0%`, `xSpider=93.0%`. All 5 live user probes passed identically on both v1.2 GRPO champions (`pets_on_concert_singer` `ABSTAIN_AMBIG` `p=0.9994/0.9993`; `delete_on_concert_singer` `ABSTAIN_OOS` `p=0.9995/0.9993`; `pets_5kg`, `pets_12kg`, `singers_france` executed with `p_abstain=0.0003–0.0004`).

### 3.3 Standing 4-Suite Evaluation: v1.1 → v1.2 vs. Track B `E9b` ([`four_suite_benchmark_results.json`](../data/results/four_suite_benchmark_results.json))

| Model (`Decode / Bundle`) | Spider 1.0 Full (`1,034`) / T1 (`583`) | Spider-Syn Full (`1,034`) / T1 (`570`) | BIRD With-Ev Full (`1,534`) / Mini (`500`) | BIRD No-Ev Full (`1,534`) / Mini (`500`) | Spider 2.0-Lite (`135`) | Valid SQL (Sp / Syn / BIRD-Ev / S2) | GPU p50 ms (Sp / BIRD-Ev) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H9_GRPO_19M` *(v1.1 · MBR+NE · `21.39 MB`)* | `49.71%` / `76.84%` *(Gr `46.81%` / `74.10%`)* | `41.39%` / `65.79%` *(Gr `36.85%` / `60.00%`)* | `10.56%` / `6.80%` *(Gr `8.02%`)* | `13.95%` / `8.60%` *(Gr `10.69%`)* | `1.48%` (`2`) | `95.26 / 95.26 / 89.11 / 62.22%` | `28.57 / 37.76` |
| **`P3a_H11_v12_19M_GRPO`** *(v1.2 · MBR+NE · `20.96 MB`†)* | **`64.99%`** / `76.50%` *(Gr `64.41%` / `76.50%`)* | **`55.71%`** / **`66.67%`** *(Gr `54.84%` / `66.32%`)* | **`22.56%`** / `12.80%` *(Gr `17.93%`)* | **`18.06%`** / `10.80%` *(Gr `15.06%`)* | `0.74%` (`1`) | `95.16 / 94.68 / 86.31 / 51.85%` | `29.93 / 43.96` |
| *`Δ P3a` (v1.2 − v1.1)* | **`+15.28`** / `-0.34 pp` | **`+14.32`** / `+0.88 pp` | **`+12.00`** / `+6.00 pp` | **`+4.11`** / `+2.20 pp` | `-0.74 pp` | `-0.10 / -0.58 / -2.80 / -10.37` | `+1.36 / +6.20` |
| `M4_UltraBERT_150M_GRPO` *(v1.1 · CV-B8 · `103.54 MB`)* | `51.93%` / `80.62%` *(Gr `50.48%` / `79.07%`)* | `44.20%` / `67.19%` *(Gr `41.88%` / `64.56%`)* | `18.12%` / `11.80%` *(Gr `17.08%`)* | `17.28%` / `11.00%` *(Gr `16.56%`)* | `1.48%` (`2`) | `94.29 / 93.23 / 82.92 / 52.59%` | `39.85 / 57.05` |
| **`M4_UltraBERT_v12_150M_GRPO`** *(v1.2 · CV-B8 · `104.29 MB`†)* | **`68.86%`** / **`81.82%`** *(Gr `66.05%` / `79.93%`)* | **`54.06%`** / `66.67%` *(Gr `51.26%` / `64.56%`)* | **`26.21%`** / `15.00%` *(Gr `23.14%`)* | **`20.47%`** / `11.80%` *(Gr `17.54%`)* | **`2.22%` (`3`)** | **`97.29 / 96.32 / 87.22 / 59.26%`** | `41.30 / 58.21` |
| *`Δ UltraBERT` (v1.2 − v1.1)* | **`+16.93`** / `+1.20 pp` | **`+9.86`** / `-0.52 pp` | **`+8.09`** / `+3.20 pp` | **`+3.19`** / `+0.80 pp` | **`+0.74 pp`** | `+3.00 / +3.09 / +4.30 / +6.67` | `+1.45 / +1.16` |
| `Qwen3.5_0.8B_ZeroShot` *(Track B · `~455.5 MB` Q4)* | `36.75%` / `46.83%` | `27.27%` / `34.39%` | `10.95%` / `8.00%` | — / `4.60%` | `0.00%` (`0`) | `69.44 / 68.96 / 44.20 / 9.63%` | `242.85 / 676.19` |
| `LFM2.5_1.2B_ZeroShot` *(Track B · `~625.0 MB` Q4)* | `31.62%` / `38.08%` | `24.37%` / `31.05%` | `6.26%` / `5.00%` | — / `2.80%` | `0.00%` (`0`) | `59.96 / 55.51 / 29.92 / 12.59%` | `128.25 / 290.20` |
| `Qwen3.5_2B_ZeroShot` *(Track B · `~1,182.0 MB` Q4)* | `54.84%` / `62.61%` | `43.33%` / `51.23%` | `24.77%` / `19.60%` | — / `9.60%` | `0.00%` (`0`) | `82.69 / 82.50 / 59.84 / 21.48%` | `391.84 / 1405.99` |
| **`Gemma4_E2B_ZeroShot`** *(Track B · `~2,726.0 MB` Q4)* | **`70.02%`** / `74.10%` | **`56.58%`** / `57.89%` | **`40.16%`** / `29.20%` | — / **`17.60%`** | **`2.22%` (`3`)** | `96.13 / 94.87 / 79.79 / 31.85%` | `874.72 / 2009.44` |

*(†Actual serialized ONNX bundle sizes from the export reports; `four_suite_benchmark_results.json` lists pre-export estimates `21.43 MB` / `103.60 MB`. Value-grounding cell-hit rates unchanged: `42.26%` Spider, `41.88%` Syn, `86.70%` BIRD With-Ev, `79.40%` BIRD No-Ev, `74.81%` Spider 2.0-Lite. `M4_UltraBERT_v12` BIRD With-Ev difficulty slices: Simple `38.60%`, Moderate `11.51%`, Challenging `8.23%` [up from `26.51% / 8.80% / 4.76%`]; `P3a_H11_v12`: Simple `34.65%`, Moderate `8.35%`, Challenging `4.76%` [up from `16.51% / 4.06% / 0.87%`].)*

### 3.4 Standalone ONNX Export Reports & Metric-Name Audit

1. **`P3a_H11_v12_19M_GRPO` ([`p3a_h11_v12_onnx_report.json`](../data/results/p3a_h11_v12_onnx_report.json), pre-split Q/K/V, ONNX `1.24.0` / ORT `1.32.0`):**
   - **Sizes:** FP32 bundle **`74.40 MB`** (`enc 58.94 + dec 12.38 + heads 2.40 + tok 0.68`); INT8 bundle **`20.96 MB`** (`enc 15.79 + dec 3.29 + heads_fp16 1.20 + tok 0.68`).
   - **Numerical parity:** `encoder_max_abs_diff = 1.097e-5`, `decoder_max_abs_diff = 9.537e-7`.
   - **CPU Greedy benchmarks (legacy Tier-1 slices, resolving any apparent `67.92%` vs. `76.50%` discrepancy):**
     - `68.78%` (`401/583`) FP32 / **`67.92%` (`396/583`) INT8 is `ir_exact_pct` (Exact IR Match)**, **NOT** execution accuracy.
     - **`ex_raw_gold_pct` (Greedy SQLite EX vs. raw gold):** Spider Tier-1 **`76.50%` FP32 (`0.00 pp` exact parity with PyTorch Greedy `76.50%`)** / **`75.13%` INT8 (`-1.37 pp`)**; Spider-Syn Tier-1 **`66.32%` FP32 (`0.00 pp` vs PyTorch Greedy `66.32%`)** / **`65.61%` INT8 (`-0.71 pp`)**.
     - `ex_ir_gold_pct`: Spider `77.36%` / `76.33%`; Spider-Syn `67.02%` / `66.32%`. `compile_ok_pct`: Spider `97.60%` / `97.26%`; Syn `96.32%` / `95.96%`.
     - Synthetic v2: `val_iid` `100.0%` / `100.0%`, `val_unseen_schema` `79.00%` / `77.33%`, `val_unseen_paraphrase` `66.55%` / `66.89%`.
     - CPU latency (`p50 / p95` ms): Spider **`20.13 / 37.18`** FP32 → **`18.79 / 32.02`** INT8; Spider-Syn **`20.30 / 37.49`** → **`17.67 / 31.43`**.
2. **`M4_UltraBERT_v12_150M_GRPO` ([`ultrabert_v12_onnx_report.json`](../data/results/ultrabert_v12_onnx_report.json), W4A32 + Block-32 INT4 Gather embeddings):**
   - **Sizes:** **`104.29 MB`** total (`encoder_w4a32_emb4_mb: 93.63` + `decoder_w4a32_mb: 4.66` + `heads_fp16_mb: 2.65` + `tokenizer_mb: 3.36`).
   - **Smoke CPU latency:** `cpu_p50_ms: 69.54` (`ir_vocab_size: 71`, `max_dec_len: 96`). *(Minor schema drift noted: the saved JSON uses key `"cpu_p50_ms"`, whereas current working-tree [`scripts/export_ultrabert_v12_onnx.py:129`](../scripts/export_ultrabert_v12_onnx.py#L129) writes `"cpu_4t_p50_ms"`.)*

---

## 4. Discussion & Limitations

1. **Massive Full-Suite Gains at Near-Zero Weight Cost:** Adding 17 tokens (`~0.02–0.09%` parameters) erased almost the entire Full Spider gap to `5.10B` `Gemma 4 E2B` (`68.86%` vs `70.02%` = **`-1.16 pp`** at **`~26×`** smaller size) while beating `2.21B` `Qwen3.5-2B` on **every single suite** (Full Spider `+14.02 pp`, Full Spider-Syn `+10.73 pp`, BIRD With-Ev `+1.44 pp`, Spider 2.0-Lite `+2.22 pp`). Remarkably, `20.96 MB` `P3a_H11_v12` came within **`-0.87 pp`** of `Gemma 4 E2B` on Full Spider-Syn (`55.71%` vs `56.58%`) and **`-5.03 pp`** on Full Spider (`64.99%` vs `70.02%`) at **`~130×`** smaller disk footprint.
2. **Honest Regressions & Training-Dynamic Caveats:**
   - **`P3a_H11_v12` cross-schema safety dip (`xSpider`: `92.0% → 83.0%`):** Notice SFT already dipped to `89.0%` and GRPO dropped another `-6.0 pp` to `83.0%`, alongside Spider 2.0-Lite dropping `2/135 → 1/135` (valid SQL `62.22% → 51.85%`). The smaller `18.88M` decoder likely traded some refusal conservatism for aggressive Tier-1.5 generation on long schemas.
   - **`M4_UltraBERT_v12` early SFT peak & paraphrase conservatism:** `M4_UltraBERT_v12` SFT validation loss bottomed at **`ep 2/5` (`0.3811`)** and rose through `ep 5` (`0.4066`). On `val_unseen_paraphrase`, false abstentions spiked to `134/233` (`45.73%` overall vs. `67.92%` for `P3a_H11_v12`, `fa=69`) and Full Spider-Syn trailed `P3a_H11_v12` (`54.06%` vs `55.71%`). Part of the gap also reflects decoder choice (`MBR+NE` consensus on `P3a` vs. `CompileVerified_Beam8` on `UltraBERT`).
   - **No full-suite CPU INT8 / W4A32 re-eval yet:** `p3a_h11_v12_onnx_report.json` covers legacy Tier-1 slices and Synthetic v2 (not full `1,034`-row v1.2 Spider/Syn or BIRD), and `ultrabert_v12_onnx_report.json` only records a 25-row CPU latency smoke check (`69.54 ms`).
   - **Pre-export size estimate drift:** `four_suite_benchmark_results.json` stores estimated `21.43 MB` / `103.60 MB` rather than the measured ONNX totals (`20.96 MB` / `104.29 MB`).
3. **Remaining Hard Ceiling Outside Tier-1.5:** BIRD's remaining gap to `Gemma 4 E2B` (`26.21%` vs `40.16%`, `-13.95 pp`) and Spider 2.0-Lite's `0.74%–2.22%` ceiling are dominated by **scalar SQLite functions (`STRFTIME`, `SUBSTR`, `CASE`/`IIF`, `CAST`)**, multi-CTE analytical pipelines, and wide-schema pruning (`71.11%` of Spider 2.0-Lite tasks truncated). Those require open-ended SQL generation — directly motivating **Option 2 (`E9a` `T5Gemma 2`)**.

---

## 5. Next Steps / Open Questions

1. **Primary Decision Gate — Option 2 (`E9a` Track B `T5Gemma 2` `270M-270M`):** Fine-tune `google/t5gemma-2-270m-270m` (`~370M` tied seq2seq) with SFT + execution-verified SQLite GRPO on raw SQL (`CREATE TABLE` DDL + cell hints + English) across the exact same 4 standing suites to test whether Track B breaks **`85%+` Full Spider** and **`55%+` BIRD Dev With-Ev** by unlocking `CASE`/`STRFTIME`/`SUBSTR`/window functions/CTEs.
2. **Track A Follow-Up — Restore `P3a_H11_v12` `xSpider` Safety (`83% → ≥92%`):** Test a slightly stronger abstention anchor / `τ` sweep on `P3a_H11_v12_19M_GRPO` and benchmark `MBR+NE` vs. `CompileVerified_Beam8` symmetrically on **both** `P3a_H11_v12` and `M4_UltraBERT_v12` (isolating model vs. decoder effects on `val_unseen_paraphrase` and Spider-Syn).
3. **Full-Suite Quantized ONNX Verification:** Extend `export_p3a_onnx.py` and `export_ultrabert_v12_onnx.py` to evaluate the full `1,034`-row Spider/Syn v1.2 sets (plus align the `cpu_p50_ms` / `cpu_4t_p50_ms` JSON key and replace estimated sizes in `four_suite_benchmark_results.json` with measured `20.96 MB` / `104.29 MB` totals).
4. **Permanent Guardrail:** Keep `data/synthetic_v2/test_sealed.jsonl` frozen and never train on Spider Dev, Spider-Syn, BIRD Dev, or Spider 2.0-Lite.
