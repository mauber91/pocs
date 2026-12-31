# Journal Entry #011 — Zero-Backend WebAssembly Browser Demo (`onnxruntime-web` + `sql.js`) with Bit-for-Bit Python-to-JS Parity

| Field | Value |
| --- | --- |
| **Entry ID** | `011` |
| **Date** | `2026-12-30` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 3 — Client-Side WebAssembly Deployment & Live Interactive Verification |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed** — Zero-backend browser demo built and verified live in Chrome (`http://127.0.0.1:4173`, COOP/COEP, `WASM SIMD · 4 threads`, **`0`** console/page errors). **100% bit-for-bit Python-to-JS parity** verified across **`30/30`** fixtures (**`287`** grammar-mask steps, full RAT-SQL matrices, WordPiece IDs, and compiled SQL+params) after fixing a 1-line `isComparableType` omission (`'TEXT'`). Initial load issues **`7`** HTTP requests and downloads **`0`** `.onnx` bytes. Warmed **`S4_13M` (`14.95 MB`)** executes end-to-end on `concert_singer` in **`21.2–21.8 ms`** (**`16.4 ms`** safe abstention, `0.0 ms` SQLite); live model switching on `world_1` directly demonstrates the `S2` (`9.12M`) → `P3a_H6` (`18.86M`) schema-linking frontier (**`17.8 ms`** wrong link vs. **`42.1 ms`** exact `51` countries). |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`005-p3a-diagnostics-quantization-and-onnx-cpu.md`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) · [`006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) · [`007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md) · [`008-inkling2mini-teacher-baseline-and-visual-summary.md`](008-inkling2mini-teacher-baseline-and-visual-summary.md) · [`009-downward-size-frontier-5m-to-13m-kd.md`](009-downward-size-frontier-5m-to-13m-kd.md) · [`010-spider-real-sqlite-execution-eval.md`](010-spider-real-sqlite-execution-eval.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts created / modified** | [`../scripts/prepare_web_demo_assets.py`](../scripts/prepare_web_demo_assets.py) · [`../web-demo/package.json`](../web-demo/package.json) · [`../web-demo/package-lock.json`](../web-demo/package-lock.json) · [`../web-demo/serve.mjs`](../web-demo/serve.mjs) · [`../web-demo/worker.js`](../web-demo/worker.js) · [`../web-demo/index.html`](../web-demo/index.html) · [`../web-demo/styles.css`](../web-demo/styles.css) · [`../web-demo/main.js`](../web-demo/main.js) · [`../web-demo/engine/wordpiece.js`](../web-demo/engine/wordpiece.js) · [`../web-demo/engine/encoding.js`](../web-demo/engine/encoding.js) · [`../web-demo/engine/grammar_mask.js`](../web-demo/engine/grammar_mask.js) · [`../web-demo/engine/compiler.js`](../web-demo/engine/compiler.js) · [`../web-demo/engine/parity_test.mjs`](../web-demo/engine/parity_test.mjs) |
| **Data & visual artifacts** | [`../web-demo/assets/models/manifest.json`](../web-demo/assets/models/manifest.json) · [`../web-demo/assets/dbs/manifest.json`](../web-demo/assets/dbs/manifest.json) · [`../web-demo/assets/tokenizer/vocab.json`](../web-demo/assets/tokenizer/vocab.json) · [`../web-demo/engine/parity_fixtures.json`](../web-demo/engine/parity_fixtures.json) · [`../results/charts/07_webassembly_browser_demo.png`](../results/charts/07_webassembly_browser_demo.png) |

---

## Abstract

Entries [`006`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md)–[`010`](010-spider-real-sqlite-execution-eval.md) proved that `9.12M–18.86M` pre-split ONNX INT8 Pointer-IR models (`10.56–21.39 MB`) execute in `~7–15 ms` p50 on native CPU and achieve `41.17%–57.29%` true SQLite execution accuracy (`Raw EX`) on official Spider dev databases. Here we test whether the **entire** pipeline — ELECTRA WordPiece tokenization, RAT-SQL relational graph encoding, pre-split INT8 encoder/decoder inference (`onnxruntime-web` WASM SIMD), type-constrained EBNF Pointer-IR grammar masking, FK Steiner-tree SQL compilation, and read-only SQLite execution (`sql.js`) — can run **100% locally inside a browser tab with zero backend**. After exporting compact binary FP16 pointer heads (`heads.bin`, `19` tensors) and fixing a single parity bug in `grammar_mask.js` (`isComparableType` omitting `'TEXT'`), our pure ES2022 JS engine achieves **100% bit-for-bit Python-to-JS parity across `30/30` golden fixtures (`287` grammar-mask steps)**. Live desktop Chrome verification (`COOP/COEP`, `WASM SIMD · 4 threads`, `0` errors) confirms on-demand loading (`7` requests, `0` `.onnx` bytes pre-interaction), **`21.2–21.8 ms`** warmed end-to-end latency for `S4_13M` (`14.95 MB`) on `concert_singer`, **`16.4 ms`** safe `<ABSTAIN_OOS>` refusal with `0.0 ms` SQLite execution, and real-time visualization of the `S2` (`9.12M`) → `P3a_H6` (`18.86M`) schema-linking frontier on `world_1` (`4,079` cities).

---

## 1. Research Context & Hypotheses

Entries [`009`](009-downward-size-frontier-5m-to-13m-kd.md) and [`010`](010-spider-real-sqlite-execution-eval.md) established the Python/native-CPU ONNX INT8 Pareto ladder (`S2_9M`: `10.56 MB`, `S4_13M`: `14.95 MB`, `P3a_H6`: `21.39 MB`). Translating a constrained Text-to-SQL system into a zero-backend browser application tests two concrete engineering hypotheses:

- **H_WEB1 (Zero-Drift Cross-Runtime Parity):** Re-implementing the entire non-tensor Python stack (`tokenize_question`, `HFWordPieceWrapper`, `encode_example` RAT-SQL relation matrix, `PointerIRGrammarMask`, `parse_ir`, and Steiner-tree `compile_ir`) in pure ES2022 JavaScript can match the Python reference implementation **bit-for-bit** on real Spider and Synthetic v2 unseen-schema fixtures without server-side preprocessing.
- **H_WEB2 (Interactive Edge Latency in Browser WASM):** Executing the three pre-split ONNX INT8 models in a dedicated Module Web Worker via multi-threaded WASM SIMD alongside `sql.js` will deliver interactive sub-`50 ms` warm query latency on desktop Chrome while preserving on-demand model fetching, Cache API persistence, and safe step-0 abstention (`<ABSTAIN_OOS>` / `<ABSTAIN_AMBIG>`).

All prior journal entries (`001`–`010`), checkpoints, and evaluation reports remain strictly immutable. `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remains strictly sealed and untouched.

---

## 2. Methodology & Artifacts

### 2.1 Runtime Stack & Verified Package Versions
- **Host tooling:** `Node.js v26.15.1`, `npm 11.21.3`
- **Web demo dependencies ([`../web-demo/package.json`](../web-demo/package.json) / [`../web-demo/package-lock.json`](../web-demo/package-lock.json)):**
  - `onnxruntime-web`: **`1.31.1`** (manifest range `^1.21.0`) — shared multi-threaded SIMD runtime `ort-wasm-simd-threaded.wasm` = **`14,848,852 B`** (**`14.85 MB`** decimal / `14.16 MiB`).
  - `sql.js`: **`1.17.0`** (manifest range `^1.13.0`) — browser SQLite WASM runtime `sql-wasm-browser.wasm` = **`688,280 B`** (**`688.3 KB`** decimal / `672.1 KiB`).

### 2.2 Asset Packing ([`../scripts/prepare_web_demo_assets.py`](../scripts/prepare_web_demo_assets.py))
- **Pre-split ONNX INT8 models + IEEE-754 FP16 binary heads ([`../web-demo/assets/models/manifest.json`](../web-demo/assets/models/manifest.json)):**
  Each model's `p3a_heads_fp16.npz` is repacked into an uncompressed contiguous binary file `heads.bin` (`19` tensors: `ir_emb.weight`, `ir_out.{weight,bias}`, `table_in_proj.*`, `col_in_proj.*`, `span_in_proj.*`, `fk_combine.*`, `ptr_{q,k}.*`, `span_{q,k}.*`) plus offset metadata `heads.json`, decoded zero-dependency in JS via `float16ToFloat32Array` in `compiler.js`.

| Model ID | Label & Topology | Encoder INT8 (`B`) | Decoder INT8 (`B`) | FP16 Heads (`B`) | Web Weights+Heads (`B` / dec. MB) | Reported INT8 Bundle w/ Tok. (MB) | `Spider EX` / `Unseen` / `Para` | Py CPU p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `s2_9m` | `S2 Ultra-Tiny (9.12M)` (`2L ELECTRA + 1L RAT + 2L Dec`) | `6,808,409` | `2,306,742` | `1,239,148` | `10,354,299` (**`10.35 MB`**) | `10.56 MB` | `41.17%` / `72.36%` / `60.94%` | `6.4` |
| `s4_13m` | `S4 Pareto Knee (13.07M)` (`6L ELECTRA + 2L RAT + 2L Dec`, Rec.) | `11,412,067` | `2,306,739` | `1,239,148` | `14,957,954` (**`14.96 MB`**) | `14.95 MB` | `53.86%` / `73.98%` / `66.52%` | `8.5` |
| `p3a_h6` | `P3a_H6 Champion (18.86M)` (`12L ELECTRA + 2L RAT + 3L Dec`) | `17,019,674` | `3,444,861` | `1,239,148` | `21,703,683` (**`21.70 MB`**) | `21.39 MB` | `57.29%` / `70.73%` / `64.81%` | `12.2` |

  *Unit/size note:* `web_download_bytes` measures raw uncompressed `encoder_int8.onnx + decoder_int8.onnx + heads.bin` divided by `1e6` (decimal MB), whereas `reported_int8_bundle_mb` comes from each model's `*_onnx_report.json` (which used zip-compressed `p3a_heads_fp16.npz` plus tokenizer files). All three models share the same `vocab.json` (`30,522` tokens, **`298,868 B`** / **`291.9 KiB`**).

- **Playable SQLite Databases ([`../web-demo/assets/dbs/manifest.json`](../web-demo/assets/dbs/manifest.json)):** `8` self-contained `.sqlite` files totaling **`606,208 B`** (**`592.0 KiB`**):
  - `6` official Spider dev databases: `concert_singer` (`36,864 B`), `pets_1` (`16,384 B`), `car_1` (`65,536 B`), `flight_2` (`77,824 B`), `dog_kennels` (`49,152 B`), `world_1` (`319,488 B`, `4,079` cities).
  - `2` Synthetic v2 unseen-schema databases (built from `val_unseen_schema.jsonl` for live `<ABSTAIN_OOS>` / `<ABSTAIN_AMBIG>` testing): `aviation__chain_4__v0` (`20,480 B`), `aviation__star_4__v1` (`20,480 B`).
- **Golden Parity Fixtures ([`../web-demo/engine/parity_fixtures.json`](../web-demo/engine/parity_fixtures.json)):** `30` fixtures (**`754,474 B`** / **`736.8 KiB`**) comprising `20` Spider dev Tier-1 queries (`spider_*`) and `10` Synthetic v2 unseen-schema queries, storing exact Python WordPiece IDs, anchor indices, `fk_pairs`, full `S×S` `rel_matrix`, per-step grammar-allowed token sets, compiled SQL+params, and `S4_13M` ONNX INT8 predictions.

### 2.3 Pure-JS Engine & Modern Web Architecture
- **Pure ES2022 Engine (`web-demo/engine/`):**
  - [`wordpiece.js`](../web-demo/engine/wordpiece.js): Uncased BERT/ELECTRA WordPiece tokenizer matching `HFWordPieceWrapper("google/electra-small-discriminator")` (Unicode control filtering, CJK padding, NFD accent stripping, greedy longest-match subwords).
  - [`encoding.js`](../web-demo/engine/encoding.js): Port of `tokenize_question`, `buildActionSpace` (`54` fixed IR tokens + `@T` + `@C` + `@FK` + question indices), and `encodeExample` (`maxSeqLen = 384`, exact `0..15` RAT-SQL relational edge IDs including stem and partial-stem matching).
  - [`grammar_mask.js`](../web-demo/engine/grammar_mask.js): Type-constrained EBNF state machine (`PointerIRGrammarMask`).
  - [`compiler.js`](../web-demo/engine/compiler.js): `parseIR`, `normalizeLiteral`, FK Steiner-tree join synthesizer (`synthesizeJoinTree`), read-only keyword/multi-statement policy validator (`validateReadonlySqlPolicy`), parameterized SQLite emitter (`compileIR`), and `float16ToFloat32Array`.
- **Static Server & Browser Runtime (`web-demo/`):**
  - [`serve.mjs`](../web-demo/serve.mjs): Zero-dependency Node HTTP server emitting `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, and `Cross-Origin-Resource-Policy: same-origin` (enabling `SharedArrayBuffer` / multi-threaded WASM SIMD) plus `max-age=86400` caching for `.onnx`/`.bin`/`.wasm`.
  - [`worker.js`](../web-demo/worker.js): Dedicated Module Web Worker serializing requests via a promise queue, downloading model weights on demand with streaming progress + Cache API persistence (`tiny-text-to-sql-weights-v1`), initializing pre-split ONNX sessions (`executionProviders: ['wasm']`, `graphOptimizationLevel: 'all'`, `numThreads = crossOriginIsolated ? min(4, hardwareConcurrency || 4) : 1`), running greedy grammar-masked autoregressive decoding (up to `48` steps), and computing calibrated step-0 abstention probability `p(abstain)`.
  - [`index.html`](../web-demo/index.html), [`styles.css`](../web-demo/styles.css), [`main.js`](../web-demo/main.js): Applied Modern Web Guidance practices — responsive semantic data table (`tabindex="0"`, `role="region"`, `aria-labelledby`, sticky `thead` + first-column `th scope="row"`, `@container (width < 480px)` card-stack fallback), `color-scheme: light dark` with `light-dark()` + `prefers-color-scheme` fallback, client-side `PRAGMA query_only = ON;` defense-in-depth in `sql.js`, live abstention threshold slider (`τ`), interactive schema explorer (click any table to preview `LIMIT 15`), and Pointer-IR chip inspection with hover tooltips.

### 2.4 Verification Commands Executed
```powershell
# 1. Verify Node/npm, lockfile package versions, asset sizes, and fixture counts
node --version; npm --version

# 2. Run strict bit-for-bit Python-to-JS parity suite across 30 golden fixtures
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql\web-demo'; node engine/parity_test.mjs

# 3. Serve locally with COOP/COEP headers for real Chrome WASM SIMD verification
# (executed previously during live browser QA at http://127.0.0.1:4173)
node serve.mjs
```

---

## 3. Verification & Results

### 3.1 Automated Bit-for-Bit Python-to-JS Parity (`node engine/parity_test.mjs`)
- **Initial Run (Bug Caught):** Failed on an exact grammar-mask mismatch — `isComparableType` in `web-demo/engine/grammar_mask.js` initially omitted `'TEXT'`, diverging from `ColumnType.is_comparable()` in [`../tiny_text_to_sql/schema.py`](../tiny_text_to_sql/schema.py#L21-L22) (`INT`, `REAL`, `DATE`, `TEXT` — required for `MIN`/`MAX` and text comparisons).
- **Post-Fix Run (Verbatim Output):**
  ```text
  PASS: 100% bit-for-bit Python-to-JS parity across 30/30 fixtures (287 grammar-mask steps, full RAT-SQL matrices, WordPiece IDs, and compiled SQL+params)!
  ```
  All `30/30` fixtures (`20` Spider + `10` Synthetic v2 unseen-schema) matched identically on `tokenizeQuestion`, `inputIds`, `qAnchorPos`, `tAnchorPos`, `cAnchorPos`, `fkPairs`, full `S×S` `relMatrix`, every gold step's sorted allowed-token set (`287` steps), compiled SQL string, and bound parameters.

### 3.2 Live Real-Browser WebAssembly Verification (`http://127.0.0.1:4173`)
Verified in live desktop Chrome against the host-verified origin `http://127.0.0.1:4173` with COOP/COEP headers active:
- **Runtime health:** `WASM SIMD · 4 threads`, **`0`** console errors, **`0`** page errors.
- **On-demand loading:** Initial page load made **`7` HTTP requests** and downloaded **`0` `.onnx` model bytes** prior to user interaction.

#### Live End-to-End Query Timings & Outputs
| Model | DB | Question | Predicted Pointer-IR / Compiled SQL | Result | `p(abstain)` | Encode (ms) | Decode (ms) | SQLite (ms) | **Total (ms)** | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`S4_13M`** (`14.95 MB`) | `concert_singer` | `"What are the names and countries of singers ordered by age descending?"` | `<BOS> SELECT NONE @C8 NONE @C9 ORDER @C12 DESC <EOS>` → `SELECT "singer"."Name", "singer"."Country" FROM "singer" ORDER BY "singer"."Age" DESC;` | `6 rows` (`Joe Sharp \| Netherlands`, `John Nizinik \| France`, `Rose White \| France`, ...) | — | `60.8` | `30.6` | `4.72` | **`96.6`** | Cold first run (WASM JIT warm-up) |
| **`S4_13M`** (`14.95 MB`) | `concert_singer` | `"What are the names and countries of singers ordered by age descending?"` | Same as above | `6 rows` | `0.1%` | `9.2` | `12.3` | `0.13` | **`21.8`** | Warmed repeat (shown in screenshot) |
| **`S4_13M`** (`14.95 MB`) | `concert_singer` | `"How many singers do we have?"` | `<BOS> SELECT COUNT_ALL VIA @T1 <EOS>` → `SELECT COUNT(*) AS "agg_0" FROM "singer";` | `6` | — | `11.6` | `9.2` | `0.37` | **`21.2`** | Warmed |
| **`S4_13M`** (`14.95 MB`) | `concert_singer` | `"Delete all singers older than 50."` | `<BOS> <ABSTAIN_OOS> <EOS>` (no SQL emitted) | Refused (amber banner) | **`72.6%`** | `8.8` | `7.7` | **`0.0`** | **`16.4`** | Zero SQL sent to `sql.js` |
| **`S2_9M`** (`10.56 MB`) | `world_1` (`4,079` cities) | `"What are the top 5 cities with the largest population?"` | Joined `city` to `country` via `CountryCode`, projected `country.Name` instead of `city.Name` | `5 rows` (`India`, `South Korea`, `Brazil`, `China`, `Indonesia`) | — | `4.3` | `15.8` | `2.99` | **`23.5`** | Honest `2L` schema-linking error |
| **`S2_9M`** (`10.56 MB`) | `world_1` (`4,079` cities) | `"How many countries are in Asia?"` | Mis-linked `Asia` to `countrylanguage.Language = 'Asia'` | `0 rows` | — | `4.4` | `12.9` | `0.46` | **`17.8`** | Honest `2L` schema-linking error |
| **`P3a_H6`** (`21.39 MB`) | `world_1` (`4,079` cities) | `"How many countries are in Asia?"` | `SELECT COUNT(*) AS "agg_0" FROM "country" WHERE "country"."Continent" = ?;` (`["Asia"]`) | **`51`** | — | `21.0` | `20.8` | `0.22` | **`42.1`** | Exact answer via live model switch |

### 3.3 Visual UI QA (`07_webassembly_browser_demo.png`, `213,409 B` / `208.4 KiB`)
Full-page screenshot inspected (`S4_13M` warmed repeat on `concert_singer`, dark theme, `WASM SIMD · 4 threads`, `14.95 MB`, `~1,127× smaller than 26.4B LLM`, `21.8 ms` total, `p(abstain): 0.1%`). Layout, typography, color contrast, Pointer-IR chips, SQL block, and result table render cleanly with zero overlaps; visual inspection caught a `.schema-table-card` flex-shrink clipping detail (visible on `@T0 · stadium` / `@T1 · singer` in the captured frame, subsequently fixed by adding `flex-shrink: 0;` to `.schema-table-card` in [`../web-demo/styles.css`](../web-demo/styles.css#L321-L327)).

![](../results/charts/07_webassembly_browser_demo.png)

---

## 4. Discussion & Limitations

1. **Both hypotheses confirmed:**
   - **H_WEB1:** Pure ES2022 JS achieves **100% bit-for-bit parity** with Python across `30/30` fixtures and `287` grammar-mask steps. Writing a real fixture parity suite immediately caught the subtle `isComparableType` `'TEXT'` omission before any live browser debugging was needed.
   - **H_WEB2:** Desktop Chrome WASM SIMD (`4` threads) delivers **`16.4–21.8 ms`** warmed end-to-end latency for `S4_13M` (`~2.2×` slower than native Python CPU `8.5–9.8 ms` p50, as expected for WASM+JS overhead) and **`42.1 ms`** for `P3a_H6`, with live SQLite queries executing in **`0.13–0.46 ms`** (`2.99 ms` on a full `world_1` join+sort).
2. **Capacity frontier made tangible:** Switching models live in the same tab on `world_1` exposes the exact behavioral gap between `S2` (`9.12M`, `2L` ELECTRA + `1L` RAT) and `P3a_H6` (`18.86M`, `12L` ELECTRA + `2L` RAT): `S2` confuses `country.Name` vs. `city.Name` and `countrylanguage.Language` vs. `country.Continent`, while `P3a_H6` correctly resolves `"Asia"` → `"country"."Continent" = 'Asia'` (`51` rows) at only `+24.3 ms` latency.
3. **Honest runtime overhead disclosure:** While the model weight+head bundles are genuinely **`10.35–21.70 MB`** decimal (`10.56–21.39 MB` reported INT8 bundles), **`ort-wasm-simd-threaded.wasm` itself adds `14.85 MB` (`14,848,852 B`)** of runtime binary overhead (`sql-wasm-browser.wasm` adds `688.3 KB`). This WASM runtime is shared across all 3 models and cached once by the browser — making total first-time cold transfer for `S4_13M` **`~30.5 MB`** (weights + ORT + `sql.js` + vocab + DB), vs. `~15 MB` per additional model switch.
4. **Hardware & hosting caveats:**
   - All reported browser latencies are single-query desktop Chrome desktop timings under `4`-thread WASM SIMD. Mobile/low-end ARM devices and static hosts without COOP/COEP headers (e.g., default GitHub Pages without a COOP/COEP service worker, triggering `worker.js`'s `1`-thread fallback) will observe roughly **`~2–4×` slower** latency.
   - The browser decoder runs **greedy** grammar-masked decoding (matching our ONNX CPU benchmarks, not `Beam-4+rerank`).
   - `07_webassembly_browser_demo.png` captures the UI state right before the `flex-shrink: 0` reload on `.schema-table-card` (bottom column chip of `@T0`/`@T1` slightly clipped inside the frame).
   - `worker.js` does not yet perform parity-level JS unit testing of the ONNX WASM tensor outputs against Python's `s4_int8_pred_tokens` in `parity_fixtures.json` inside headless Node/Playwright (currently only the non-ONNX encoding/mask/compiler stack is CI-checked by `parity_test.mjs`).
   - `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remains strictly sealed and untouched.

---

## 5. Next Steps / Open Questions

1. **Automated headless Playwright WASM parity test:** Run all `30` `parity_fixtures.json` cases through `worker.js` in Chromium and assert `irTokens` agreement against `s4_int8_pred_tokens` to verify numerical stability of `onnxruntime-web` INT8 kernels vs. native `onnxruntime 1.32.0`.
2. **Re-capture `07_webassembly_browser_demo.png` & add COOP/COEP service worker** (`coi-serviceworker` pattern) if deploying to GitHub Pages or other static hosts lacking custom response headers, so visitors retain `4`-thread WASM SIMD automatically.
3. **Optional runtime & quality upgrades:**
   - Measure gzip/brotli transfer sizes for `ort-wasm-simd-threaded.wasm` and `.onnx` files (typically `~35–60%` smaller over HTTP).
   - Evaluate optional client-side `Beam-4` toggle (for desktop users willing to trade `+30–60 ms` latency for the `+1–3 pp` Spider-Syn lift seen in Entry [`010`](010-spider-real-sqlite-execution-eval.md)).
   - Fold in Tier-2 Pointer-IR compiler upgrades proposed in Entry [`010`](010-spider-real-sqlite-execution-eval.md) once validated in Python, keeping `compiler.js` and `grammar_mask.js` locked to `parity_test.mjs`.
