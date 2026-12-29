# Journal Entry #001 — Project Charter, Falsifiable Hypotheses, and Experimental Protocol

| Field | Value |
| --- | --- |
| **Entry ID** | `001` |
| **Date / Time** | `2026-12-29` (chronicled `2026-12-29T21:02:26Z`) |
| **Project** | `wsp-small-model-eval` |
| **Version / Phase** | v1 / Phase 0 Pre-Kickoff (Research Charter & Protocol Design) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Proposed / Charter Locked** — research brief and experimental protocol authored; no models trained and no experiments executed yet |
| **Git Base Commit** | `66d9d9f` (uncommitted working-tree additions/edits documented below) |
| **Relevant specs & rules** | [`../../AGENTS.md`](../../AGENTS.md) · [`../README.md`](../README.md) · [`../EXPERIMENTS.md`](../EXPERIMENTS.md) · [`../../README.md`](../../README.md) |
| **Preserved sibling proposal** | [`../../weight-space-mapping/README.md`](../../weight-space-mapping/README.md) · [`../../weight-space-mapping/EXPERIMENTS.md`](../../weight-space-mapping/EXPERIMENTS.md) (unmodified) |

---

## Abstract

Following a critical scope review of [`weight-space-mapping`](../../weight-space-mapping/README.md), we identified that the practical question of how Weight-Space Programming (WSP) performs relative to standard small-model adaptation methods had drifted into a mechanistic interpretability and causal activation-localization study. To preserve full intellectual history without altering or deleting the existing `weight-space-mapping` proposal, we created a separate, independent project directory (`wsp-small-model-eval/`) dedicated to an empirical capability and cost-benefit benchmark of WSP against LoRA, SFT, in-context prompting, and closed-form analytic weight edits. This entry documents the newly authored project charter ([`../README.md`](../README.md)), four falsifiable hypotheses (`H1`–`H4`), and the four-phase experimental protocol ([`../EXPERIMENTS.md`](../EXPERIMENTS.md)), alongside the repository index update in [`../../README.md`](../../README.md); no code has been implemented, no models have been trained, and no empirical metrics exist yet.

---

## 1. Research Context & Hypotheses

### 1.1 Scope Split & Intellectual Lineage
This entry initiates the auditable scientific log for `wsp-small-model-eval` under [`../../AGENTS.md`](../../AGENTS.md).

- **Preserved earlier proposal ([`weight-space-mapping`](../../weight-space-mapping/README.md)):** The earlier proposal asks whether causal localization (activation differences, ablation, causal patching) predicts useful weight-edit sites and supports an interpretable map of model computations. That proposal and its experimental plan ([`../../weight-space-mapping/EXPERIMENTS.md`](../../weight-space-mapping/EXPERIMENTS.md)) were intentionally left **completely untouched** so the causal-localization research track remains independent and auditable.
- **New practical evaluation track (`wsp-small-model-eval`):** Re-centers on the engineering decision question: for small neural networks (toy transformers through ~0.5B–3B open-weight LLMs), what can WSP (`W' = p(W, I)`) reliably achieve, where does it break down, and how do its end-to-end trade-offs (target accuracy, retention, data/rule efficiency, authoring failure rate, footprint, inference cost, and cross-checkpoint reuse) compare against LoRA, SFT, prompting, and closed-form analytic edits? Internal inspection is treated strictly as an optional tool inside a weight program rather than a research objective.
- **Downstream relevance:** Findings are intended to inform downstream adaptation choices in [`browser-model-personalization`](../../browser-model-personalization/README.md) and [`composable-small-models`](../../composable-small-models/README.md).

### 1.2 Research Questions
**Primary (Milestone 1):**
1. **Capability boundary (I/O repair vs. internal circuits):** Does WSP reliably succeed only on input/output representation alignment, or also on novel compositional operators requiring internal attention/MLP circuit edits?
2. **Fair trade-offs vs. LoRA, SFT, and prompting:** Under both *matched raw examples* and *matched rule information* (including rule-generated synthetic pairs for LoRA/SFT and rule-in-prompt), where does WSP genuinely beat baselines and where does it lose?
3. **Analytic middle ground:** How much of WSP's accuracy and retention advantage is already captured by closed-form, retention-protected analytic updates (e.g., ridge or null-space projected edits) without custom or LLM-synthesized scripts?
4. **Practical engineering cost & cross-seed reuse:** Accounting for authoring effort, validation check budgets, failed/crashing candidate scripts, wall-clock time, and retention gates, when does rerunning `p(W, I)` across independently trained checkpoints pay off over retraining LoRA/SFT?

**Follow-up (Milestone 2, contingent on Milestone 1):**
5. **Small open-weight LLM transfer:** Which Milestone 1 findings survive on a 0.5B–3B pretrained LLM (Qwen or Gemma family) evaluated on a narrow verifiable behavioral/formatting rule plus a broad retention suite?
6. **Sequential updates (stretch):** Do two consecutive WSP edits (`E1 → E2` and `E2 → E1`) compose with less interference than sequential LoRA or null-space edits?

### 1.3 Falsifiable Hypotheses (Untested)

| ID | Hypothesis | Falsification Criterion | Status |
| --- | --- | --- | --- |
| **H1** | **I/O vs. circuit boundary:** On a controlled synthetic grammar, WSP achieves ≥ 95% exact match with ≤ 1.0% retention drop on an I/O recombination task (Task 1A), but has materially lower success rate, higher authoring/check budgets, or worse retention on an internal-circuit operator task (Task 1B) unsolvable via embedding/unembedding edits alone. | Falsified if WSP solves Task 1B at ≥ 90% accuracy with ≤ 1.0% retention drop under comparable edit and check budgets. | Untested |
| **H2** | **Information-budget parity:** Given an explicit task rule, WSP outperforms LoRA/SFT trained only on sparse raw examples (≤ 16 pairs), *but* once LoRA/SFT trains on synthetic pairs generated from the same rule (or the rule is placed in-context), the accuracy gap narrows to ≤ 3 percentage points while LoRA/SFT exhibits lower implementation failure rate. | Falsified if WSP retains a > 5 point accuracy advantage or materially better retention under matched rule information. | Untested |
| **H3** | **Analytic sufficiency on narrow shifts:** On forward-observable linear/head or representation-shift repairs, a closed-form retention-protected analytic edit achieves ≥ 85% of WSP's net target gain with ≤ 1.0% retention drop and zero script-synthesis failures. | Falsified if programmatic multi-layer WSP beats the best analytic baseline by > 10 points at equal retention. | Untested |
| **H4** | **Reusable program advantage:** Rerunning a validated weight program `p(W, I)` on independently trained compatible checkpoints (≥ 3 seeds) recovers ≥ 80% of source-checkpoint target gain while passing the retention gate, whereas copying the static delta `ΔW` recovers < 20%. | Falsified if cross-seed recomputation drops below 50% gain recovery on non-embedding edits or fails retention gates on ≥ 1/3 seeds. | Untested |

---

## 2. Methodology & Artifacts

### 2.1 Files Created & Modified

| Path | Action | Role | Verified Size (on disk) |
| --- | --- | --- | ---: |
| [`../README.md`](../README.md) | Created | Project charter, motivation, primary/follow-up research questions, falsifiable hypotheses `H1`–`H4`, scope, relationship to sibling projects, starting references | `70` lines (`8,993` bytes) |
| [`../EXPERIMENTS.md`](../EXPERIMENTS.md) | Created | Predeclared evaluation controls, Phase 0–3 protocol (Task 1A vs. Task 1B, 10-method comparison matrix, cross-seed portability, Track 2 0.5B–3B pilot, decision scorecard & gates, Phase 0 open decisions) | `99` lines (`9,419` bytes) |
| [`../../README.md`](../../README.md) | Modified (`+1` line) | Added `wsp-small-model-eval` row to the repository project index table | `32` lines (`4,178` bytes) |
| [`../../weight-space-mapping/`](../../weight-space-mapping/) | **Untouched** | Verified unmodified via `git status --short weight-space-mapping/` | No diff |

*(Note: line counts above reflect `wc -l` newline counts; editor views with trailing-line indexing report 71, 100, and 33 lines respectively.)*

### 2.2 Experimental Protocol Architecture (Proposed — Not Yet Implemented)

1. **Predeclared evaluation controls ([`../EXPERIMENTS.md`](../EXPERIMENTS.md)):**
   - **Disjoint splits:** `experience` (visible to adaptation methods), `selection` (validation/early stopping/WSP candidate gating), and `final_test` (sealed, evaluated once per finalized method).
   - **Predeclared retention gates:**
     - Track 1 (toy synthetic grammar): positive target improvement and old-grammar exact-match drop **≤ 1.0 percentage point**.
     - Track 2 (0.5B–3B pretrained LLM): general-capability/unrelated-task retention drop **≤ 1.5 percentage points**.
   - **Information-budget parity:** Explicit separation of raw-example budgets (`4, 8, 16, 64` labeled pairs) from explicit rule budgets; whenever WSP receives an explicit rule, LoRA and SFT are evaluated in both **raw-only** and **rule-matched synthetic** regimes (plus rule-in-context prompting).
   - **Matched check & compute accounting:** Every WSP candidate script—including crashing or invalid scripts—consumes one validation check against a fixed check cap matching LoRA/SFT selection cadence. Logged metrics include wall-clock time, candidate crash/failure rate, edited parameter count, relative Frobenius delta norm, storage bytes, and inference latency/context overhead.

2. **Phased execution plan:**
   - **Phase 0 (Harness & reproduction choice):** Optional fast audit (`0A`) of WeightCode's released SCAN checkpoint/program (`Gen-Verse/WeightCode`, `Boom5426/WeightCode`) vs. primary controlled benchmark (`0B`): standalone PyTorch transformer (~1M–5M parameters, ≥ 3 independent random seeds) on a deterministic SCAN-style grammar.
   - **Phase 1 (Track 1 — Synthetic I/O vs. Internal Circuit):** Evaluates 10 conditions on the same 3-seed checkpoints across **Task 1A** (SCAN `jump`-style I/O recombination) and **Task 1B** (novel compositional operator such as `thrice` or `reverse`, pre-verified to be unsolvable via embedding/unembedding-only updates): Base, Sham matched-norm edit, In-context prompting, LoRA (raw: `r ∈ {1, 4, 8}`), LoRA (rule-matched synthetic), SFT (raw + rule-matched with retention/KL or replay guard), Closed-form analytic edit (retention-protected ridge / null-space projected), Manual WSP, LLM-synthesized sandboxed WSP, and Static copied delta (`ΔW`). Concludes with a cross-seed portability test rerunning seed-1 programs on seeds 2 and 3 without source edits or `final_test` access.
   - **Phase 2 (Track 2 — 0.5B–3B Open-Weight LLM Pilot):** Gated on clean Phase 1 results; targets one pinned Qwen or Gemma 0.5B–3B model on a narrow, objectively verifiable formatting/grammar/domain rule (< 40% baseline pass rate) plus adjacent and general retention suites, with an optional Phase 2B sequential-edit stretch (`E1 → E2` vs. `E2 → E1`).
   - **Phase 3 (Decision Scorecard & Synthesis):** Aggregates Effectiveness, Safety/Retention, Efficiency & Cost (including script failure rate), Footprint, and Lifecycle into a practical decision matrix. Explicitly treats a clean negative result for WSP as a full experimental success.

### 2.3 Hardware, Software, Datasets, and Seeds
- **Planned execution hardware:** Local RTX 4090 (24 GB VRAM) and/or DGX Spark (per [`../README.md`](../README.md)).
- **Software stack, models, datasets, and random seeds:** **None instantiated or executed yet.** Exact Python/PyTorch/CUDA versions, pinned Hugging Face model/dataset SHAs, synthetic grammar generator code, and random seeds will be recorded upon Phase 0 implementation.

---

## 3. Verification & Results

Because this milestone consists exclusively of research chartering and experimental protocol authoring, verification focused on repository integrity, exact file creation, diff inspection, and confirming zero unintended modifications to `weight-space-mapping/`.

### 3.1 Exact Verification Commands & Raw Outputs

1. **Timestamp, working-tree status, directory listing, and line counts:**
   ```bash
   date -u +"%Y-%m-%dT%H:%M:%SZ" && git status --short && ls -la wsp-small-model-eval/ && wc -l wsp-small-model-eval/README.md wsp-small-model-eval/EXPERIMENTS.md README.md
   ```
   Observed output:
   ```text
   2026-12-29T21:02:26Z
    M README.md
   ?? wsp-small-model-eval/
   total 32
   drwxr-xr-x 2 antigravity antigravity 4096 Dec 29 21:01 .
   drwxr-xr-x 9 antigravity antigravity 4096 Dec 29 21:01 ..
   -rw-r--r-- 1 antigravity antigravity 9419 Dec 29 21:01 EXPERIMENTS.md
   -rw-r--r-- 1 antigravity antigravity 8993 Dec 29 21:01 README.md
      70 wsp-small-model-eval/README.md
      99 wsp-small-model-eval/EXPERIMENTS.md
      32 README.md
     201 total
   ```

2. **Git base commit, root `README.md` diff, and `weight-space-mapping/` immutability check:**
   ```bash
   git rev-parse --short HEAD && git diff --stat README.md && git diff README.md && git status --short weight-space-mapping/
   ```
   Observed output:
   ```text
   66d9d9f
    README.md | 1 +
    1 file changed, 1 insertion(+)
   diff --git a/README.md b/README.md
   index 919abd5..8854cc5 100644
   --- a/README.md
   +++ b/README.md
   @@ -8,6 +8,7 @@ These are research plans, not completed experiments or performance claims. The i
    | --- | --- | --- |
    | [Engram-style conditional memory](engram-memory/README.md) · [Experiments](engram-memory/EXPERIMENTS.md) | When is learned n-gram memory more useful than additional model computation? | Small backbones, preferably under 5B; hard initial backbone ceiling under 10B |
    | [Weight-space mapping and programming](weight-space-mapping/README.md) · [Experiments](weight-space-mapping/EXPERIMENTS.md) | Can causal localization support precise, reusable and verifiable weight interventions? | Toy transformers first, then small open-weight models |
   +| [Evaluating WSP for small models](wsp-small-model-eval/README.md) · [Experiments](wsp-small-model-eval/EXPERIMENTS.md) | What can Weight-Space Programming reliably do on small models, and how does it compare to LoRA, SFT, prompting, and analytic edits? | Synthetic I/O-vs-circuit grammar first (≥ 3 seeds), then 0.5B–3B open-weight LLM pilot |
    | [Personalized browser-based models](browser-model-personalization/README.md) · [Experiments](browser-model-personalization/EXPERIMENTS.md) | What is the cheapest adaptation mechanism that learns feature-specific user behavior and generalizes? | Micro-networks and sub-1B feature-scoped models, consumer laptops |
    | [Tiny text-to-SQL](tiny-text-to-sql/README.md) · [Experiments](tiny-text-to-sql/EXPERIMENTS.md) | How small can a schema-conditioned English-to-SQL model be while meeting a specified correctness target? | 5M–300M size ladder; begin around 30–60M |
   ```
   - `git status --short weight-space-mapping/` returned empty output (exit code `0`), confirming `weight-space-mapping/` is completely unmodified.

### 3.2 Experimental Metrics
- **None.** No training runs, weight edits, baseline evaluations, or benchmark scripts were executed in this milestone.

---

## 4. Discussion & Limitations

### 4.1 Rejected Alternatives & Design Rationale
- **In-place rewrite of `weight-space-mapping/` (rejected):** Overwriting `weight-space-mapping/` would have conflated two distinct research questions (causal localization fidelity vs. practical WSP engineering trade-offs) and obscured prior hypotheses in violation of [`../../AGENTS.md`](../../AGENTS.md) immutability norms. Creating `wsp-small-model-eval/` preserves both tracks cleanly.
- **Naive few-shot LoRA/SFT vs. rule-given WSP comparison (rejected):** Comparing a WSP program supplied with a symbolic task rule against LoRA/SFT trained on 4–16 raw examples conflates *algorithmic mechanism* with *information budget*. Requiring both raw-only and rule-matched synthetic regimes for LoRA/SFT isolates the true value of weight-space programming.
- **Embedding-only synthetic tasks alone (rejected):** Evaluating WSP only on SCAN `jump`-style I/O recombination risks overstating WSP's generality. Pairing Task 1A with Task 1B—plus an explicit embedding-only upper-bound falsification check (< 20% exact match without internal weight edits)—guards against mistaking I/O alignment for internal circuit installation.

### 4.2 Threats to Validity & Known Gaps
1. **Unverified external citations & paper numbers:** Starting references in [`../README.md`](../README.md) (including WeightCode `arXiv:2611.25476`, FWSP `arXiv:2611.34612`, WeightLoop `arXiv:2611.07319`, and reported SCAN 257-weight figures) have not yet been downloaded, verified for exact arXiv metadata/revisions, or reproduced locally. They must be treated as unverified literature pointers until audited in Phase 0.
2. **Authoring-skill confound for manual vs. LLM WSP:** Manual WSP depends on human researcher familiarity with the specific transformer implementation, while LLM-synthesized WSP depends heavily on the authoring LLM, prompt harness, and sandbox inspection APIs. Locking a fixed check budget, sandbox interface, and authoring model before Phase 1 runs is essential to avoid post-hoc tuning bias.
3. **Construct validity of "rule-matched synthetic data":** Generating synthetic `(x, y)` pairs from a symbolic rule is straightforward in Track 1's deterministic grammar, but may be subtler in Track 2 (0.5B–3B LLM tasks) where natural-language rules have fuzzy edge cases. The exact rule-to-synthetic-data generator for Track 2 must be predeclared alongside the rule itself.
4. **Minor pre-existing root `README.md` documentation drift (observed during audit):**
   - [`../../README.md`](../../README.md) has a blank line (line 14) splitting the final table row (`composable-small-models`) from the rest of the project table.
   - Line 19 still refers to "The fifth project" / "four foundational projects" despite the index now listing six projects, and line 32 still carries the global `planning (2026-12-26)` banner noting zero experiment results across the repository. These were not altered in this milestone to keep the root diff minimal.

---

## 5. Next Steps / Open Questions

Before writing training or editing code, lock the four Phase 0 kickoff decisions declared in [`../EXPERIMENTS.md`](../EXPERIMENTS.md):

1. **Decision 0.1 — Starting codepath (`0A` vs. `0B`):** Decide whether to run the fast WeightCode SCAN checkpoint/program audit (`0A`, pinning exact commit SHA and HF revision) first, or proceed directly to building the standalone 3-seed PyTorch synthetic grammar harness (`0B`).
2. **Decision 0.2 — Task 1B operator & embedding-only upper-bound gate:** Select the exact internal-circuit operator (`thrice`, `reverse`, or conditional swap) and run an embedding/unembedding-only optimization check verifying it scores **< 20% exact match** on Task 1B before freezing Task 1B.
3. **Decision 0.3 — LLM-WSP authoring model, sandbox API, and check cap:** Predeclare the exact authoring LLM (if any), allowed inspection primitives inside the sandbox, and hard candidate-check cap (e.g., `15` or `20` validation checks per task) so automated WSP search cost is matched against LoRA/SFT hyperparameter tuning.
4. **Decision 0.4 — Architecture, seed list, and Phase 1 exit gate:** Pin the Track 1 PyTorch transformer architecture (~1M–5M params), tokenizer/vocab, exact random seeds (`≥ 3`), and software versions, then execute Phase 1 and apply the Phase 1 decision gate before selecting and pinning the Track 2 0.5B–3B Hugging Face model ID and commit hash.
