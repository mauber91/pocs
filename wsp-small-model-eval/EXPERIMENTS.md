# Evaluating WSP for Small Models — Experimental Protocol

**Status:** proposed; no results. Read the [research brief](README.md) first.

## Predeclared evaluation rules

Before running any method, lock the following controls across all tasks:

- **Three disjoint splits:** `experience` (examples/rules visible to the adaptation method), `selection` (held-out validation set used for early stopping, hyperparameter choice, or WSP candidate gating), and `final_test` (sealed evaluation set touched once per finalized method).
- **Predeclared retention gate:**
  - Toy synthetic grammar tasks (Track 1): target improvement must be positive and old-grammar exact-match drop must be **≤ 1.0 percentage point**.
  - Small pretrained LLM pilot (Track 2): general-capability/unrelated-task retention drop must be **≤ 1.5 percentage points**.
- **Fair information-budget parity:** Separate **raw-example budgets** (e.g., 4, 8, 16, 64 labeled pairs) from **rule budgets** (an explicit natural-language or symbolic task rule). Whenever WSP receives an explicit rule, gradient baselines (LoRA/SFT) are evaluated in *both* regimes:
  1. **Raw-only:** trained only on the same small labeled experience set.
  2. **Rule-matched:** allowed to synthesize training examples deterministically from the exact same rule (plus prompting with the rule in-context).
- **Matched check & compute accounting:** Every candidate submitted by a WSP loop (including invalid/crashing scripts) consumes one validation check against a fixed check budget, matching the validation-check cadence used to select LoRA/SFT checkpoints. Record wall-clock time, candidate failure count, edited parameter count, relative Frobenius delta norm, adapter/storage bytes, and inference latency/context overhead.

---

## Phase 0 — Harness & reproduction choice

Decide and pin **one** clean starting point before running comparisons (do not conflate external checkpoint audits with from-scratch runs):

1. **Optional fast audit (0A):** Verify WeightCode's released SCAN checkpoint/program from [`Gen-Verse/WeightCode`](https://github.com/Gen-Verse/WeightCode) and [`Boom5426/WeightCode`](https://huggingface.co/datasets/Boom5426/WeightCode) (pinning commit SHA and dataset revision) solely to confirm how the reported 257-weight edit works in practice.
2. **Primary controlled benchmark (0B):** Train a clean, standalone PyTorch transformer (encoder-decoder or decoder-only, ~1M–5M params, ≥ 3 independent random seeds) on a deterministic SCAN-style command grammar with complete control over training splits, vocabulary, and logging.

---

## Phase 1 — Track 1: Toy controlled benchmark (I/O repair vs. internal circuit)

Evaluate two deliberately contrasting tasks on the **same** 3-seed base checkpoints so the boundary of WSP is unmistakable:

### Task 1A — I/O recombination / repair (favorable regime)
- **Setup:** Standard SCAN `jump`-style split. The base model learns all compositional modifiers (`twice`, `and`, `after`, `around`, etc.) on other primitives (`walk`, `run`, `look`, `turn`), sees `jump` only in isolation, and scores ~0% on held-out `jump` compositions.
- **Why include it:** Tests the classic WSP sweet spot where internal compositional machinery already exists and alignment primarily involves input/output token representations.

### Task 1B — Internal circuit acquisition (harder regime)
- **Setup:** Introduce a genuinely novel compositional operator/modifier absent from training (e.g., `thrice` repeating an action sequence 3×, or `reverse` reversing the emitted action sequence for a multi-step command), verified beforehand to be **unsolvable by editing only embedding/unembedding rows** (confirmed via an embedding-only optimization upper-bound check).
- **Why include it:** Tests whether WSP still works—and how its effort/retention compares to LoRA/SFT—when internal attention or MLP computations must actually change.

### Methods compared (Tasks 1A & 1B)

| Method | Regime / Information | Purpose |
| --- | --- | --- |
| **Base model** | None | Lower bound & retention reference |
| **Sham / random matched-norm edit** | None | Sanity & collateral-damage null control |
| **In-context prompting** | Few-shot examples and/or explicit rule | Weight-free baseline (measures prompt-token cost) |
| **LoRA (raw examples)** | 4 / 16 / 64 pairs, ranks `r ∈ {1, 4, 8}` | Standard PEFT baseline at low data |
| **LoRA (rule-matched synthetic)** | Synthetic pairs generated from the explicit rule | Fair rule-information comparison |
| **SFT (raw + rule-matched)** | Full-weight gradient update with retention/KL or replay check | Full fine-tuning baseline |
| **Closed-form analytic edit** | Retention-protected ridge / null-space projected update (AlphaEdit/FWSP-style) | Tests how far pure linear algebra goes without WSP scripts |
| **WSP (manual program)** | Human-authored `p(W, I)` using explicit rule + `experience` | Upper bound on clean, interpretable WSP |
| **WSP (LLM-synthesized program)** | Frontier LLM writing sandboxed `p(W, I)` under fixed check budget | Measures realistic automated WSP performance & script failure rate |
| **Static copied delta (`ΔW`)** | Source-seed WSP delta copied onto seeds 2 & 3 | Cross-seed portability null control |

### Cross-seed portability test (Phase 1 exit)
Take every accepted WSP program from seed 1 and rerun `p(W_seed_k, I)` on seeds 2 and 3 **without** accessing `final_test` or modifying program source. Compare:
- Recomputed WSP program (`p(W_seed_k, I)`)
- Static copied delta (`W_seed_k + ΔW_seed_1`)
- Fresh LoRA / analytic edit fit on seed `k`

---

## Phase 2 — Track 2: Small open-weight LLM pilot (0.5B–3B)

Proceed to Phase 2 only after Phase 1 produces clean, leakage-free multi-seed numbers.

- **Candidate backbones:** One small open-weight instruction/base checkpoint in the **0.5B–3B** range (e.g., Qwen or Gemma family, pinned exact revision and license) that runs rapidly on a single RTX 4090 / DGX Spark.
- **Target task (narrow & objectively verifiable):** Choose a concrete behavior where the base model has measurable headroom—for example:
  - Strict structured output / domain grammar compliance (e.g., adhering to a custom schema/DSL or tool-call syntax without prose leakage), **or**
  - A verifiable domain-specific rule repair (where baseline succeeds < 40% and prompt-only either fails or consumes prohibitive context).
- **Retention suite:** Predeclare a fixed mix of (a) adjacent formatting/instruction tasks (to catch near-boundary interference) and (b) general small-LLM capability checks (e.g., short QA, arithmetic/reasoning, summarization/perplexity slice).
- **Methods compared:** Narrow down to the strongest contenders from Phase 1: Base, Prompting (rule + few-shot), LoRA (raw + rule-matched), SFT (with retention guard), Closed-Form Analytic / Null-Space Edit, and WSP (manual and/or LLM-synthesized under a fixed check budget).
- **Optional stretch (Phase 2B):** If a single WSP edit passes both target and retention gates cleanly on the 0.5B–3B model, test **two sequential edits** (`E1 → E2` and `E2 → E1`) against sequential LoRA and null-space edits to measure interference and order sensitivity.

---

## Phase 3 — Decision scorecard & synthesis

Summarize all experiments into a single side-by-side scorecard across methods and regimes:

1. **Effectiveness:** Target exact match / task pass rate + OOD/paraphrase generalization.
2. **Safety / Retention:** Delta on untouched old tasks, adjacent near-miss prompts, and general benchmarks; pass/fail against predeclared retention gate.
3. **Efficiency & Cost:** Examples/rule required, authoring + compute wall-clock time, candidate checks consumed, and **zero-score/crash failure rate** (especially for LLM-authored WSP).
4. **Footprint:** Changed scalar parameters, Frobenius norm, rank, disk storage delta, and inference latency / extra input tokens.
5. **Lifecycle:** Cross-checkpoint recomputation success (seeds 2–3), ease of rollback, and human auditability of the update.

### Decision gates (when to stop or pivot)
- **After Phase 1:** If WSP fails to beat LoRA (rule-matched) or closed-form analytic edits on *both* Task 1A and Task 1B—or cannot pass retention on Task 1B—document that finding rigorously before scaling up, and narrow Phase 2 to whichever narrow regime showed promise (if any).
- **Success criterion:** A clean, negative result for WSP (e.g., *"WSP only wins on I/O alignment and cross-seed rule reuse, while rule-matched LoRA or analytic editing wins elsewhere"*) is a full success if supported by leakage-free, multi-seed evidence.

---

## Open decisions to lock at Phase 0 kickoff

1. **Starting codepath:** Run the quick WeightCode SCAN audit (0A) first, or start directly with the standalone 3-seed PyTorch grammar benchmark (0B)?
2. **Task 1B operator:** Pick the exact internal-circuit operator (`thrice`, `reverse`, or conditional swap) and confirm with an embedding-only baseline that it achieves < 20% exact match without internal weight updates.
3. **LLM-WSP author model & check cap:** Predeclare which LLM (if any) synthesizes WSP candidates and cap candidate checks (e.g., max 15 or 20 checks per task) so automated WSP cost is directly comparable to hyperparameter search in LoRA/SFT.
4. **Phase 2 backbone:** Pin the exact 0.5B–3B Hugging Face model ID and commit hash once Phase 1 wraps.
