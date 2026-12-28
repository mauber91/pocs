---
description: Automatic scientific-journal documentation rule for all POC research projects, always authored by a Gemini Helium subagent.
---

# Scientific Journal Documentation Rule (Always Active)

Every substantive unit of research, engineering, analysis, or experimental work performed in this repository (`pocs`) **MUST** be documented as a formal **scientific journal entry** before finishing the turn/milestone.

## Mandatory Execution Protocol

1. **Always delegate journal authorship to a Gemini Helium subagent:**
   - Invoke a subagent via `invoke_subagent` with:
     - `TypeName`: `"self"`
     - `Model`: `"Gemini Helium (High)"`
     - `Role`: `"Scientific Journal Chronicler"`
   - **Never** write or update the journal entry directly from the main agent when a Gemini Helium subagent can be invoked.
   - Wait for the Gemini Helium subagent to finish writing the entry and report the saved file path before concluding your response to the user.

2. **Where journal entries live:**
   - Each project maintains its own chronological lab journal under `<project>/journal/`:
     - Index file: `<project>/journal/README.md` (reverse-chronological table of entries with ID, date, title, status, and links).
     - Entry files: `<project>/journal/NNN-short-slug.md` (zero-padded sequential numbering: `001-...`, `002-...`, etc.).
   - Cross-project or repo-wide work goes under `journal/` at the repository root using the same structure.

3. **Required scientific journal format:**
   Each entry MUST read like a rigorous, reproducible lab notebook / scientific paper log containing:
   - **Header metadata:** Entry ID, date/time, project, version/phase, author (`Gemini Helium` subagent), status, and links to relevant specs/commits/files.
   - **Abstract:** 2–4 concise sentences summarizing the objective, method, and key outcome.
   - **1. Research Context & Hypotheses:** What question or hypothesis was targeted, and how it connects to prior entries or design specs (explicitly noting superseded or preserved earlier ideas).
   - **2. Methodology & Artifacts:** Exact files created/modified (with relative links), architectural/algorithmic design choices, parameter counts, datasets, seeds, hardware/software versions (e.g., Python/SQLite/PyTorch versions).
   - **3. Verification & Results:** Exact commands run, raw pass/fail counts, metrics, edge cases tested, and observed negative results or anomalies. Never extrapolate or fabricate unreported metrics.
   - **4. Discussion & Limitations:** Threats to validity, known gaps, unexpected findings, and rejected alternatives (with rationale).
   - **5. Next Steps / Open Questions:** Concrete, falsifiable follow-up actions or decision gates.

4. **Immutability & Scientific Honesty:**
   - Never retroactively delete or silently rewrite earlier journal entries or v1/v2 proposals to hide discarded hypotheses. Record revisions, retractions, or pivots in new sequential entries (or clearly dated addenda) so the full intellectual history remains auditable.
   - Only trigger on substantive work (code changes, experiments, benchmark runs, architectural specs, or design revisions) — skip for trivial one-line Q&A or read-only lookups that produce no artifacts or findings.
