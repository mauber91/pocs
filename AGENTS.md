---
description: Automatic scientific-journal documentation rule for all POC research projects, always authored by a Gemini Helium subagent.
---

# Scientific Journal Documentation Rule (Always Active)

Each top-level research project keeps its own scientific journal. Before finishing a research milestone, record substantive experiments, findings (including negative results), hypotheses and methodological decisions in that project's journal.

Do not create a repository-level journal. Document infrastructure, automation, website maintenance and routine manifest updates in Git commits and, where useful, in [RESEARCH.md](RESEARCH.md). If a technical change affects an experiment's validity or interpretation, record its scientific impact in the affected project's journal.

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
   - For research spanning multiple projects, document the relevant findings in each affected project’s journal and link related entries.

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

## Research portal maintenance

Create `research.json` for every new top-level research project. Before substantive work,
read the project's manifest and [RESEARCH.md](RESEARCH.md). At each milestone, compare
the manifest with the latest verified results and journal entry. Update it in the same
change when the project has moved forward. Keep the overview and question accessible,
the phase current, the update specific about evidence and limitations, and the next
step actionable. Distinguish targets from measurements and report material negative results.

Use Planned before work starts, Ongoing during active investigation, Parked for a deliberate
pause, Completed when evidence answers the research question, and Archived for retired work.
Never infer a deliberate pause or completion from inactivity. Never write Stale or timestamps
to the manifest. The portal shows Stale after 14 days without project activity and restores
the recorded status when work resumes. Manifest-only edits do not count as activity.

### Figure selection

Include **at most three figures per project**. Reassess the full selection after every run.
Rank candidates by how much they explain the main finding or decision and how current the
evidence is. Prefer the latest verified run for comparable plots. Keep an older baseline,
breakthrough or failure analysis only when it adds important context the newer plots lack.
Lead with the strongest evidence. Avoid redundant plots and superseded results. Use fewer
than three when appropriate. Label the run and takeaway in each caption, provide meaningful
alt text and use tracked project-relative image paths. Remove displaced references from
the manifest while preserving historical artifacts in the journal.

Stage new images and run `python3 .github/build-index.py > /tmp/index.json` from the repo
root. Verify the affected entries before finishing. Never edit the published index by hand.

## Experiment telemetry (Trackio)

For new training, distillation, RLVR, and sweep scripts across any POC project, wire live
local telemetry via [`tools/trackio_helper.py`](tools/trackio_helper.py) (`init_tracking(project="<project-folder>", name="...", group="...", config=...)`),
logging key train/validation/reward metrics per step or eval interval so the user can monitor
active runs live via `.\tools\dashboard.ps1`. Keep `TRACKIO_DISABLED=1` for unit tests, and
install `trackio nvidia-ml-py psutil` when bootstrapping any new project `.venv`.

