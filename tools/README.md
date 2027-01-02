# Shared POC Utilities — Local Experiment Tracking (`Trackio`)

All POC research projects share a single local, offline-first **Trackio** SQLite store at `<repo-root>/.trackio/` (git-ignored) so every project's runs, live loss/reward curves, console logs, and RTX 4090 GPU + CPU/RAM telemetry appear in one browser dashboard without cloud accounts or network access.

---

## 1. Watch Live Runs (Browser UI or Terminal)

From `c:\Users\mauri\dev\pocs` in PowerShell:

```powershell
# Launch the live local browser dashboard (all POC projects)
.\tools\dashboard.ps1

# Jump straight to one project
.\tools\dashboard.ps1 --project tiny-text-to-sql

# Quick terminal checks (no browser needed)
.\tools\dashboard.ps1 status
.\tools\dashboard.ps1 list projects
.\tools\dashboard.ps1 list runs --project tiny-text-to-sql
.\tools\dashboard.ps1 get run --project tiny-text-to-sql --run <run-name>
```

> **Why use `.\tools\dashboard.ps1` instead of bare `trackio show`?**
> Individual project scripts often override `HF_HOME` (e.g. `data/hf_cache`) or run inside an offline workspace sandbox. `.\tools\dashboard.ps1` and `tools/trackio_helper.py` both pin `TRACKIO_DIR` to `<repo-root>/.trackio` so training scripts and your terminal always read/write the exact same SQLite database.

---

## 2. Instrumenting Training / RLVR / Sweep Scripts

Add `init_tracking` from [`tools/trackio_helper.py`](trackio_helper.py):

```python
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]  # adjust depth to repo root
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.trackio_helper import init_tracking

with init_tracking(
    project="tiny-text-to-sql",          # top-level POC folder name
    name="e9a-t5gemma2-grpo",            # descriptive run slug
    group="phase10-e9a",                 # optional phase/hypothesis group
    config={"lr": 2e-5, "seed": 42},     # hyperparameters
) as tracker:
    for step in range(num_steps):
        ...
        tracker.log(
            {
                "train/loss": loss_val,
                "train/lr": current_lr,
            },
            step=step,
        )
```

### Key behaviors
- **Fault-tolerant:** If `trackio` is missing in a fresh `.venv` or `TRACKIO_DISABLED=1` is set (e.g. during unit tests), `tracker.log(...)` safely degrades to a silent no-op and never aborts a GPU run.
- **Automatic hardware + console capture:** With `nvidia-ml-py` and `psutil` installed, GPU utilization/VRAM/power, CPU/RAM usage, and stdout/stderr logs stream automatically to the dashboard.

---

## 3. Enabling in a New Project `.venv`

When creating a new project virtual environment with `uv`:

```powershell
uv pip install --python <project>\.venv\Scripts\python.exe trackio nvidia-ml-py psutil
```
