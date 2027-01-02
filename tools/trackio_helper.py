"""Shared Trackio experiment-tracking helper for all POC research projects.

IMPORTANT: Sets ``TRACKIO_DIR`` to ``<repo-root>/.trackio`` *before* importing
``trackio`` so that:
  1. Scripts running inside offline/workspace sandboxes (or overriding ``HF_HOME``)
     always have full SQLite read/write access without leaving the workspace.
  2. ``.\\tools\\dashboard.ps1`` in a user terminal reads live metrics, console logs,
     and GPU/CPU telemetry from the exact same SQLite database in real time.

Usage in any POC training script::

    import sys
    from pathlib import Path

    REPO_ROOT = Path(__file__).resolve().parents[2]  # adjust depth to repo root
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from tools.trackio_helper import init_tracking

    with init_tracking(
        project="tiny-text-to-sql",
        name="p3a-v12-sft",
        group="phase9",
        config={"lr": 4e-5, "batch_size": 4, "seed": 42},
    ) as tracker:
        for step in range(100):
            tracker.log({"train/loss": 0.42, "train/lr": 4e-5}, step=step)
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import warnings

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKIO_DIR = REPO_ROOT / ".trackio"

# Must be set BEFORE importing trackio (trackio evaluates TRACKIO_DIR at import time).
os.environ.setdefault("TRACKIO_DIR", str(DEFAULT_TRACKIO_DIR))


def get_trackio_dir() -> Path:
    """Return the active Trackio SQLite storage directory, ensuring it exists."""
    path = Path(os.environ.get("TRACKIO_DIR", str(DEFAULT_TRACKIO_DIR)))
    path.mkdir(parents=True, exist_ok=True)
    return path


class ExperimentTracker:
    """Fault-tolerant wrapper around a ``trackio.Run``.

    Never raises exceptions during ``log()`` or ``finish()`` so a transient
    telemetry issue can never abort a long GPU training run.
    """

    def __init__(
        self,
        run: Any | None,
        *,
        project: str,
        name: str | None,
        trackio_dir: Path,
    ) -> None:
        self._run = run
        self.project = project
        self.name = getattr(run, "name", name) if run is not None else name
        self.trackio_dir = trackio_dir
        self._warned_log_error = False

    @property
    def enabled(self) -> bool:
        return self._run is not None

    def log(self, metrics: Mapping[str, Any], step: int | None = None) -> None:
        """Log a dictionary of scalar/table/media metrics at an optional step."""
        if self._run is None:
            return
        try:
            self._run.log(dict(metrics), step=step)
        except Exception as exc:
            if not self._warned_log_error:
                self._warned_log_error = True
                warnings.warn(
                    f"[trackio_helper] Non-fatal error logging metrics for '{self.project}': {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def finish(self) -> None:
        """Flush buffered SQLite commits and stop background hardware monitors."""
        if self._run is None:
            return
        run, self._run = self._run, None
        try:
            run.finish()
        except Exception as exc:
            warnings.warn(
                f"[trackio_helper] Non-fatal error finishing run '{self.name}': {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    def __enter__(self) -> ExperimentTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.finish()


def init_tracking(
    project: str,
    name: str | None = None,
    *,
    group: str | None = None,
    config: Mapping[str, Any] | None = None,
    resume: str = "allow",
    auto_log_gpu: bool | None = None,
    gpu_log_interval: float = 5.0,
    auto_log_cpu: bool | None = None,
    cpu_log_interval: float = 10.0,
    capture_console: bool = True,
    disabled: bool = False,
    **kwargs: Any,
) -> ExperimentTracker:
    """Initialize local Trackio tracking backed by ``<repo-root>/.trackio``.

    Set ``TRACKIO_DISABLED=1`` in the environment or ``disabled=True`` to turn
    tracking into a silent no-op (useful for unit tests).
    """
    trackio_dir = get_trackio_dir()
    env_disabled = os.environ.get("TRACKIO_DISABLED", "").strip().lower() in {"1", "true", "yes"}
    if disabled or env_disabled:
        return ExperimentTracker(None, project=project, name=name, trackio_dir=trackio_dir)

    try:
        import trackio  # Imported after TRACKIO_DIR is configured

        run = trackio.init(
            project=project,
            name=name,
            group=group,
            config=dict(config) if config is not None else None,
            resume=resume,
            embed=False,
            auto_log_gpu=auto_log_gpu,
            gpu_log_interval=gpu_log_interval,
            auto_log_cpu=auto_log_cpu,
            cpu_log_interval=cpu_log_interval,
            capture_console=capture_console,
            **kwargs,
        )
        return ExperimentTracker(run, project=project, name=run.name, trackio_dir=trackio_dir)
    except Exception as exc:
        warnings.warn(
            f"[trackio_helper] Trackio unavailable ({exc}); continuing without live dashboard logging.",
            RuntimeWarning,
            stacklevel=2,
        )
        return ExperimentTracker(None, project=project, name=name, trackio_dir=trackio_dir)


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="Run Trackio CLI commands against the shared POCs .trackio database."
    )
    parser.add_argument(
        "trackio_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to `trackio` (defaults to `show --no-footer`).",
    )
    ns = parser.parse_args()
    tdir = get_trackio_dir()
    env = os.environ.copy()
    env["TRACKIO_DIR"] = str(tdir)

    forwarded = list(ns.trackio_args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    if not forwarded:
        forwarded = ["show", "--no-footer"]
    elif forwarded[0].startswith("-"):
        forwarded = ["show", "--no-footer", *forwarded]

    print(f"[trackio] TRACKIO_DIR = {tdir}", flush=True)
    return subprocess.call([sys.executable, "-m", "trackio", *forwarded], env=env)


if __name__ == "__main__":
    raise SystemExit(_cli())
