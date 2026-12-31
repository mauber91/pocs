# Figure limits and research status maintenance

| Field | Value |
| --- | --- |
| Entry | 002 |
| Date | 2026-12-31 22:40 UTC |
| Project | Cross-project research catalog |
| Phase | Validation and publication safeguards |
| Author | Codex subagent, Scientific Journal Chronicler (Gemini Helium unavailable) |
| Status | Local generator verified |
| Baseline | [5a61219](https://github.com/mauber91/pocs/commit/5a612191c0645891ced1768c824f1dd46ad8e97a) |

## Abstract

A three-figure limit keeps each project focused on its most informative evidence. We checked the generator against four figure counts using tracked charts in a temporary copy. It preserved zero, one and three figures, and rejected four.

## 1. Research Context & Hypotheses

[Entry 001](001-research-index.md) separated editorial status from Git activity. This revision preserves that decision. The portal should display Stale for every status once 336 hours have elapsed, retain the recorded status in the details and restore it after new activity. The generator should reject a stored Stale value and enforce the figure limit without dropping images silently.

## 2. Methodology & Artifacts

[Contributor guidance](../AGENTS.md) and the [portal guide](../RESEARCH.md) prioritize explanatory value and recency while retaining older evidence in journals. The [generator](../.github/build-index.py) enforces the count. The [workflow](../.github/workflows/research.yml) cancels superseded runs for each ref, limits each job to five minutes and retains validation artifacts for one day.

Tests used the [SQL manifest](../tiny-text-to-sql/research.json) and four distinct tracked PNGs on Linux x86_64 with Python 3.12.14 and Git 2.56.1. This deterministic validation used no training data, model runs or random seeds.

## 3. Verification & Results

Run from the repository root with a full Git checkout.

```sh
python3 - <<'PY'
import json, pathlib, shutil, subprocess, tempfile

with tempfile.TemporaryDirectory() as tmp:
    root = shutil.copytree('.', pathlib.Path(tmp) / 'repo')
    file = root / 'tiny-text-to-sql/research.json'
    data = json.loads(file.read_text())
    paths = sorted((file.parent / 'results/charts').glob('*.png'))[:4]
    assert len(paths) == 4
    for count, status in [(0,'Ongoing'), (1,'Ongoing'), (3,'Ongoing'),
                          (4,'Ongoing'), (1,'Stale')]:
        data['status'] = status
        data['figures'] = [dict(path=str(p.relative_to(file.parent)),
                                alt=p.stem, caption=p.stem) for p in paths[:count]]
        file.write_text(json.dumps(data))
        r = subprocess.run(['python3', '.github/build-index.py'], cwd=root,
                           text=True, capture_output=True)
        if count == 4:
            assert r.returncode and 'at most three figures' in r.stderr
        elif status == 'Stale':
            assert r.returncode and 'Unknown status' in r.stderr
        else:
            rows = json.loads(r.stdout)['projects']
            sql = next(p for p in rows if p['id'] == 'tiny-text-to-sql')
            assert r.returncode == 0 and sql['figures'] == data['figures']
        print(count, status, r.returncode)
PY
```

All five cases passed, with zero unexpected outcomes. Valid lists of 0, 1 and 3 figures retained their order and metadata (exit 0). Four figures triggered the limit error (exit 1). A single figure with Stale as the stored status triggered the unknown-status error (exit 1). The original seven manifests generated six empty lists and one SQL figure.

## 4. Discussion & Limitations

The count check cannot assess whether the figures explain the latest result. Truncating a long list could hide a key failure, so contributors must make the selection. The generator tests did not exercise browser clocks, GitHub Actions cancellation or branch permissions.

## 5. Next Steps / Open Questions

Check each recorded status one millisecond before and exactly at the 336-hour boundary. Verify the browser updates an open page on its timer and on focus, then restores the recorded status when it receives a fresh activity timestamp. Confirm the next publication reflects the latest main revision after two closely spaced pushes.
