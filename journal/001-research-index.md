# Project manifests and the public research index

| Field | Value |
| --- | --- |
| Entry | 001 |
| Date | 2026-12-31 21:51 UTC |
| Project | Cross-project research catalog |
| Phase | Initial portal integration |
| Author | Codex subagent, Scientific Journal Chronicler (Gemini Helium unavailable) |
| Status | Local implementation |
| Starting point | [Project inventory at fe3d175](https://github.com/mauber91/pocs/blob/fe3d175679af52b434a19ab20e4263fe32f2d00b/README.md) |

## Abstract

The portfolio needs a concise description, activity date and research status for each experiment. A JSON manifest in each project supplies editorial metadata, while Git history supplies activity dates. The local index included all seven projects and accepted the existing SQL chart. Four invalid figure references failed validation.

## 1. Research context and hypotheses

A project's first proposal can outlive its conclusions. For example, the [initial SQL protocol](../tiny-text-to-sql/EXPERIMENTS.md) describes a proposed experiment, while [journal entry 016](../tiny-text-to-sql/journal/016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) records subsequent measurements. Both records remain intact.

The engineering hypothesis is that a single generated index can represent all seven experiments, preserve editorial status independently of commit frequency and resolve images stored within each project. A missing project, a date taken from unrelated work or a figure pointing outside its project would falsify the corresponding requirement.

## 2. Methodology and artifacts

The source population consists of seven directories with individual manifests.

- [Browser model personalization](../browser-model-personalization/research.json)
- [Composable small models](../composable-small-models/research.json)
- [Encoder-decoder models](../encoder-decoder-models/research.json)
- [Engram memory](../engram-memory/research.json)
- [Tiny text-to-SQL](../tiny-text-to-sql/research.json)
- [Weight-space mapping](../weight-space-mapping/research.json)
- [Weight-space programming evaluation](../wsp-small-model-eval/research.json)

The [existing Phase 6 chart](../tiny-text-to-sql/results/charts/11_h9_expanded_schemas_mbr.png) provides a real media fixture. No model training, sampling or benchmark evaluation took place. Local environment was Linux x86_64 with Git 2.56.1, Node.js 24.22.3 and Python 3.12.14.

The [generator](../.github/build-index.py) discovers manifests and checks that projects with experimental protocols also have manifests. It derives each timestamp from Git history, excluding manifest-only changes unless the project has no other history. The [workflow](../.github/workflows/research.yml) validates the catalog and publishes the generated JSON on the `research-index` branch for the portfolio. A Git revision identifies the source snapshot.

## 3. Verification and results

Run the following from the repository root. It copies the checkout to a temporary directory and makes test commits there. A successful run completes without an assertion failure.

```sh
python3 - <<'PY'
import json, pathlib, shutil, subprocess, tempfile

with tempfile.TemporaryDirectory() as tmp:
    root = shutil.copytree('.', pathlib.Path(tmp) / 'repo')
    def run(*args):
        return subprocess.check_output(args, cwd=root, text=True).strip()
    def build():
        return json.loads(run('python3', '.github/build-index.py'))
    def dates():
        return {p['id']: p['updated'] for p in build()['projects']}
    def commit(path):
        run('git', 'add', path)
        run('git', '-c', 'user.name=Test', '-c', 'user.email=test@example.org',
            'commit', '-m', 'temporary verification')
    before = dates()
    assert len(before) == 7 and len(build()['projects']) == 7
    assert build()['revision'] == run('git', 'rev-parse', 'HEAD')
    for slug, stamp in before.items():
        assert stamp == 1000 * int(run('git', 'log', '-1', '--format=%ct',
                                      '--', slug, f':(exclude){slug}/research.json'))
    file = root / 'tiny-text-to-sql/research.json'
    data = json.loads(file.read_text())
    data['status'] = 'Parked'
    file.write_text(json.dumps(data))
    commit('tiny-text-to-sql/research.json')
    assert dates() == before
    note = root / 'tiny-text-to-sql/check.txt'
    note.write_text('test')
    commit('tiny-text-to-sql/check.txt')
    assert dates() == dict(before, **{'tiny-text-to-sql': 1000 * int(
        run('git', 'log', '-1', '--format=%ct'))})
    for path in ['/tmp/figure.png', '../outside.png', 'missing.png', 'README.md']:
        data['figures'][0]['path'] = path
        file.write_text(json.dumps(data))
        result = subprocess.run(['python3', '.github/build-index.py'],
                                cwd=root, capture_output=True, text=True)
        assert result.returncode != 0 and 'Invalid figure:' in result.stderr
        print('Rejected', path)
PY
```

The initial build returned seven distinct project IDs and the expected revision. All seven timestamps matched their project histories. Both commit scenarios passed. The metadata-only edit preserved every timestamp, and the new SQL file produced the expected SQL date while the other six stayed fixed. The tracked PNG passed validation. All four invalid references were rejected. There were no failed assertions.

## 4. Discussion and limitations

A commit date measures file activity. A pause in commits alone cannot establish whether work is parked, so contributors maintain that status explicitly. A metadata-only edit can change the visible project description without changing its activity date. The date check reuses Git’s path filtering and therefore tests consistency with that definition. The temporary checkout did not exercise GitHub Actions permissions, remote branch publication, browser caching or image delivery over HTTP.

## 5. Next steps and open questions

On the first publication, compare the remote index revision with the triggering main commit and check that the portfolio can load the Phase 6 chart at that revision. If either check fails, inspect the workflow logs and figure URL before relying on automatic updates.
