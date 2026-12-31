# Publishing the research index in six-hour batches

| Field | Value |
| --- | --- |
| Entry | 003 |
| Date | 2026-12-31 23:21 UTC |
| Project | Cross-project research catalog |
| Phase | Publication scheduling |
| Author | Codex subagent, Scientific Journal Chronicler (Gemini Helium unavailable) |
| Baseline | [8b0bd89](https://github.com/mauber91/pocs/commit/8b0bd895c65dc91c2d51929c9e80e23749394b72) |
| Status | Local verification |

## Abstract

Research milestones can span many commits. A scheduled workflow now groups changes into a single snapshot of main and skips publication when the indexed revision already matches. Scheduled and manual runs share a minimum interval of six hours between publications.

## 1. Research Context & Hypotheses

[Entry 001](001-research-index.md) introduced the generated catalog. [Entry 002](002-portal-maintenance.md) documented safeguards for overlapping runs. This revision replaces push and pull request triggers with scheduled checks and manual dispatch. It preserves the manifest contract and Git-derived project dates.

Two invariants guide the change. Successive publications must be at least 21,600 seconds apart, including manual requests. Once the interval has elapsed, an unchanged source revision must still leave the index branch untouched.

## 2. Methodology & Artifacts

The [workflow](../.github/workflows/research.yml) schedules checks at 00:17, 06:17, 12:17 and 18:17 UTC. The [maintenance guide](../RESEARCH.md) describes the publication policy. The clock for the interval starts at the preceding index commit. This distinguishes publication times from project activity timestamps and prevents manual runs between scheduled checks from circumventing the limit.

The [eligibility script](../.github/index-due.sh) checks the source revision in the remote index and compares Unix timestamps before the workflow runs the generator. The local environment used Linux x86_64, Bash 5.2.37, Git 2.56.1, Python 3.12.14 and actionlint 1.7.7. The synthetic inputs were Git revisions and elapsed times. No training, model evaluation or random sampling took place.

## 3. Verification & Results

The implementation checks ran from the repository root.

```sh
/tmp/actionlint .github/workflows/research.yml
python3 .github/build-index.py >/tmp/index-check.json
bash .github/index-due.sh
```

Lint and generation succeeded. The unchanged checkout returned `due=false`. This independent Bash fixture reproduces the publication checks in a disposable repository.

```bash
set -eu
gate="$PWD/.github/index-due.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q -b main
git config user.name Test
git config user.email test@example.org
git commit -q --allow-empty -m start
test "$(bash "$gate")" = due=true
printf '{"revision":"%s"}\n' "$(git rev-parse HEAD)" > index.json
git add index.json
tree=$(git write-tree)
git restore --staged index.json
last=$(git commit-tree "$tree" -m snapshot)
git update-ref refs/remotes/origin/research-index "$last"
test "$(bash "$gate")" = due=false
for i in {1..10}; do git commit -q --allow-empty -m "change $i"; done
published=$(git log -1 --format=%ct "$last")
date() { echo "$mock"; }
export -f date
for elapsed in 120 3600 21599 21600 21601; do
  export mock=$((published + elapsed))
  expected=false
  if (( elapsed >= 21600 )); then expected=true; fi
  test "$(bash "$gate")" = "due=$expected"
done
```

All seven eligibility assertions passed. The first snapshot was eligible, and a matching revision was skipped. After ten commits the gate stayed closed at 120, 3,600 and 21,599 seconds and opened at 21,600 and 21,601 seconds.

## 4. Discussion & Limitations

The interval is a minimum, with no guaranteed upper bound on publication delay. A delayed prior publication can cause the next scheduled check to fall just inside the interval and defer work until the following check. The fixture tests the eligibility decision locally. It does not exercise hosted scheduling, permissions or remote publication. Removing pull request checks places more responsibility on local validation.

## 5. Next Steps / Open Questions

Compare two successive hosted index commit times and verify the difference is at least 21,600 seconds. Confirm a manual run during the interval skips publication and an eligible batch includes the latest main revision.
