# Updating the research portal

Add a top-level folder with a research.json file. Use an existing project as a starting point.
Folders with EXPERIMENTS.md must have a manifest. Hidden folders are ignored.

```json
{
  "title": "Example experiment",
  "question": "Does extra memory help?",
  "overview": "Compare a learned lookup table with a larger model.",
  "status": "Planned",
  "phase": "Experiment design",
  "next": "Choose a baseline."
}
```

Set status to Ongoing, Parked, Planned, Completed or Archived. Keep the phase descriptive.
The optional fields are next, update (a short account of the latest result) and figures.
For a chart, export an image and commit it under the project folder. Add entries like this to figures.

```json
[
  {
    "path": "results/chart.png",
    "alt": "Accuracy rises from 60% to 65% as memory doubles",
    "caption": "Validation accuracy across memory budgets."
  }
]
```

Use relative PNG, JPEG, WebP, GIF or SVG paths. README.md and EXPERIMENTS.md links appear automatically.
Git supplies the last commit time for each directory, excluding changes confined to research.json and AGENTS.md.

Run `python3 .github/build-index.py > /tmp/index.json` from a full checkout after staging images.
Commit new folders before checking dates. Pushes and pull requests do not start portal runs.
One scheduled workflow checks all projects together at 00:17, 06:17, 12:17 and 18:17 UTC.
Run validation locally before merging. GitHub can delay scheduled runs. If main is already
indexed or the previous publication was less than six hours ago, the check skips the build
and publication. Pending changes roll into the next eligible batch. Manual runs on main
use the same limit. The repository token needs permission to write the research-index branch.
The website reads the index on load and focus. GitHub may cache the response for several minutes.
Images use the source commit in the index so replacements get a new URL.
To refresh the portfolio's fallback after publication, copy the generated index from a published
revision to src/data/research.json in the portfolio source and rebuild.

The portal displays Stale for every project at least 14 × 24 hours past its last research
change. The recorded status remains visible in the details and returns automatically on
new activity. Stale is calculated by the browser and cannot be set in research.json.

Include zero to three figures per project. Revisit the selection after each run using
the importance and recency criteria in [AGENTS.md](AGENTS.md).

## Projects hosted in separate repositories

Mosaic and COLMo keep research.json at the root of their own public repositories.
The scheduled check compares their main branches with the published revisions even when
pocs is unchanged. The same six-hour limit covers all sources. The optional report field
links to a tracked Markdown file relative to the project root.

For a full local build, clone the repositories listed in .github/portal-sources.txt
beside pocs using the listed folder names and run
`python3 .github/build-index.py --sources .. > /tmp/index.json` from pocs.
Without --sources the script validates only projects in pocs.
