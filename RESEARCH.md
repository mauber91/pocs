# Updating the research portal

Add a top-level folder with a research.json file. Use an existing project as a starting point.
Folders with EXPERIMENTS.md must have a manifest. Hidden folders and the shared journal are ignored.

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
Git supplies the last commit time for each directory, excluding changes confined to research.json.

Run `python3 .github/build-index.py > /tmp/index.json` from a full checkout after staging images.
Commit new folders before checking dates. Pull requests validate the index. Pushes to main also
publish index.json on the dedicated research-index branch using the repository token.
Branch rules must allow that write. Re-run manually on main if publication fails.
The website reads the index on load and focus. GitHub may cache the response for several minutes.
Images use the source commit in the index so replacements get a new URL.
To refresh the portfolio's fallback after publication, copy the generated index from a published
revision to src/data/research.json in the portfolio source and rebuild.

The portal displays Stale for every project at least 14 × 24 hours past its last research
change. The recorded status remains visible in the details and returns automatically on
new activity. Stale is calculated by the browser and cannot be set in research.json.

Include zero to three figures per project. Revisit the selection after each run using
the importance and recency criteria in [AGENTS.md](AGENTS.md).
