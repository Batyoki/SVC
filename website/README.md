# Project website

A single-page, research-style project site built from the repository's own results.

    python website/build_site.py                  # -> website/site/ (index.html, assets/, files/)
    python -m http.server -d website/site 8000    # open http://localhost:8000

- `template.html` holds the text and layout; `build_site.py` fills in every table (from `figures/rl_runs.csv`,
  `report/generated/rl_stats.json`, `rl_ablation.json`, `data/rl_tasks/`), re-encodes the videos for the web
  (H.264, faststart) from `data/showcase/` and each run's `media/`, converts the paper figures, and copies the paper,
  report and slides into `files/`. Edit the template, never `site/index.html`.
- Re-run it after new results or media land; finished encodes are reused.
- `site/` is plain static HTML: copy the folder to any static host (GitHub Pages, a university web space).
- `site/preview.html` is the same page without its document skeleton and download links, for hosted previews.
- PDF figures need `pdftoppm` (`PDFTOPPM=/path/to/pdftoppm` if it is not on PATH).
