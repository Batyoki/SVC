#!/usr/bin/env bash
# Regenerate every result table/figure from the run files, then build the report, the paper and the deck.
#
#   bash scripts/final_build.sh            # analysis + report + paper + deck
#   SKIP_DECK=1 bash scripts/final_build.sh
#
# Tools (override with env vars):
#   PY        python of the svc env             (default ~/.conda/envs/svc/bin/python)
#   TECTONIC  any tectonic binary                (default: on PATH; else latexmk -pdf is used)
#   DECK_NODE_PATH  node_modules with pptxgenjs  (needed for the deck only)
#   APPLY_THEME     path to apply_theme.js       (pptx skill helper; needed for the deck only)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/svc/bin/python}
export PYTHONPATH=$PWD

echo "== analysis (tables and figures from data/)"
$PY analysis/rl_results.py                       # RL ledger, matrix, pilot 11, force-necessary tasks
$PY analysis/rl_stats.py                         # bootstrap CIs vs blind, force-channel ablation
[ -f analysis/report_tables.py ] && $PY analysis/report_tables.py || echo "(report_tables skipped)"

latex() {   # latex <dir> <main.tex>
  if command -v "${TECTONIC:-tectonic}" >/dev/null 2>&1; then (cd "$1" && "${TECTONIC:-tectonic}" "$2")
  elif command -v latexmk >/dev/null 2>&1; then (cd "$1" && latexmk -pdf -interaction=nonstopmode "$2")
  else echo "no tectonic or latexmk: skip $1/$2"; fi
}
echo "== report";  latex report main.tex
echo "== paper";   latex report/paper paper.tex

if [ -z "${SKIP_DECK:-}" ]; then
  echo "== deck"
  if [ -n "${DECK_NODE_PATH:-}" ] && [ -n "${APPLY_THEME:-}" ]; then
    NODE_PATH=$DECK_NODE_PATH APPLY_THEME=$APPLY_THEME node report/slides/build_final_deck.js
  else
    echo "set DECK_NODE_PATH and APPLY_THEME to rebuild report/slides/SVC_final.pptx (kept as built)"
  fi
fi
echo "done: report/main.pdf, report/paper/paper.pdf, report/slides/SVC_final.pptx"
