#!/usr/bin/env bash
# Build the BTP submission archive: code, configs, run plans, report/paper/deck (sources + built files) and the
# small per-run result files (config, progress, evaluation, media README/figures). No checkpoints, no datasets,
# no third-party code (environment/ has the scripts that rebuild the environments).
#
#   bash scripts/make_submission.sh            # -> outputs/submission/BTP_SVC_<date>.zip (+ MANIFEST.txt)
#   WITH_VIDEOS=1 bash scripts/make_submission.sh   # also every run's media/*.mp4
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=outputs/submission
mkdir -p "$OUT"
NAME=BTP_SVC_$(date +%Y%m%d)
LIST=$OUT/$NAME.files
: > "$LIST"

# code and configuration
for d in svc analysis configs scripts slurm tests environment docs website; do
  find "$d" -type f ! -path "website/site/*" ! -path "*/__pycache__/*" ! -name "*.pyc" ! -name "MUJOCO_LOG.TXT" >> "$LIST"
done
ls README.md pyproject.toml >> "$LIST"
find outputs/cmds -maxdepth 1 -type f \( -name "*.py" -o -name "*.sh" -o -name "*.md" \) >> "$LIST"
find outputs/cmds/plan -type f >> "$LIST"

# report, paper, deck: sources and built files
find report -type f ! -path "*/node_modules/*" ! -name "*.aux" ! -name "*.log" ! -name "MUJOCO_LOG.TXT" >> "$LIST"

# results: the run ledger and every RL run's small files
ls figures/rl_runs.csv figures/rl_runs.md >> "$LIST"
[ -d figures ] && find figures -maxdepth 1 -type f \( -name "*.json" -o -name "*.pdf" -o -name "*.png" \) >> "$LIST"
find data -path "data/rl*" -type f \( -name config.json -o -name args.json -o -name progress.csv -o -name "eval*.json" \
  -o -name rule_baselines.json -o -name "ablate_*.jsonl" \) >> "$LIST"
find data -path "data/rl*" -path "*/media/*" -type f \( -name "*.png" -o -name README.md \) >> "$LIST"
[ -n "${WITH_VIDEOS:-}" ] && find data -path "data/rl*" -path "*/media/*" -name "*.mp4" >> "$LIST"
[ -d data/svc_plus ] && find data/svc_plus -type f -name "*.json" >> "$LIST"

sort -u "$LIST" -o "$LIST"
rm -f "$OUT/$NAME.zip"
zip -q -@ "$OUT/$NAME.zip" < "$LIST"
cp "$LIST" "$OUT/MANIFEST.txt"
rm "$LIST"
echo "wrote $OUT/$NAME.zip ($(du -h "$OUT/$NAME.zip" | cut -f1), $(wc -l < "$OUT/MANIFEST.txt") files)"
