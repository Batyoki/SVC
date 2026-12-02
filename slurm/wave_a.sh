#!/bin/bash
# Launch (or resume) wave A: queue N back-to-back 10-minute CPU jobs that work through slurm/wave_a.py.
# CPU partition only: the GPU policy sweep is not affected. Safe to re-run any time; finished work is skipped.
#   bash slurm/wave_a.sh          # 14 jobs (enough for the whole study)
#   bash slurm/wave_a.sh 4        # a few more, to finish what timed out
#   python slurm/wave_a.py status # progress;  python analysis/wave_a_report.py  when it says all done
cd "$(dirname "$0")/.."
N=${1:-14}
for i in $(seq $N); do
  # singleton: one job of this name at a time, so two jobs never take the same pending command
  sbatch --parsable --dependency=singleton slurm/cpu_pack.sbatch slurm/wave_a.py
done | tr '\n' ' '
echo "<- queued; they run one after another on the cpu partition"
