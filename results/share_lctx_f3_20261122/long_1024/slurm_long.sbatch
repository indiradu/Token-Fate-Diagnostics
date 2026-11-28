#!/bin/bash
#SBATCH -J wllong
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=08:00:00
#SBATCH --propagate=NONE
#SBATCH -o /home/indira.duisembayeva/projects/tfd-alignment/results/wordlock_sweep_20261127_long/logs/long_%A_%a.log
# Long-sequence sweep, LLaDA-8B, 1024 answer tokens (GSM8K-held 512). MODE=smoke: task 0 = he164, task 1 = gsm_held, 2 questions each.
# MODE=main: tasks 0-5 he164 (6 shards), 6-9 math108 (4), 10-15 kod_held (6), 16-17 gsm_held (2).
R=/home/indira.duisembayeva/projects/tfd-alignment/results/wordlock_sweep_20261127_long
PY=/home/indira.duisembayeva/venvs/regret_remasking/bin/python
export PATH=/home/indira.duisembayeva/tools/bwrap_env/bin:$PATH OMP_NUM_THREADS=1
export GRID_ARMS=B0,D:C-0.9,D:TraceLock,D:Lctx-0.8,D:Lctx-F3,D:Learn2PD
hostname; echo "[job] mode=$MODE task=$SLURM_ARRAY_TASK_ID"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
cd $R/orchestration || exit 1
T=${SLURM_ARRAY_TASK_ID:-0}
export SWEEP_GEN=1024
case "$MODE" in
  smoke) if [ "$T" = 0 ]; then A="he164 0 1 SMOKE"; else A="gsm_held 0 1 SMOKE"; export SWEEP_GEN=512; fi ;;
  main)  if [ "$T" -lt 6 ]; then A="he164 $T 6"; elif [ "$T" -lt 10 ]; then A="math108 $((T-6)) 4"; elif [ "$T" -lt 16 ]; then A="kod_held $((T-10)) 6"; else A="gsm_held $((T-16)) 2"; export SWEEP_GEN=512; fi ;;
  *) echo "MODE must be smoke or main"; exit 1 ;;
esac
echo "[job] run_sweep.py $A $(date -Is)"
$PY run_sweep.py $A || { echo "[job] FAILED $(date -Is)"; exit 1; }
echo "[job] done $(date -Is)"
