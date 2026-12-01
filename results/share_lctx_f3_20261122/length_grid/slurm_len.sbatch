#!/bin/bash
#SBATCH -J wllen
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=08:00:00
#SBATCH --propagate=NONE
#SBATCH -o /home/indira.duisembayeva/projects/tfd-alignment/results/wordlock_sweep_20261130_lengths/logs/len_%A_%a.log
# Length grid, LLaDA-8B. Task T = line T+1 of orchestration/tasks.txt: GEN SET SHARD NSHARDS [ARMS]. MODE=smoke runs 2 questions of line T into smoke_ records.
R=/home/indira.duisembayeva/projects/tfd-alignment/results/wordlock_sweep_20261130_lengths
PY=/home/indira.duisembayeva/venvs/regret_remasking/bin/python
export PATH=/home/indira.duisembayeva/tools/bwrap_env/bin:$PATH OMP_NUM_THREADS=1
export GRID_ARMS=B0,D:C-0.9,D:TraceLock,D:Lctx-0.8,D:Lctx-F3,D:Learn2PD
hostname; echo "[job] mode=$MODE task=$SLURM_ARRAY_TASK_ID"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
cd $R/orchestration || exit 1
T=${SLURM_ARRAY_TASK_ID:-0}
read G S SH NS ARMS < <(sed -n "$((T+1))p" tasks.txt)
export SWEEP_GEN=$G
[ -n "$ARMS" ] && export D2C_ARMS=$ARMS
case "$MODE" in smoke) A="$S 0 1 SMOKE";; main) A="$S $SH $NS";; *) echo "MODE must be smoke or main"; exit 1;; esac
echo "[job] gen=$G run_sweep.py $A arms=${ARMS:-default} $(date -Is)"
$PY run_sweep.py $A || { echo "[job] FAILED $(date -Is)"; exit 1; }
echo "[job] done $(date -Is)"
