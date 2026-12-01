#!/bin/bash
#SBATCH -J wllend
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=08:00:00
#SBATCH --propagate=NONE
#SBATCH -o /home/indira.duisembayeva/projects/tfd-alignment/results/wordlock_sweep_20261130_lengths_d2c/logs/d2c_%A_%a.log
# Length grid, LLaDA-8B. Task T = line T+1 of orchestration/tasks.txt: GEN SET SHARD NSHARDS [ARMS]. MODE=smoke runs 2 questions of line T into smoke_ records.
R=/home/indira.duisembayeva/projects/tfd-alignment/results/wordlock_sweep_20261130_lengths_d2c
PY=/home/indira.duisembayeva/venvs/regret_remasking/bin/python
export PATH=/home/indira.duisembayeva/tools/bwrap_env/bin:$PATH OMP_NUM_THREADS=1
export PYTHONPATH=/home/indira.duisembayeva/envs/d2c_tf:/home/indira.duisembayeva/envs/d2c:/home/indira.duisembayeva/tools/d2Cache
export MASK_TOKEN_ID=126336 EOS_TOKEN_ID=126081 PAD_TOKEN_ID=126081 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
hostname; echo "[job] mode=$MODE task=$SLURM_ARRAY_TASK_ID"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
cd $R/orchestration || exit 1
T=${SLURM_ARRAY_TASK_ID:-0}
read G S SH NS ARMS < <(sed -n "$((T+1))p" tasks.txt)
export SWEEP_GEN=$G
[ -n "$ARMS" ] && export D2C_ARMS=$ARMS
case "$MODE" in smoke) A="$S 0 1 SMOKE";; main) A="$S $SH $NS";; *) echo "MODE must be smoke or main"; exit 1;; esac
echo "[job] gen=$G run_d2c.py $A arms=${ARMS:-default} $(date -Is)"
$PY run_d2c.py $A || { echo "[job] FAILED $(date -Is)"; exit 1; }
echo "[job] done $(date -Is)"
