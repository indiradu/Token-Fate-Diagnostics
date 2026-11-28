#!/bin/bash
#SBATCH -J wllongd
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=08:00:00
#SBATCH --propagate=NONE
#SBATCH -o /home/indira.duisembayeva/projects/tfd-alignment/results/wordlock_sweep_20261127_long_d2c/logs/d2c_%A_%a.log
# Long-sequence d2Cache arms, LLaDA-8B, 1024 answer tokens (GSM8K-held 512). MODE=smoke: task 0 = he164, task 1 = gsm_held, 2 questions each.
# MODE=main: tasks 0-3 he164 (4 shards), 4-6 math108 (3), 7-10 kod_held (4), 11 gsm_held (1).
R=/home/indira.duisembayeva/projects/tfd-alignment/results/wordlock_sweep_20261127_long_d2c
PY=/home/indira.duisembayeva/venvs/regret_remasking/bin/python
export PATH=/home/indira.duisembayeva/tools/bwrap_env/bin:$PATH OMP_NUM_THREADS=1
export PYTHONPATH=/home/indira.duisembayeva/envs/d2c_tf:/home/indira.duisembayeva/envs/d2c:/home/indira.duisembayeva/tools/d2Cache
export MASK_TOKEN_ID=126336 EOS_TOKEN_ID=126081 PAD_TOKEN_ID=126081 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export D2C_ARMS=${D2C_ARMS:-d2c:Conf-0.9,d2c:KLASS,d2c:EB-Sampler,d2c:WINO}          # d2c:PC-Sampler (one word per call, ~300 s per 1024-token question) runs only when D2C_ARMS names it
hostname; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
cd $R/orchestration || exit 1
T=${SLURM_ARRAY_TASK_ID:-0}
export SWEEP_GEN=1024
case "$MODE" in
  smoke) if [ "$T" = 0 ]; then A="he164 0 1 SMOKE"; else A="gsm_held 0 1 SMOKE"; export SWEEP_GEN=512; fi ;;
  main)  if [ "$T" -lt 4 ]; then A="he164 $T 4"; elif [ "$T" -lt 7 ]; then A="math108 $((T-4)) 3"; elif [ "$T" -lt 11 ]; then A="kod_held $((T-7)) 4"; else A="gsm_held 0 1"; export SWEEP_GEN=512; fi ;;
  *) echo "MODE must be smoke or main"; exit 1 ;;
esac
echo "[job] run_d2c.py $A $(date -Is)"
$PY run_d2c.py $A || { echo "[job] FAILED $(date -Is)"; exit 1; }
echo "[job] done $(date -Is)"
