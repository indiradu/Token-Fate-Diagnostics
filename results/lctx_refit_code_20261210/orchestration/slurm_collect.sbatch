#!/bin/bash
#SBATCH -J f3code
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=04:00:00
#SBATCH --propagate=NONE
#SBATCH -o /home/indira.duisembayeva/projects/tfd-alignment/results/lctx_refit_code_20261210/logs/slurm_collect_%j.log
# One job: R0 + the G1 traces of the new questions (collect_traces.py), then the fit on the node (fit_refit.py: R1, then Lctx-F3code). Exit != 0 if either fails.
# Before submitting (login node): python3 orchestration/fetch_math_train.py; <venv python> orchestration/build_split.py <excluded list>; PREREGISTERED.md sent to the collaborator.
R=/home/indira.duisembayeva/projects/tfd-alignment/results/lctx_refit_code_20261210
PY=/home/indira.duisembayeva/venvs/regret_remasking/bin/python
export OMP_NUM_THREADS=4
hostname; echo "[job] ulimit_v=$(ulimit -v)"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
cd $R/orchestration || exit 1
echo "[collect] $(date -Is)"; $PY collect_traces.py || { echo "[collect] FAILED"; exit 1; }
echo "[fit] $(date -Is)";     $PY fit_refit.py      || { echo "[fit] FAILED"; exit 1; }
echo "[done] $(date -Is)"
