#!/bin/bash
# --------------------------------------------------------------------------------------------
# CODED WITH CLAUDE OPUS 5.5
# --------------------------------------------------------------------------------------------
# 9 array tasks = 3 scenarios (flat, ridge, datadep) x 3 settings:
#   iid     independent seed noise across trials, 3 seed replicates of the best trial (main result)
#   iid_R5  same with 5 replicates (more power for the interaction test)
#   crn     common seeds, noise correlated across nearby trials (sensitivity check; test is conservative)
# Each task runs 100 full nested CVs (5 outer folds x 40 TPE trials) and takes about 5-15 minutes
# on one CPU. Submit from the folder that contains hparam_instability_sim.py:
#     sbatch run_instability_sim.sbatch
# When all 9 tasks have finished, make the tables and figures (about 1 minute):
#     for c in iid iid_R5 crn; do python3 hparam_instability_sim.py --merge results_sim/$c; done
#SBATCH --account=e32998
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --array=0-8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --job-name=instability_sim
#SBATCH --output=instability_sim_%A_%a.out
#SBATCH --error=instability_sim_%A_%a.err

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

# One CPU per task: stop numpy/scipy from starting extra threads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SCENARIOS=(flat ridge datadep)
CONFIGS=(iid iid_R5 crn)
LENGTHS=(0 0 0.1)
REPLICATES=(3 5 3)
SCENARIO=${SCENARIOS[$((SLURM_ARRAY_TASK_ID % 3))]}
C=$((SLURM_ARRAY_TASK_ID / 3))
CONFIG=${CONFIGS[$C]}
LENGTH=${LENGTHS[$C]}
R=${REPLICATES[$C]}

cd "$SLURM_SUBMIT_DIR"
echo "Task $SLURM_ARRAY_TASK_ID: scenario=$SCENARIO config=$CONFIG (noise length $LENGTH, $R replicates) | start $(date)"
python3 -c "import optuna, sklearn; print('optuna', optuna.__version__, '| sklearn', sklearn.__version__)"
python3 -u hparam_instability_sim.py --scenario "$SCENARIO" --repeats 100 \
    --noise_length "$LENGTH" --replicates "$R" --min_set 10 \
    --outdir "results_sim/${CONFIG}/${SCENARIO}"
echo "End: $(date)"
