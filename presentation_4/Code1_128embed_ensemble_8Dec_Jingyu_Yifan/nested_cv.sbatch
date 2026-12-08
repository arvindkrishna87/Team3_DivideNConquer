#!/bin/bash
# Nested CV: one array task per outer test group (A-E).
#
# Baseline, embed_dim 512:
#   sbatch nested_cv.sbatch
#
# Reduced width, embed_dim 128 (separate output directory, new Optuna search):
#   sbatch --job-name=NESTED_CV_128 --export=ALL,EMBED_DIM=128,OUTPUT_DIR=nested_cv_runs_embed128 nested_cv.sbatch
#
# Rerun after a time-limit kill with the same EMBED_DIM and OUTPUT_DIR.
# Finished trials are kept; an interrupted trial is rerun with the same settings.
#SBATCH --account=e32998
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=NESTED_CV
#SBATCH --output=/home/cny2467/Presentation4_base_code/logs/%x_%A_%a.out
#SBATCH --error=/home/cny2467/Presentation4_base_code/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jingyuhuo2028@u.northwestern.edu

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

EMBED_DIM=${EMBED_DIM:-512}
OUTPUT_DIR=${OUTPUT_DIR:-nested_cv_runs_baseline}

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "embed_dim=${EMBED_DIM} output_dir=${OUTPUT_DIR}"

cd /home/cny2467/Presentation4_base_code || exit 1

FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

python3 -u nested_cv.py \
    --outer_fold all \
    --embed_dim "$EMBED_DIM" \
    --groups_npz nested_groups.npz \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir "$OUTPUT_DIR" \
    --n_trials 40 \
    --sobol_startup_trials 16 \
    --epochs 30 \
    --batch_size 1 \
    --num_workers 0 \
    --per_slice_cap 500 \
    --max_slices_per_stain 5 \
    --seed 42

python3 -u plot_deviation.py --run_dir "$OUTPUT_DIR"

echo "End time: $(date)"
