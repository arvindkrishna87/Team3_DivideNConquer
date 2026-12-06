#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=long
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-4
#SBATCH --job-name=STAIN_FIXED
#SBATCH --output=/home/%u/presentation_4/base_code/logs/%x_%A_%a.out
#SBATCH --error=/home/%u/presentation_4/base_code/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=taylormassey2027@u.northwestern.edu

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Start time: $(date)"
echo "Host: $(hostname)"

cd /home/$USER/presentation_4/base_code || exit 1

FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

EXTRA=""
if [ "${SMOKE:-0}" = "1" ]; then EXTRA="--smoke"; fi

python3 -u taylor_train_fixed_folds.py \
    --outer_fold "$OUTER" \
    --groups_npz nested_groups.npz \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir stain_runs \
    --per_slice_cap 500 \
    --max_slices_per_stain 5 \
    --num_workers 2 \
    --seed 42 $EXTRA

echo "End time: $(date)"
