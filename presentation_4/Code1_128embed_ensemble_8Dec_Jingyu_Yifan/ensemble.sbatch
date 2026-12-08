#!/bin/bash
# Retrain the four inner models for both finished runs, one after the other.
#SBATCH --account=e32998
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=ENSEMBLE
#SBATCH --output=/home/cny2467/Presentation4_base_code/logs/%x_%j.out
#SBATCH --error=/home/cny2467/Presentation4_base_code/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jingyuhuo2028@u.northwestern.edu

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

cd /home/cny2467/Presentation4_base_code || exit 1

echo "Start time: $(date)"
echo "Host: $(hostname)"

COMMON=(
    --groups_npz nested_groups.npz
    --embeddings_dir /projects/e32998/patch_embeddings
    --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv
    --patches_dir /projects/e32998/patch_images
    --num_workers 0
    --per_slice_cap 500
    --max_slices_per_stain 5
    --seed 42
)

python3 -u ensemble_inner.py --run_dir nested_cv_runs_baseline "${COMMON[@]}"
python3 -u ensemble_inner.py --run_dir nested_cv_runs_embed128 "${COMMON[@]}"

echo "End time: $(date)"
