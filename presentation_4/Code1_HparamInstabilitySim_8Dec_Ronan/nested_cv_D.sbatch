#!/bin/bash
# Presentation 4, Analysts choice 2: nested CV at patch embedding length D = 512 (baseline)
# and D = 128. Array task 0 runs D = 512, task 1 runs D = 128. Each task runs the five
# outer folds (A-E) as five parallel processes sharing one GPU; each fold has its own log.
# Everything except --embed_dim and --output_dir is as in nested_cv.sbatch.
#
# Before submitting (replace netid):
#   mkdir -p /home/netid/Presentation4_base_code/logs
#   sbatch nested_cv_D.sbatch
#
# Resume after a time-limit kill: submit again with the same settings. Finished trials are
# kept and an interrupted trial reruns with the same parameters.
# To use fewer trials (same for both widths), change N_TRIALS below and resubmit.
#SBATCH --account=e32998
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --array=0-1
#SBATCH --job-name=NESTED_CV_D
#SBATCH --output=/home/netid/Presentation4_base_code/logs/%x_%A_%a.out
#SBATCH --error=/home/netid/Presentation4_base_code/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=your-email@northwestern.edu

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

# Five processes share 16 CPUs: keep each one's math threads small.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

WIDTHS=(512 128)
WIDTH=${WIDTHS[$SLURM_ARRAY_TASK_ID]}
OUT=nested_cv_runs_D${WIDTH}
N_TRIALS=40

cd /home/netid/Presentation4_base_code || exit 1
mkdir -p logs

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | D = ${WIDTH} | output ${OUT} | trials ${N_TRIALS}"
echo "Start time: $(date)"
echo "Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch; from utils import get_device; print('cuda available:', torch.cuda.is_available(), '| device used:', get_device())"

for OUTER in A B C D E; do
    python3 -u nested_cv.py \
        --outer_fold "$OUTER" \
        --embed_dim "$WIDTH" \
        --groups_npz nested_splits/nested_groups.npz \
        --embeddings_dir /projects/e32998/patch_embeddings \
        --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv \
        --patches_dir /projects/e32998/patch_images \
        --output_dir "$OUT" \
        --n_trials "$N_TRIALS" \
        --sobol_startup_trials 16 \
        --epochs 30 \
        --batch_size 1 \
        --num_workers 2 \
        --per_slice_cap 500 \
        --max_slices_per_stain 5 \
        --seed 42 \
        > "logs/D${WIDTH}_outer_${OUTER}.log" 2>&1 &
done
wait

# Pooled table once all five folds exist (each fold also tries this when it finishes).
python3 -c "import nested_cv; nested_cv.write_pooled_results('${OUT}')"
echo "End time: $(date)"
