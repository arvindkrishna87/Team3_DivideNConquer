#!/bin/bash
# Test B: UNI2 features from each patch at its original size. Each array task encodes every 4th patch.
# Rerunning skips patches already saved.
#SBATCH --account=e32998
#SBATCH --partition=normal
#SBATCH --time=48:00:00
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=UNI2_NATIVE_embed
#SBATCH --output=new_embeddings_%A_%a.out
#SBATCH --error=new_embeddings_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=krish@northwestern.edu

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1

cd /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code
python3 precompute_pooled_features.py \
    --encoder uni2 --uni2_native_size \
    --device cpu \
    --patches_dir /projects/e32998/patch_images \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --batch_size 64 --num_workers 2 \
    --num_shards 4 --shard_index "$SLURM_ARRAY_TASK_ID" --log_every 20
