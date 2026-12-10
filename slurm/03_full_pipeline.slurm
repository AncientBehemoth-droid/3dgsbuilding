#!/bin/bash
#SBATCH --job-name=3dgs-full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=/data/scratch/%u/3dgs-buildings-data/logs/full_%x_%j.out

set -euo pipefail

module load cuda/11.8 cudnn/8.9.2 ffmpeg colmap python/3.11.7
source ~/.bashrc
# conda activate 3dgs

SCENE="${1:?usage: sbatch 03_full_pipeline.slurm <scene_name>}"
DATA=/data/scratch/$USER/3dgs-buildings-data
CODE=$HOME/3dgs-buildings
mkdir -p $DATA/logs

echo "=== scene: $SCENE ==="
echo "start: $(date)"

# 1. frames
python $CODE/scripts/extract_frames.py \
    --video $DATA/raw/${SCENE}.mp4 \
    --out   $DATA/frames/${SCENE} \
    --fps 2 --max_side 1600

# 2. COLMAP (feature/mapper/undistort/dense) → scene_root
python $CODE/preprocess.py \
    --images $DATA/frames/${SCENE} \
    --out    $DATA/scenes/${SCENE} \
    --run-colmap --matcher sequential \
    --work-dir $DATA/colmap_work/${SCENE}

# 3. sanity check
python $CODE/check_scene.py $DATA/scenes/${SCENE}

# 4. train
python $CODE/train.py \
    --data $DATA/scenes/${SCENE} \
    --out  $DATA/runs/${SCENE} \
    --iters 30000 --max-gaussians 5000000

# 5. render eval views
python $CODE/scripts/render_views.py \
    --scene $DATA/scenes/${SCENE} \
    --ply   $DATA/runs/${SCENE}/splat.ply \
    --out   $DATA/runs/${SCENE}/renders

echo "done: $(date)"
echo "result: $DATA/runs/${SCENE}/splat.ply"