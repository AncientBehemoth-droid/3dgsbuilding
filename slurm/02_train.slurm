#!/bin/bash
#SBATCH --job-name=3dgs-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data/scratch/%u/3dgs-buildings-data/logs/train_%x_%j.out

set -euo pipefail

module load cuda/11.8 cudnn/8.9.2 python/3.11.7
source ~/.bashrc
# conda activate 3dgs

SCENE="${1:?usage: sbatch 02_train.slurm <scene_name>}"
DATA=/data/scratch/$USER/3dgs-buildings-data
CODE=$HOME/3dgs-buildings

mkdir -p $DATA/runs/${SCENE}

python $CODE/train.py \
    --data $DATA/scenes/${SCENE} \
    --out  $DATA/runs/${SCENE} \
    --iters 30000 \
    --max-gaussians 5000000

python $CODE/scripts/render_views.py \
    --scene $DATA/scenes/${SCENE} \
    --ply   $DATA/runs/${SCENE}/splat.ply \
    --out   $DATA/runs/${SCENE}/renders