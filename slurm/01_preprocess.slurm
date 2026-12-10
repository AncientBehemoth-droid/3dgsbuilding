#!/bin/bash
#SBATCH --job-name=3dgs-pre
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/data/scratch/%u/3dgs-buildings-data/logs/pre_%x_%j.out

set -euo pipefail

module load cuda/11.8 cudnn/8.9.2 ffmpeg colmap python/3.11.7
source ~/.bashrc
# if you use a conda env, uncomment:
# conda activate 3dgs

SCENE="${1:?usage: sbatch 01_preprocess.slurm <scene_name>}"
DATA=/data/scratch/$USER/3dgs-buildings-data
ROOT=$DATA
CODE=$HOME/3dgs-buildings

mkdir -p $ROOT/logs

python $CODE/scripts/extract_frames.py \
    --video $ROOT/raw/${SCENE}.mp4 \
    --out   $ROOT/frames/${SCENE} \
    --fps 2 --max_side 1600

python $CODE/preprocess.py \
    --images $ROOT/frames/${SCENE} \
    --out    $ROOT/scenes/${SCENE} \
    --run-colmap \
    --matcher sequential \
    --work-dir $ROOT/colmap_work/${SCENE}

python $CODE/check_scene.py $ROOT/scenes/${SCENE}