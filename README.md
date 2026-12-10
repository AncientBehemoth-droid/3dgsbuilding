# 3DGS Building Pipeline

Video → COLMAP → 3D Gaussian Splatting → splat.ply

## Install (Oscar)

    module load cuda/11.8 cudnn/8.9.2 ffmpeg colmap python/3.11.7
    cd 3dgs-buildings
    pip install --user -r requirements.txt
    pip install --user -e .

`diff-gaussian-rasterization` must be built against the loaded CUDA — see
setup.py notes. On Oscar load `cuda/11.8` first.

## One-shot run on Oscar

    sbatch slurm/03_full_pipeline.slurm building_01

Expected: `runs/building_01/splat.ply`.

## Manual run

    python scripts/extract_frames.py --video raw/building_01.mp4 --out frames/building_01 --fps 2
    python preprocess.py --images frames/building_01 --out scenes/building_01 \
        --run-colmap --matcher sequential --work-dir colmap_work/building_01
    python check_scene.py scenes/building_01
    python train.py --data scenes/building_01 --out runs/building_01 --iters 30000

## Requirements

- COLMAP ≥ 3.8 (apt or module)
- CUDA ≥ 11.7 + PyTorch ≥ 2.0
- ~16 GB GPU for default settings (A100/6000 Ada ideal)
- For smaller GPUs, reduce `max_gaussians` in `train.py` (5M → 2M)
