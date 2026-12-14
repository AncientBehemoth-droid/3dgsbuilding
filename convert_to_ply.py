#!/usr/bin/env python3
"""
Convert a gaussians.pt checkpoint (from the building_gs pipeline)
into a standard 3D Gaussian Splatting PLY file.
"""

import sys
import torch
import numpy as np
from pathlib import Path


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def write_ply(path, means, scales, quats, opacities, sh_dc):
    """
    Write a minimal but compatible 3DGS PLY.
    scales and opacities are stored in log/logit space in the checkpoint;
    we convert them to the linear values expected by most viewers.
    """
    means = means.cpu().numpy().astype(np.float32)
    scales = torch.exp(scales).cpu().numpy().astype(np.float32)
    quats = quats.cpu().numpy().astype(np.float32)
    opacities = sigmoid(opacities.cpu().numpy()).astype(np.float32)
    colors = torch.sigmoid(sh_dc).cpu().numpy().astype(np.float32)

    # Subsample ALL arrays the same way
    step = 4
    means = means[::step]
    scales = scales[::step]
    quats = quats[::step]
    opacities = opacities[::step]
    colors = colors[::step]

    # Normalize quaternions (after subsampling)
    quats = quats / (np.linalg.norm(quats, axis=1, keepdims=True) + 1e-8)

    N = means.shape[0]
    print(f"Writing {N} Gaussians to {path}")

    # PLY header (compatible with SuperSplat / most 3DGS viewers)
    header = f"""ply
format binary_little_endian 1.0
element vertex {N}
property float x
property float y
property float z
property float nx
property float ny
property float nz
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
"""

    # Dummy normals
    normals = np.zeros((N, 3), dtype=np.float32)

    # Pack data
    # Many viewers expect opacity in logit space and scales in log space,
    # but SuperSplat and several others also accept the activated values.
    # We write the activated (linear) versions for maximum compatibility.
    data = np.concatenate([
        means,                          # x y z
        normals,                        # nx ny nz
        colors,                         # f_dc_0/1/2
        opacities[:, None],             # opacity
        scales,                         # scale_0/1/2
        quats,                          # rot_0/1/2/3 (w x y z)
    ], axis=1).astype(np.float32)

    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())

    print("Done.")


def main():
    if len(sys.argv) != 3:
        print("Usage: python convert_to_ply.py gaussians.pt output.ply")
        sys.exit(1)

    ckpt_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    print(f"Loading {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    means = ckpt["means"]
    scales = ckpt["scales"]
    quats = ckpt["quats"]
    opacities = ckpt["opacities"]
    sh_dc = ckpt["sh_dc"]

    write_ply(out_path, means, scales, quats, opacities, sh_dc)


if __name__ == "__main__":
    main()