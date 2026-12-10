"""Render held-out views from a trained splat.ply + its scene_root."""
import argparse, os, sys
from pathlib import Path
import torch, numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaussbuild.dataset import BuildingDataset
from gaussbuild.renderer import render
from gaussbuild.gaussians import GaussianModel
from gaussbuild.metrics import psnr, ssim

def load_ply_to_model(ply_path, model, device):
    from plyfile import PlyData
    v = PlyData.read(str(ply_path))["vertex"]
    n = len(v["x"])
    def col(*names):
        return torch.tensor(np.stack([v[k] for k in names], 1),
                            dtype=torch.float32, device=device)
    model._xyz = torch.nn.Parameter(col("x","y","z"))
    dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], 1)
    rest = np.stack([v[f"f_rest_{i}"] for i in range(45)], 1).reshape(n, 15, 3)
    model._features_dc = torch.nn.Parameter(
        torch.tensor(dc, dtype=torch.float32, device=device).unsqueeze(1))
    model._features_rest = torch.nn.Parameter(
        torch.tensor(rest, dtype=torch.float32, device=device))
    model._opacity = torch.nn.Parameter(col("opacity"))
    model._scaling = torch.nn.Parameter(col("scale_0","scale_1","scale_2"))
    model._rotation = torch.nn.Parameter(col("rot_0","rot_1","rot_2","rot_3"))
    model.max_radii2D = torch.zeros(n, device=device)
    model.active_sh_degree = 3

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ds = BuildingDataset(a.scene, split=a.split)
    model = GaussianModel(device=a.device)
    load_ply_to_model(a.ply, model, a.device)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device=a.device)

    ps, ss = [], []
    with torch.no_grad():
        for i, cam in enumerate(ds.cameras):
            cam = cam.to(a.device)
            r = render(cam, model, bg, sh_degree=3)["render"].clamp(0, 1)
            Image.fromarray((r.permute(1,2,0).cpu().numpy()*255).astype(np.uint8)) \
                 .save(out / f"{cam.image_name}")
            if cam.image is not None:
                ps.append(psnr(r, cam.image)); ss.append(ssim(r, cam.image))
    if ps:
        print(f"rendered {len(ps)} views  PSNR {np.mean(ps):.3f}  SSIM {np.mean(ss):.4f}")

if __name__ == "__main__":
    main()