"""scene_root → splat.ply. See README for usage."""
import argparse, json, os
from pathlib import Path
import torch, numpy as np
from plyfile import PlyData, PlyElement

from gaussbuild.dataset import BuildingDataset
from gaussbuild.gaussians import GaussianModel
from gaussbuild.trainer import Trainer

def default_cfg(device):
    return {
        "device": device,
        "white_bg": False,
        "lr": {"xyz": 1.6e-4, "f_dc": 2.5e-3, "f_rest": 2.5e-3 / 20,
               "opacity": 5e-2, "scaling": 5e-3, "rotation": 1e-3},
        "lambda_dssim": 0.2,
        "densify_from": 500,
        "densify_until": 15000,
        "grad_threshold": 2e-4,
        "min_opacity": 0.005,
        "opacity_reset_every": 3000,
        "sh_warmup_every": 1000,
        "max_gaussians": 5_000_000,
    }

def save_ply(model, path):
    xyz = model._xyz.detach().cpu().numpy()
    normals = np.zeros_like(xyz)
    f_dc = model._features_dc.detach().cpu().numpy().reshape(-1, 3)
    f_rest = model._features_rest.detach().cpu().numpy().reshape(-1, 45)
    op = model._opacity.detach().cpu().numpy()
    sc = model._scaling.detach().cpu().numpy()
    ro = model._rotation.detach().cpu().numpy()

    dtype = [("x","f4"),("y","f4"),("z","f4"),
             ("nx","f4"),("ny","f4"),("nz","f4")]
    for i in range(3):  dtype.append((f"f_dc_{i}", "f4"))
    for i in range(45): dtype.append((f"f_rest_{i}", "f4"))
    dtype.append(("opacity","f4"))
    for i in range(3):  dtype.append((f"scale_{i}", "f4"))
    for i in range(4):  dtype.append((f"rot_{i}", "f4"))

    attrs = np.concatenate([xyz, normals, f_dc, f_rest, op, sc, ro], axis=1)
    el = np.empty(xyz.shape[0], dtype=dtype)
    el[:] = list(map(tuple, attrs))
    PlyData([PlyElement.describe(el, "vertex")]).write(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-gaussians", type=int, default=5_000_000)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = default_cfg(a.device)
    cfg["max_gaussians"] = a.max_gaussians

    train_ds = BuildingDataset(a.data, split="train")
    test_ds  = BuildingDataset(a.data, split="test")

    model = GaussianModel(sh_degree=3, device=a.device)
    xyz, rgb = train_ds.load_point_cloud(a.device)
    print(f"init from {xyz.shape[0]} points")
    model.init_from_points(xyz, rgb)

    trainer = Trainer(model, train_ds, test_ds, cfg)
    trainer.train(total_iters=a.iters)

    metrics = trainer.evaluate()
    save_ply(model, out / "splat.ply")
    (out / "eval.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {out/'splat.ply'}  "
          f"({model._xyz.shape[0]} Gaussians)")

if __name__ == "__main__":
    main()