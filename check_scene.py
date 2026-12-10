"""Validate a scene_root before training. Catches 80% of preprocessing bugs."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--strict", action="store_true",
                    help="fail on warnings too")
    a = ap.parse_args()

    root = Path(a.scene)
    problems, warnings = [], []

    for f in ["poses.json", "points3d.npz", "split.json"]:
        if not (root / f).exists():
            problems.append(f"missing {f}")
    if problems:
        print("\n".join(problems)); sys.exit(1)

    poses = json.loads((root / "poses.json").read_text())
    split = json.loads((root / "split.json").read_text())
    pts = np.load(root / "points3d.npz")
    xyz, rgb = pts["xyz"], pts["rgb"]

    n = len(poses)
    print(f"cameras:  {n}  (train {len(split['train'])}, test {len(split['test'])})")
    print(f"points:   {xyz.shape[0]}")
    print(f"pts range: {xyz.min(0).round(2)} .. {xyz.max(0).round(2)} "
          f"(extent {(xyz.max(0)-xyz.min(0)).max():.2f} m)")

    if n < 20:
        problems.append(f"only {n} cameras — need ≥ 20 for a useful reconstruction")
    if xyz.shape[0] < 5000:
        warnings.append(f"only {xyz.shape[0]} points — expect poor facades")
    if xyz.shape[0] < 500:
        problems.append(f"only {xyz.shape[0]} points — degenerate")

    # per-image checks
    for i, p in enumerate(poses):
        ip = root / "images" / p["image"]
        if not ip.exists():
            problems.append(f"missing image {p['image']}"); continue
        im = Image.open(ip)
        w, h = im.size
        fx, fy = p["fx"], p["fy"]
        fovx = 2 * np.arctan(w / (2 * fx))
        fovy = 2 * np.arctan(h / (2 * fy))
        if not (0.2 < fovx < 2.5):
            warnings.append(f"{p['image']}: FoVx={np.degrees(fovx):.1f}° is unusual")
        if not (0.2 < fovy < 2.5):
            warnings.append(f"{p['image']}: FoVy={np.degrees(fovy):.1f}° is unusual")

    # trajectory sanity: consecutive centers should be within a few scene extents
    import numpy as _np
    centers = []
    for p in poses:
        R = _np.array(p["R"]); T = _np.array(p["T"])
        centers.append(-R.T @ T)
    centers = _np.array(centers)
    jumps = _np.linalg.norm(_np.diff(centers, axis=0), axis=1)
    med = _np.median(jumps) if len(jumps) else 0
    if med == 0:
        warnings.append("all camera centers identical — bad poses?")
    else:
        outliers = (jumps > 10 * med).sum()
        if outliers > 0:
            warnings.append(f"{outliers} camera-center jumps > 10× median "
                            f"— possible reconstruction splits")

    # test set with very-close train neighbors inflates PSNR
    print("note: split.json is randomly sampled; PSNR will be optimistic on video data")
    print(f"\nwarnings: {len(warnings)}, problems: {len(problems)}")
    for w in warnings: print(f"  WARN  {w}")
    for p in problems: print(f"  FAIL  {p}")
    if problems or (a.strict and warnings):
        sys.exit(1)
    print("OK")

if __name__ == "__main__":
    main()