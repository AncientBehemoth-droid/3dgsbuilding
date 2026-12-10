"""
preprocess.py

  A) Convert existing COLMAP sparse:
       python preprocess.py --colmap sparse/0 --images imgs --out scene
  B) Convert COLMAP dense (sparse + fused.ply + undistorted images):
       python preprocess.py --colmap dense/sparse --images dense/images --dense-dir dense --out scene
  C) Run COLMAP end-to-end (feature → mapper → undistort → dense MVS):
       python preprocess.py --images frames --out scene --run-colmap --work-dir work

Output scene/:
  images/  poses.json  points3d.npz  split.json
"""
import argparse, os, json, shutil, struct, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

# --- minimal COLMAP binary readers (copied verbatim from 3DGS reference) ---
def read_next_bytes(fid, num_bytes, fmt, endian="<"):
    return struct.unpack(endian + fmt, fid.read(num_bytes))

def read_cameras_binary(path):
    cams = {}
    with open(path, "rb") as fid:
        n = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(n):
            cid, mid, w, h = read_next_bytes(fid, 24, "iiQQ")
            npar = {0:3,1:4,2:4,3:5,4:8,5:8,6:12,7:5,8:4,9:5,10:12}[mid]
            params = read_next_bytes(fid, 8*npar, "d"*npar)
            cams[cid] = {"id": cid, "model_id": mid, "width": w, "height": h,
                         "params": np.array(params)}
    return cams

def read_images_binary(path):
    imgs = {}
    with open(path, "rb") as fid:
        n = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(n):
            props = read_next_bytes(fid, 64, "idddddddi")
            iid, qw, qx, qy, qz, tx, ty, tz, cid = props
            name = ""
            c = fid.read(1)
            while c != b"\x00":
                name += c.decode("utf-8"); c = fid.read(1)
            npts = read_next_bytes(fid, 8, "Q")[0]
            fid.seek(npts * 24, 1)  # (x,y,id) = 8+8+8
            imgs[iid] = {"id": iid, "name": name,
                         "qvec": np.array([qw,qx,qy,qz]),
                         "tvec": np.array([tx,ty,tz]), "camera_id": cid}
    return imgs

def read_points3d_binary(path):
    xyz, rgb = [], []
    with open(path, "rb") as fid:
        n = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(n):
            p = read_next_bytes(fid, 43, "QdddBBBd")
            xyz.append((p[1], p[2], p[3])); rgb.append((p[4], p[5], p[6]))
            tl = read_next_bytes(fid, 8, "Q")[0]
            fid.seek(8 * tl, 1)
    return np.array(xyz, np.float32), np.array(rgb, np.uint8)

def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1-2*y*y-2*z*z, 2*x*y-2*w*z,   2*x*z+2*w*y],
        [2*x*y+2*w*z,   1-2*x*x-2*z*z, 2*y*z-2*w*x],
        [2*x*z-2*w*y,   2*y*z+2*w*x,   1-2*x*x-2*y*y]])

def read_ply_xyz_rgb(path):
    from plyfile import PlyData
    v = PlyData.read(str(path))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    rgb = (np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)
           if "red" in v.data.dtype.names else np.full_like(xyz, 128, np.uint8))
    return xyz, rgb

# --- writing the scene format ---
def write_scene(out_dir, images_dir, cam_by_name, xyz, rgb, test_frac=0.1, seed=0):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    names = sorted(cam_by_name)
    for name in names:
        dst = out / "images" / name
        if dst.exists() or dst.is_symlink():
            continue
        try:
            os.symlink(Path(images_dir, name).resolve(), dst)
        except OSError:
            shutil.copy2(Path(images_dir, name), dst)

    poses = []
    for name in names:
        c = cam_by_name[name]
        poses.append({"image": name,
                      "R": c["R"].tolist(), "T": c["T"].tolist(),
                      "fx": float(c["fx"]), "fy": float(c["fy"]),
                      "cx": float(c.get("cx", 0.0)), "cy": float(c.get("cy", 0.0))})
    (out / "poses.json").write_text(json.dumps(poses, indent=2))
    np.savez(out / "points3d.npz", xyz=xyz.astype(np.float32),
             rgb=rgb.astype(np.uint8))

    rng = np.random.default_rng(seed); idx = np.arange(len(names)); rng.shuffle(idx)
    n_test = max(1, int(round(len(names) * test_frac)))
    test = sorted(idx[:n_test].tolist()); train = sorted(idx[n_test:].tolist())
    (out / "split.json").write_text(json.dumps({"train": train, "test": test}, indent=2))
    print(f"wrote {len(names)} cameras, {len(xyz)} points → {out} "
          f"(train={len(train)}, test={len(test)})")

def convert_colmap(colmap_dir, images_dir, out_dir, xyz=None, rgb=None):
    colmap_dir = Path(colmap_dir)
    cams = read_cameras_binary(str(colmap_dir / "cameras.bin"))
    imgs = read_images_binary(str(colmap_dir / "images.bin"))
    any_img = Image.open(Path(images_dir, next(iter(imgs.values()))["name"]))
    rw, rh = any_img.size

    cam_by_name = {}
    for im in imgs.values():
        cam = cams[im["camera_id"]]
        W, H = cam["width"], cam["height"]
        if cam["model_id"] == 1:                 # PINHOLE
            fx, fy, cx, cy = cam["params"]
        elif cam["model_id"] == 0:               # SIMPLE_PINHOLE
            f, cx, cy = cam["params"]; fx = fy = f
        else:
            fx, fy, cx, cy = cam["params"][:4]
            print(f"[warn] camera {im['camera_id']} has distortion model "
                  f"{cam['model_id']} — undistort first for best results")
        if (rw, rh) != (W, H):
            sx, sy = rw / W, rh / H
            fx, fy, cx, cy = fx*sx, fy*sy, cx*sx, cy*sy
        cam_by_name[im["name"]] = {
            "R": qvec2rotmat(im["qvec"]), "T": im["tvec"],
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        }
    if xyz is None:
        xyz, rgb = read_points3d_binary(str(colmap_dir / "points3D.bin"))
    write_scene(out_dir, images_dir, cam_by_name, xyz, rgb)

def run_colmap(images_dir, work_dir, matcher="sequential"):
    work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
    (work / "sparse").mkdir(exist_ok=True); (work / "dense").mkdir(exist_ok=True)
    db = str(work / "database.db")
    if Path(db).exists(): Path(db).unlink()

    def run(cmd):
        print("[colmap]", " ".join(cmd)); subprocess.run(cmd, check=True)

    run(["colmap", "feature_extractor", "--database_path", db,
         "--image_path", str(images_dir),
         "--ImageReader.single_camera", "1",
         "--ImageReader.camera_model", "OPENCV",
         "--SiftExtraction.use_gpu", "1"])

    if matcher == "exhaustive":
        run(["colmap", "exhaustive_matcher", "--database_path", db,
             "--SiftMatching.use_gpu", "1"])
    else:
        run(["colmap", "sequential_matcher", "--database_path", db,
             "--SequentialMatching.overlap", "10",
             "--SiftMatching.use_gpu", "1"])

    run(["colmap", "mapper", "--database_path", db,
         "--image_path", str(images_dir),
         "--output_path", str(work / "sparse"),
         "--Mapper.ba_global_function_tolerance=0.000001"])

    candidates = [d for d in (work/"sparse").iterdir() if (d/"images.bin").exists()]
    if not candidates:
        raise RuntimeError("COLMAP produced no sparse reconstruction")
    sparse0 = max(candidates, key=lambda d: len(read_images_binary(str(d/"images.bin"))))
    print(f"[colmap] using {sparse0} "
          f"({len(read_images_binary(str(sparse0/'images.bin')))} images)")

    run(["colmap", "image_undistorter",
         "--image_path", str(images_dir), "--input_path", str(sparse0),
         "--output_path", str(work / "dense"), "--output_type", "COLMAP",
         "--max_image_size", "2000"])
    run(["colmap", "patch_match_stereo",
         "--workspace_path", str(work / "dense"),
         "--workspace_format", "COLMAP",
         "--PatchMatchStereo.geom_consistency", "true"])
    run(["colmap", "stereo_fusion",
         "--workspace_path", str(work / "dense"),
         "--workspace_format", "COLMAP",
         "--input_type", "geometric",
         "--output_path", str(work / "dense" / "fused.ply")])
    return str(work/"dense"/"sparse"), str(work/"dense"/"images"), str(work/"dense")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--colmap")
    ap.add_argument("--dense-dir")
    ap.add_argument("--run-colmap", action="store_true")
    ap.add_argument("--work-dir")
    ap.add_argument("--matcher", default="sequential",
                    choices=["sequential", "exhaustive"])
    a = ap.parse_args()

    if a.run_colmap:
        work = a.work_dir or (a.out + "_colmap")
        sparse, undist, dense = run_colmap(a.images, work, a.matcher)
        xyz, rgb = read_ply_xyz_rgb(Path(dense) / "fused.ply")
        convert_colmap(sparse, undist, a.out, xyz, rgb)
    elif a.colmap:
        if a.dense_dir and (Path(a.dense_dir) / "fused.ply").exists():
            xyz, rgb = read_ply_xyz_rgb(Path(a.dense_dir) / "fused.ply")
            convert_colmap(a.colmap, a.images, a.out, xyz, rgb)
        else:
            convert_colmap(a.colmap, a.images, a.out)
    else:
        ap.error("provide --colmap or --run-colmap")

if __name__ == "__main__":
    main()