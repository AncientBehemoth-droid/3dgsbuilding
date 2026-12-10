import os, json, numpy as np, torch
from PIL import Image
from .camera import Camera

class BuildingDataset:
    def __init__(self, root, split="train", downsample=1):
        self.root = root
        self.split = split
        with open(os.path.join(root, "poses.json")) as f:
            self.poses = json.load(f)
        with open(os.path.join(root, "split.json")) as f:
            sd = json.load(f)
        idxs = sd[split]
        self.cameras = [self._load_camera(self.poses[i], downsample) for i in idxs]
        self.points = np.load(os.path.join(root, "points3d.npz"))

    def _load_camera(self, p, ds):
        img = Image.open(os.path.join(self.root, "images", p["image"])).convert("RGB")
        W, H = img.size
        if ds > 1:
            img = img.resize((W // ds, H // ds), Image.LANCZOS)
            W, H = img.size
        arr = torch.from_numpy(np.array(img)).float().permute(2, 0, 1) / 255.0
        R = torch.tensor(p["R"], dtype=torch.float32)
        T = torch.tensor(p["T"], dtype=torch.float32)
        fx, fy = p["fx"] / ds, p["fy"] / ds
        FoVx = 2 * np.arctan(W / (2 * fx))
        FoVy = 2 * np.arctan(H / (2 * fy))
        return Camera(R, T, FoVx, FoVy, W, H, p["image"], image=arr)

    def __len__(self): return len(self.cameras)
    def __getitem__(self, i): return self.cameras[i]

    def load_point_cloud(self, device="cuda"):
        xyz = torch.tensor(self.points["xyz"], dtype=torch.float32, device=device)
        rgb = torch.tensor(self.points["rgb"], dtype=torch.float32, device=device) / 255.0
        return xyz, rgb

    def scene_extent(self):
        xyz = torch.tensor(self.points["xyz"], dtype=torch.float32)
        return (xyz.max(0).values - xyz.min(0).values).max().item()