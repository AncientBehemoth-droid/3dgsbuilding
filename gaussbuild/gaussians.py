import torch, torch.nn as nn

SH_DEG = 3
K = (SH_DEG + 1) ** 2

def inverse_sigmoid(x):
    return torch.log(x / (1 - x))

class GaussianModel(nn.Module):
    def __init__(self, sh_degree=SH_DEG, device="cuda"):
        super().__init__()
        self.sh_degree = sh_degree
        self.max_sh_degree = sh_degree
        self._xyz = nn.Parameter(torch.empty(0, 3, device=device))
        self._features_dc = nn.Parameter(torch.empty(0, 1, 3, device=device))
        self._features_rest = nn.Parameter(torch.empty(0, K - 1, 3, device=device))
        self._scaling = nn.Parameter(torch.empty(0, 3, device=device))
        self._rotation = nn.Parameter(torch.empty(0, 4, device=device))
        self._opacity = nn.Parameter(torch.empty(0, 1, device=device))
        self.active_sh_degree = 0
        self.max_radii2D = torch.empty(0, device=device)

    @property
    def get_scaling(self):   return torch.exp(self._scaling)
    @property
    def get_rotation(self):  return torch.nn.functional.normalize(self._rotation)
    @property
    def get_opacity(self):   return torch.sigmoid(self._opacity)
    @property
    def get_xyz(self):       return self._xyz

    def get_features(self):
        return torch.cat([self._features_dc, self._features_rest], dim=1)

    @torch.no_grad()
    def init_from_points(self, points, colors):
        N = points.shape[0]
        self._xyz = nn.Parameter(points.float())
        self._features_dc = nn.Parameter(
            ((colors.float() - 0.5) / 0.28209479177387814).unsqueeze(1)
        )
        self._features_rest = nn.Parameter(torch.zeros(N, K - 1, 3, device=points.device))

        from scipy.spatial import cKDTree
        tree = cKDTree(points.detach().cpu().numpy())
        d, _ = tree.query(points.detach().cpu().numpy(), k=4)
        dist = d[:, 1:].mean(axis=1)
        scales_init = torch.tensor(dist, device=points.device, dtype=torch.float32)
        self._scaling = nn.Parameter(torch.log(scales_init).unsqueeze(-1).repeat(1, 3))

        rot = torch.zeros(N, 4, device=points.device)
        rot[:, 0] = 1.0
        self._rotation = nn.Parameter(rot)
        self._opacity = nn.Parameter(
            inverse_sigmoid(0.1 * torch.ones(N, 1, device=points.device))
        )
        self.max_radii2D = torch.zeros(N, device=points.device)

    def training_setup(self, lr):
        return [
            {"params": [self._xyz],        "lr": lr["xyz"],     "name": "xyz"},
            {"params": [self._features_dc], "lr": lr["f_dc"],   "name": "f_dc"},
            {"params": [self._features_rest],"lr": lr["f_rest"], "name": "f_rest"},
            {"params": [self._opacity],    "lr": lr["opacity"], "name": "opacity"},
            {"params": [self._scaling],    "lr": lr["scaling"], "name": "scaling"},
            {"params": [self._rotation],   "lr": lr["rotation"],"name": "rotation"},
        ]

    @torch.no_grad()
    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init = self._xyz.shape[0]
        padded = torch.zeros(n_init, device=grads.device)
        padded[:grads.shape[0]] = grads.squeeze()
        selected = (padded >= grad_threshold) & (
            self.get_scaling.max(dim=1).values > 0.01 * scene_extent
        )
        stds = self.get_scaling[selected].repeat(N, 1)
        samples = torch.normal(torch.zeros_like(stds), stds)
        rots = self.get_rotation[selected].repeat(N, 1)
        w, x, y, z = rots.unbind(dim=-1)
        R = torch.stack([
            1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y),
            2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x),
            2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y),
        ], dim=-1).reshape(-1, 3, 3)
        new_xyz = torch.bmm(R, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[selected].repeat(N, 1)
        new_scaling = torch.log(self.get_scaling[selected].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected].repeat(N, 1)
        new_opacity = self._opacity[selected].repeat(N, 1)
        new_dc = self._features_dc[selected].repeat(N, 1, 1)
        new_rest = self._features_rest[selected].repeat(N, 1, 1)
        self._prune_points(~selected)
        self._cat_tensors(new_xyz, new_scaling, new_rotation, new_opacity, new_dc, new_rest)

    @torch.no_grad()
    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        n_init = self._xyz.shape[0]
        padded = torch.zeros(n_init, device=grads.device)
        padded[:grads.shape[0]] = grads.squeeze()
        selected = (padded >= grad_threshold) & (
            self.get_scaling.max(dim=1).values <= 0.01 * scene_extent
        )
        self._cat_tensors(
            self._xyz[selected], self._scaling[selected], self._rotation[selected],
            self._opacity[selected], self._features_dc[selected],
            self._features_rest[selected],
        )

    @torch.no_grad()
    def _cat_tensors(self, xyz, scale, rot, op, dc, rest):
        self._xyz = nn.Parameter(torch.cat([self._xyz, xyz], dim=0))
        self._scaling = nn.Parameter(torch.cat([self._scaling, scale], dim=0))
        self._rotation = nn.Parameter(torch.cat([self._rotation, rot], dim=0))
        self._opacity = nn.Parameter(torch.cat([self._opacity, op], dim=0))
        self._features_dc = nn.Parameter(torch.cat([self._features_dc, dc], dim=0))
        self._features_rest = nn.Parameter(torch.cat([self._features_rest, rest], dim=0))
        self.max_radii2D = torch.cat(
            [self.max_radii2D, torch.zeros(xyz.shape[0], device=xyz.device)]
        )

    @torch.no_grad()
    def _prune_points(self, keep_mask):
        self._xyz = nn.Parameter(self._xyz[keep_mask])
        self._scaling = nn.Parameter(self._scaling[keep_mask])
        self._rotation = nn.Parameter(self._rotation[keep_mask])
        self._opacity = nn.Parameter(self._opacity[keep_mask])
        self._features_dc = nn.Parameter(self._features_dc[keep_mask])
        self._features_rest = nn.Parameter(self._features_rest[keep_mask])
        self.max_radii2D = self.max_radii2D[keep_mask]

    @torch.no_grad()
    def prune_opacity(self, min_opacity):
        keep = self.get_opacity.squeeze() >= min_opacity
        self._prune_points(keep)

    @torch.no_grad()
    def prune_big(self, scene_extent):
        keep = self.get_scaling.max(dim=1).values <= 0.1 * scene_extent
        self._prune_points(keep)

    @torch.no_grad()
    def cap_gaussians(self, max_n):
        if self._xyz.shape[0] <= max_n:
            return
        keep = torch.topk(self.get_opacity.squeeze(), max_n).indices
        mask = torch.zeros(self._xyz.shape[0], dtype=torch.bool, device=self._xyz.device)
        mask[keep] = True
        self._prune_points(mask)

    @torch.no_grad()
    def reset_opacity(self):
        self._opacity.data = inverse_sigmoid(
            torch.min(self.get_opacity, torch.ones_like(self._opacity) * 0.01)
        )