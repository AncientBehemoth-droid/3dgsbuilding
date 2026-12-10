import torch, numpy as np

class Camera:
    """Pinhole camera. R (world→cam), T (world→cam translation)."""
    def __init__(self, R, T, FoVx, FoVy, width, height, image_name,
                 image=None, znear=0.01, zfar=1000.0):
        self.R, self.T = R, T
        self.FoVx, self.FoVy = FoVx, FoVy
        self.width, self.height = width, height
        self.image_name = image_name
        self.original_image = image
        self.znear, self.zfar = znear, zfar

    def to(self, device):
        if self.original_image is not None:
            self.image = self.original_image.to(device)
        else:
            self.image = None
        return self

    @property
    def camera_center(self):
        return -self.R.T @ self.T

    def world_view_transform(self):
        Rt = torch.zeros(4, 4, device=self.R.device)
        Rt[:3, :3] = self.R
        Rt[:3, 3] = self.T
        Rt[3, 3] = 1.0
        return Rt.T

    def full_proj_transform(self):
        znear, zfar = self.znear, self.zfar
        P = torch.zeros(4, 4, device=self.R.device)
        fx = self.width  / (2 * np.tan(self.FoVx / 2))
        fy = self.height / (2 * np.tan(self.FoVy / 2))
        P[0, 0] = 2 * fx / self.width
        P[1, 1] = 2 * fy / self.height
        P[2, 2] = (zfar + znear) / (zfar - znear)
        P[3, 2] = 1.0
        P[2, 3] = -(2 * zfar * znear) / (zfar - znear)
        return P.T @ self.world_view_transform()