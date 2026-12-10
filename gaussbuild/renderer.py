import torch
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings, GaussianRasterizer,
)

def render(cam, pc, bg_color, sh_degree=3, scaling_modifier=1.0):
    device = pc.get_xyz.device
    wvt = cam.world_view_transform().to(device)
    proj = cam.full_proj_transform().to(device)
    campos = cam.camera_center.to(device)

    rs = GaussianRasterizationSettings(
        image_height=cam.height,
        image_width=cam.width,
        tanfovx=float(torch.tan(torch.tensor(cam.FoVx / 2))),
        tanfovy=float(torch.tan(torch.tensor(cam.FoVy / 2))),
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=wvt,
        projmatrix=proj,
        sh_degree=sh_degree,
        campos=campos,
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=rs)

    means3D = pc.get_xyz
    means2D = torch.zeros_like(means3D, requires_grad=True)[:, :2]
    shs = pc.get_features()

    rendered, radii = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=None,
        opacities=pc._opacity,
        scales=pc._scaling,
        rotations=pc._rotation,
        cov3D_precomp=None,
    )
    return {"render": rendered, "radii": radii, "viewspace_points": means2D}