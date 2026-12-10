import torch

C0 = 0.28209479177387814

def eval_sh(deg, sh, dirs):
    """sh: (..., K, 3), dirs: (..., 3) unit vectors. Returns (..., 3)."""
    assert 0 <= deg <= 3
    sh = sh.reshape(*sh.shape[:-2], -1, 3)
    result = C0 * sh[..., 0]
    if deg > 0:
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        result = (result
            - 0.4886025119029199 * y * sh[..., 1]
            + 0.4886025119029199 * z * sh[..., 2]
            - 0.4886025119029199 * x * sh[..., 3])
    if deg > 1:
        xx, yy, zz = x*x, y*y, z*z
        xy, yz, xz = x*y, y*z, x*z
        result = (result
            + 1.0925484305920792 * xy * sh[..., 4]
            - 1.0925484305920792 * yz * sh[..., 5]
            + 0.31539156525252005 * (2*zz - xx - yy) * sh[..., 6]
            - 1.0925484305920792 * xz * sh[..., 7]
            + 0.5462742152960396 * (xx - yy) * sh[..., 8])
    if deg > 2:
        result = (result
            - 0.5900435899266435 * y * (3*xx - yy) * sh[..., 9]
            + 2.890611442640554 * xy * z * sh[..., 10]
            - 0.4570457994644658 * y * (4*zz - xx - yy) * sh[..., 11]
            + 0.3731763325901154 * z * (2*zz - 3*xx - 3*yy) * sh[..., 12]
            - 0.4570457994644658 * x * (4*zz - xx - yy) * sh[..., 13]
            + 1.445305721320277 * z * (xx - yy) * sh[..., 14]
            - 0.5900435899266435 * x * (xx - 3*yy) * sh[..., 15])
    return result