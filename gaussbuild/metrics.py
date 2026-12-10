import torch, torch.nn.functional as F

def psnr(pred, gt):
    mse = ((pred - gt) ** 2).mean().clamp_min(1e-10)
    return (-10 * torch.log10(mse)).item()

def _gauss_window(size=11, sigma=1.5, device="cuda", ch=3):
    x = torch.arange(size, device=device, dtype=torch.float32)
    g = torch.exp(-(x - size//2)**2 / (2*sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(ch, 1, size, size).contiguous()

def ssim(pred, gt, size=11):
    C1, C2 = 0.01**2, 0.03**2
    w = _gauss_window(size, device=pred.device, ch=pred.shape[0])
    p, q = pred.unsqueeze(0), gt.unsqueeze(0)
    mu_x = F.conv2d(p, w, padding=size//2, groups=3)
    mu_y = F.conv2d(q, w, padding=size//2, groups=3)
    sx = F.conv2d(p*p, w, padding=size//2, groups=3) - mu_x**2
    sy = F.conv2d(q*q, w, padding=size//2, groups=3) - mu_y**2
    sxy = F.conv2d(p*q, w, padding=size//2, groups=3) - mu_x*mu_y
    return (((2*mu_x*mu_y + C1)*(2*sxy + C2)) /
            ((mu_x**2 + mu_y**2 + C1)*(sx + sy + C2))).mean().item()