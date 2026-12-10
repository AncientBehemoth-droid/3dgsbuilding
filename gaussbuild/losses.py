import torch, torch.nn.functional as F

def l1_loss(pred, gt): return (pred - gt).abs().mean()

_WIN_CACHE = {}
def _gaussian_window(size=11, sigma=1.5, device="cuda", channels=3):
    key = (size, sigma, device, channels)
    if key in _WIN_CACHE:
        return _WIN_CACHE[key]
    x = torch.arange(size, device=device, dtype=torch.float32)
    g = torch.exp(-(x - size//2)**2 / (2*sigma**2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()
    _WIN_CACHE[key] = k
    return k

def ssim(pred, gt, window_size=11):
    C1, C2 = 0.01**2, 0.03**2
    win = _gaussian_window(window_size, device=pred.device, channels=pred.shape[0])
    p, q = pred.unsqueeze(0), gt.unsqueeze(0)
    mu_x = F.conv2d(p, win, padding=window_size//2, groups=pred.shape[0])
    mu_y = F.conv2d(q, win, padding=window_size//2, groups=pred.shape[0])
    sx = F.conv2d(p*p, win, padding=window_size//2, groups=pred.shape[0]) - mu_x**2
    sy = F.conv2d(q*q, win, padding=window_size//2, groups=pred.shape[0]) - mu_y**2
    sxy = F.conv2d(p*q, win, padding=window_size//2, groups=pred.shape[0]) - mu_x*mu_y
    m = ((2*mu_x*mu_y + C1)*(2*sxy + C2)) / ((mu_x**2 + mu_y**2 + C1)*(sx + sy + C2))
    return m.mean()

def dssim(pred, gt): return 1 - ssim(pred, gt)