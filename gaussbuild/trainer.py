import os, json, random, torch
from tqdm import tqdm
from .renderer import render
from .losses import l1_loss, dssim

class Trainer:
    def __init__(self, model, dataset_train, dataset_test, cfg):
        self.model = model
        self.train_cams = dataset_train
        self.test_cams = dataset_test
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(model.training_setup(cfg["lr"]), eps=1e-15)
        self.iteration = 0
        self.bg = torch.tensor(
            [1, 1, 1] if cfg["white_bg"] else [0, 0, 0],
            dtype=torch.float32, device=cfg["device"],
        )
        self.extent = dataset_train.scene_extent()
        self.spatial_lr_scale = self.extent
        for pg in self.optimizer.param_groups:
            if pg["name"] == "xyz":
                pg["lr"] *= self.spatial_lr_scale

    def _lr_schedule(self, base, it, total):
        warm = 0.1 * total
        if it < warm:
            return base * (it / warm)
        t = (it - warm) / (total - warm)
        return base * (0.01 ** t)

    def step(self, total_iters):
        cam = random.choice(self.train_cams).to(self.cfg["device"])
        out = render(cam, self.model, self.bg, sh_degree=self.model.active_sh_degree)
        image, viewspace, radii = out["render"], out["viewspace_points"], out["radii"]
        gt = cam.image
        Li = l1_loss(image, gt)
        loss = (1 - self.cfg["lambda_dssim"]) * Li + self.cfg["lambda_dssim"] * dssim(image, gt)
        loss.backward()

        if self.iteration > self.cfg["sh_warmup_every"]:
            self.model.active_sh_degree = min(
                self.model.sh_degree,
                self.iteration // self.cfg["sh_warmup_every"],
            )

        with torch.no_grad():
            if self.iteration < self.cfg["densify_until"]:
                self.model.max_radii2D[radii > 0] = torch.maximum(
                    self.model.max_radii2D[radii > 0],
                    radii[radii > 0].float(),
                )
                grads = viewspace.grad
                if grads is not None and self.iteration > self.cfg["densify_from"]:
                    gn = torch.norm(grads, dim=-1)
                    self.model.densify_and_clone(gn, self.cfg["grad_threshold"], self.extent)
                    self.model.densify_and_split(gn, self.cfg["grad_threshold"], self.extent)
                    if self.iteration % self.cfg["opacity_reset_every"] == 0:
                        self.model.reset_opacity()
                    self.model.prune_opacity(self.cfg["min_opacity"])
                    self.model.prune_big(self.extent)
                    self.model.cap_gaussians(self.cfg["max_gaussians"])

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.iteration += 1

        for pg in self.optimizer.param_groups:
            base = self.cfg["lr"][pg["name"]] * (self.spatial_lr_scale if pg["name"] == "xyz" else 1)
            pg["lr"] = self._lr_schedule(base, self.iteration, total_iters)

        return loss.item(), image.detach()

    def train(self, total_iters, log_every=100, eval_every=2000):
        pbar = tqdm(range(total_iters))
        for _ in pbar:
            loss, _ = self.step(total_iters)
            if self.iteration % log_every == 0:
                pbar.set_postfix(
                    loss=f"{loss:.4f}",
                    n=self.model._xyz.shape[0],
                    it=self.iteration,
                )
            if self.iteration % eval_every == 0:
                self.evaluate()

    @torch.no_grad()
    def evaluate(self):
        psnrs, ssims = [], []
        from .losses import ssim
        for cam in self.test_cams:
            cam = cam.to(self.cfg["device"])
            out = render(cam, self.model, self.bg, sh_degree=self.model.sh_degree)
            mse = ((out["render"] - cam.image).pow(2)).mean()
            psnrs.append((-10 * torch.log10(mse)).item())
            ssims.append(ssim(out["render"].clamp(0,1), cam.image).item())
        print(f"[eval it={self.iteration}] test PSNR {sum(psnrs)/len(psnrs):.3f} "
              f"SSIM {sum(ssims)/len(ssims):.4f}")
        return {"iteration": self.iteration,
                "psnr": sum(psnrs)/len(psnrs),
                "ssim": sum(ssims)/len(ssims)}