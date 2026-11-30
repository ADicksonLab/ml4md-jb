"""
Reference (solution) models for the Week 10 lab: generative models of alanine dipeptide (phi, psi).

  FlowMatchingTorus  -- main path. Conditional flow matching on the flat torus [-pi, pi)^2.
  DDPMEmbedded       -- optional comparison. Denoising diffusion (DDPM) on the 4-D
                        embedding (cos phi, sin phi, cos psi, sin psi), mapped back with atan2.

Both use the same small MLP so the comparison is about the generative recipe, not capacity.
Not student-facing: the lab notebook has these pieces as fill-in cells.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

TWO_PI = 2 * math.pi


def wrap(a):
    return torch.remainder(a + math.pi, TWO_PI) - math.pi


def time_features(t, n_freq=4):
    """t in [0, 1], shape (B, 1) -> (B, 1 + 2 n_freq) Fourier features."""
    k = torch.arange(1, n_freq + 1, device=t.device, dtype=t.dtype) * math.pi
    return torch.cat([t, torch.sin(k * t), torch.cos(k * t)], dim=1)


class MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden=128, layers=3):
        super().__init__()
        mods, d = [], d_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        mods.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- flow matching
class FlowMatchingTorus(nn.Module):
    """v_theta(x_t, t): velocity on the torus.

    Training pair: x0 ~ Uniform([-pi, pi)^2) (noise), x1 = MD sample (data).
    Shortest-arc displacement  d = wrap(x1 - x0);  path  x_t = wrap(x0 + t d);  target  v = d.
    Loss: mean squared error between v_theta(x_t, t) and d.
    Sampling: start from uniform noise, take Euler steps x <- wrap(x + dt v_theta(x, t)).
    """

    def __init__(self, hidden=128, layers=3):
        super().__init__()
        self.mlp = MLP(4 + 9, 2, hidden, layers)

    def forward(self, x, t):
        feats = torch.cat([torch.cos(x), torch.sin(x), time_features(t)], dim=1)
        return self.mlp(feats)

    def loss(self, x1):
        x0 = (torch.rand_like(x1) * 2 - 1) * math.pi
        t = torch.rand(x1.shape[0], 1, device=x1.device)
        d = wrap(x1 - x0)
        xt = wrap(x0 + t * d)
        return ((self(xt, t) - d) ** 2).mean()

    @torch.no_grad()
    def sample(self, n, n_steps=50, device="cpu"):
        x = (torch.rand(n, 2, device=device) * 2 - 1) * math.pi
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((n, 1), i * dt, device=device)
            x = wrap(x + dt * self(x, t))
        return x


# --------------------------------------------------------------------------- DDPM
class DDPMEmbedded(nn.Module):
    """Denoising diffusion on y = (cos phi, sin phi, cos psi, sin psi) in R^4.

    Forward (noising): y_s = sqrt(abar_s) y_0 + sqrt(1 - abar_s) eps, s = 1..T, eps ~ N(0, I).
    The network predicts eps from (y_s, s/T). Sampling runs the DDPM reverse chain from
    pure noise and maps the result back to angles with atan2. The SAME schedule (T, betas)
    must be used for training and sampling.
    """

    def __init__(self, T=200, hidden=128, layers=3):
        super().__init__()
        self.T = T
        s = torch.arange(T + 1, dtype=torch.float64) / T  # cosine schedule (Nichol & Dhariwal 2021)
        f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        abar = (f / f[0]).clamp(min=1e-5)
        betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", (1 - betas).float())
        self.register_buffer("abar", torch.cumprod(1 - betas, 0).float())
        self.mlp = MLP(4 + 9, 4, hidden, layers)

    @staticmethod
    def embed(x):
        return torch.cat([torch.cos(x), torch.sin(x)], dim=1)

    @staticmethod
    def unembed(y):
        return torch.atan2(y[:, 2:], y[:, :2])

    def forward(self, y, s):
        return self.mlp(torch.cat([y, time_features(s.float() / self.T)], dim=1))

    def loss(self, x0):
        y0 = self.embed(x0)
        s = torch.randint(1, self.T + 1, (x0.shape[0], 1), device=x0.device)
        ab = self.abar[s - 1]
        eps = torch.randn_like(y0)
        ys = ab.sqrt() * y0 + (1 - ab).sqrt() * eps
        return ((self(ys, s) - eps) ** 2).mean()

    @torch.no_grad()
    def sample(self, n, device="cpu"):
        y = torch.randn(n, 4, device=device)
        for s in range(self.T, 0, -1):
            st = torch.full((n, 1), s, device=device)
            eps = self(y, st)
            a, ab, b = self.alphas[s - 1], self.abar[s - 1], self.betas[s - 1]
            y = (y - b / (1 - ab).sqrt() * eps) / a.sqrt()
            if s > 1:
                y = y + b.sqrt() * torch.randn_like(y)
        return self.unembed(y)


# --------------------------------------------------------------------------- training
def train(model, data, n_steps=3000, batch=1024, lr=2e-3, seed=0, log_every=500, device="cpu"):
    """Adam with cosine learning-rate decay. data: (N, 2) tensor of angles (radians)."""
    torch.manual_seed(seed)
    model.to(device)
    data = data.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    history, t0 = [], time.time()
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, data.shape[0], (batch,), device=device)
        loss = model.loss(data[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        history.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"step {step:5d}  loss {np.mean(history[-log_every:]):.4f}  {time.time() - t0:6.1f} s")
    return np.array(history)
