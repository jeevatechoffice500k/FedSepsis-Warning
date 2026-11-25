"""FedWeight (Zhu et al., npj Digital Medicine 2025), reimplemented for the new-site setting.

Paper: the target hospital trains a density estimator p_tau on its own features (no labels)
and sends it to every source hospital. Each source k trains its own estimator p_k and
re-weights its patients by phi(x) = (p_tau(x) / p_k(x))^lambda in the local loss; the
weighted local models are averaged (FedAvg, sample-size weights).

Our version (choices the paper leaves open, or adapted to CinC 2019):
- Unit = patient. x = the patient's mean of the 108 normalised inputs over the stay hours
  (the paper aggregates features over time). Every training window of a patient gets
  that patient's weight.
- Density estimator = small VAE (the paper's choice for its sepsis task); log p(x) is
  approximated by the ELBO, as is standard for VAE density ratios.
- Stabilisation (not in the paper): log-ratios are centred per source site and clipped
  to +/- `clip_log` (default 3, i.e. weights within e^-3..e^3), then the weights are
  scaled to mean 1 per site so the loss scale (and FedAvg sample weights) is unchanged.
  Without clipping, 108-dimensional density ratios put almost all weight on a few patients.
- Only the target's VAE leaves the target; it never sends labels or patient data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn


class VAE(nn.Module):
    def __init__(self, d: int, hidden: int = 64, latent: int = 16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, d))
        self.log_var_x = nn.Parameter(torch.zeros(d))      # learned per-input noise

    def elbo(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        mu, lv = self.enc(x).chunk(2, -1)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if sample else mu
        xh = self.dec(z)
        rec = -0.5 * (((x - xh) ** 2) / self.log_var_x.exp() + self.log_var_x
                      + np.log(2 * np.pi)).sum(-1)
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1)
        return rec - kl


def fit_vae(x: np.ndarray, seed: int, epochs: int = 200, lr: float = 1e-3) -> VAE:
    torch.manual_seed(seed)
    xt = torch.from_numpy(x.astype(np.float32))
    m = VAE(x.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(xt), generator=g).split(256):
            loss = -m.elbo(xt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    return m


@torch.no_grad()
def log_density(m: VAE, x: np.ndarray, n_samples: int = 8) -> np.ndarray:
    xt = torch.from_numpy(x.astype(np.float32))
    return torch.stack([m.elbo(xt) for _ in range(n_samples)]).mean(0).numpy()


def patient_means(X: np.ndarray, patient_id: np.ndarray) -> pd.DataFrame:
    """Per-patient mean of the (normalised) inputs over all of the patient's rows."""
    return pd.DataFrame(X).groupby(patient_id).mean()


def patient_weights(log_p_target: np.ndarray, log_p_source: np.ndarray, lam: float = 1.0,
                    clip_log: float = 3.0) -> np.ndarray:
    r = lam * (log_p_target - log_p_source)
    r = np.clip(r - np.median(r), -clip_log, clip_log)
    w = np.exp(r)
    return w / w.mean()
