"""Frozen policy heads (behaviour cloning of a BFS expert) and closed-loop evaluation."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .environments import N_ACTIONS, expert_action, step
from .observations import onehot, symbolic


class Policy(nn.Module):
    def __init__(s, d_in):
        super().__init__()
        s.register_buffer("mu", torch.zeros(d_in))
        s.register_buffer("sd", torch.ones(d_in))
        s.net = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, N_ACTIONS))

    def forward(s, z):
        return s.net((z - s.mu) / s.sd)

    @torch.no_grad()
    def act(s, z):
        return s(torch.as_tensor(z, dtype=torch.float32)).argmax(-1).numpy()


def expert_labels(states):
    return np.array([expert_action(s.grid, s.agent) for s in states])


def train_policy(Z, y, steps, rng, lr=2e-3, bs=256):
    pol = Policy(Z.shape[1])
    pol.mu.copy_(torch.from_numpy(Z.mean(0))); pol.sd.copy_(torch.from_numpy(Z.std(0) + 1e-6))
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    Zt, yt = torch.from_numpy(Z.astype(np.float32)), torch.from_numpy(y)
    for _ in range(steps):
        i = torch.from_numpy(rng.integers(0, len(Z), bs))
        loss = F.cross_entropy(pol(Zt[i]), yt[i])
        opt.zero_grad(); loss.backward(); opt.step()
    pol.eval()
    with torch.no_grad():
        acc = float((pol(Zt).argmax(-1) == yt).float().mean())
    return pol, acc


def rollout(states, latent_fn, policy, T=40):
    """latent_fn(list[State]) -> (B,d) latents in the policy's input space.
    Returns success / hazard / timeout rates."""
    cur = list(states)
    status = np.zeros(len(cur), int)
    active = np.arange(len(cur))
    for _ in range(T):
        if len(active) == 0:
            break
        a = policy.act(latent_fn([cur[i] for i in active]))
        nxt = []
        for i, act in zip(active, a):
            cur[i], st = step(cur[i], int(act))
            status[i] = st
            if st == 0:
                nxt.append(i)
        active = np.array(nxt, int)
    return dict(success=float((status == 1).mean()), hazard=float((status == -1).mean()),
                timeout=float((status == 0).mean()))


def expert_rollout_rate(states, T=40):
    cur = list(states)
    status = np.zeros(len(cur), int)
    for i, s in enumerate(cur):
        for _ in range(T):
            a = expert_action(s.grid, s.agent)
            s, st = step(s, a)
            if st != 0:
                status[i] = st
                break
    return float((status == 1).mean())


def random_rollout_rate(states, rng, T=40):
    class R:
        def act(self, z):
            return rng.integers(0, N_ACTIONS, len(z))
    return rollout(states, lambda ss: np.zeros((len(ss), 1)), R(), T)["success"]
