"""Shared neural-net building blocks for DDPG / TD3 / SAC.

PyTorch is required only at training/eval time. Importing this module on a
machine without torch should fail with a clear message rather than confuse."""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:
    raise ImportError(
        "PyTorch is required. Install with `pip install torch` "
        "or run this on Colab where PyTorch is preinstalled."
    ) from e

import numpy as np


def mlp(sizes, activation=nn.ReLU, last_activation=None):
    """Standard MLP. sizes = [in, hidden, hidden, out]."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    if last_activation is not None:
        layers.append(last_activation())
    return nn.Sequential(*layers)


class DeterministicActor(nn.Module):
    """Used by DDPG and TD3. Outputs deterministic action in [-1, 1]."""
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden, act_dim], last_activation=nn.Tanh)

    def forward(self, obs):
        return self.net(obs)


class QCritic(nn.Module):
    """State-action -> scalar Q. Used by DDPG, TD3 (twin), SAC (twin)."""
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = mlp([obs_dim + act_dim, hidden, hidden, 1])

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.net(x).squeeze(-1)


class SquashedGaussianActor(nn.Module):
    """SAC's stochastic actor. Outputs a squashed-Gaussian distribution over
    actions; sampling uses the reparameterization trick. Computes log_prob
    with the tanh-squash correction."""
    def __init__(self, obs_dim, act_dim, hidden=256,
                 log_std_min=-20.0, log_std_max=2.0):
        super().__init__()
        self.trunk = mlp([obs_dim, hidden, hidden], last_activation=nn.ReLU)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, obs, deterministic=False, with_logprob=True):
        h = self.trunk(obs)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(self.log_std_min, self.log_std_max)
        std = log_std.exp()
        if deterministic:
            u = mu
        else:
            normal = torch.distributions.Normal(mu, std)
            u = normal.rsample()
        a = torch.tanh(u)
        if with_logprob:
            normal = torch.distributions.Normal(mu, std)
            log_pi = normal.log_prob(u).sum(-1)
            log_pi -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        else:
            log_pi = None
        return a, log_pi


class ReplayBuffer:
    """Plain numpy ring buffer; transfers minibatches to the GPU on sample."""
    def __init__(self, obs_dim, act_dim, capacity=1_000_000):
        self.cap = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.n = 0
        self.i = 0

    def add(self, o, a, r, o2, d):
        i = self.i
        self.obs[i] = o; self.act[i] = a; self.rew[i] = r
        self.next_obs[i] = o2; self.done[i] = d
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.n, batch_size)
        b = lambda x: torch.as_tensor(x[idx], device=device)
        return b(self.obs), b(self.act), b(self.rew), b(self.next_obs), b(self.done)

    def state_dict(self):
        """Snapshot for checkpointing. Only the filled portion is saved."""
        return {"obs": self.obs[:self.n].copy(),
                "act": self.act[:self.n].copy(),
                "rew": self.rew[:self.n].copy(),
                "next_obs": self.next_obs[:self.n].copy(),
                "done": self.done[:self.n].copy(),
                "n": self.n, "i": self.i, "cap": self.cap}

    def load_state_dict(self, d):
        n = int(d["n"])
        self.obs[:n] = d["obs"]; self.act[:n] = d["act"]; self.rew[:n] = d["rew"]
        self.next_obs[:n] = d["next_obs"]; self.done[:n] = d["done"]
        self.n = n; self.i = int(d["i"])


def soft_update(target, source, tau):
    """In-place tau-Polyak averaging from source onto target."""
    with torch.no_grad():
        for p_t, p_s in zip(target.parameters(), source.parameters()):
            p_t.mul_(1 - tau).add_(p_s, alpha=tau)
