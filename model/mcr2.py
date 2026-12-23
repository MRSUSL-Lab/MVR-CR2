"""Image-side MCR² Resampler (zs-comp-mcr2 / ICCV 2025).

CLIP patch tokens (B, N, D) -> K disentangled latents via Perceiver
cross-attention plus coding-rate-reduction updates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        return self.ff(x)


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.proj_q = nn.Linear(dim, dim, bias=False)
        self.proj_k = nn.Linear(dim, dim, bias=False)
        self.proj_v = nn.Linear(dim, dim, bias=False)
        self.proj_out = nn.Linear(dim, dim, bias=False)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

    def forward(self, z, x_f):
        z = self.norm_q(z)
        x_f = self.norm_kv(x_f)
        B, K, D = z.shape
        N = x_f.shape[1]
        H, P = self.num_heads, self.head_dim

        q = self.proj_q(z).view(B, K, H, P).permute(0, 2, 1, 3)
        k = self.proj_k(x_f).view(B, N, H, P).permute(0, 2, 1, 3)
        v = self.proj_v(x_f).view(B, N, H, P).permute(0, 2, 1, 3)

        attn = (torch.matmul(q, k.transpose(-1, -2)) * self.scale).softmax(dim=-1)
        update = torch.matmul(attn, v).permute(0, 2, 1, 3).contiguous().view(B, K, D)
        return self.proj_out(update)


class MCR2Resampler(nn.Module):
    def __init__(self, dim, num_heads, num_latents, num_layers, eta, eps=0.1):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")

        self.latents = nn.Parameter(torch.randn(1, num_latents, dim) * 0.02)
        self.pos_emb = nn.Parameter(torch.zeros(1, 1, dim))
        self.layers = nn.ModuleList([
            nn.ModuleList([CrossAttention(dim, num_heads), FeedForward(dim)])
            for _ in range(num_layers)
        ])
        self.eta = eta
        self.num_heads = num_heads
        self.eps = eps
        self.norm = nn.LayerNorm(dim)

    def compute_grad_expd(self, z):
        B, K, D = z.shape
        z_n = F.normalize(z, dim=-1).transpose(-1, -2).contiguous()
        eye = torch.eye(D, device=z.device, dtype=z.dtype).unsqueeze(0).expand(B, -1, -1)
        alpha = D / (K * self.eps)
        cov = eye + alpha * torch.bmm(z_n.float(), z_n.float().transpose(-1, -2))
        E = alpha * torch.linalg.inv(cov).to(dtype=z.dtype)
        return torch.bmm(E, z_n).transpose(-1, -2)

    def compute_grad_comp(self, z):
        B, K, D = z.shape
        H = self.num_heads
        P = D // H
        z_h = z.view(B, K, H, P).permute(0, 2, 1, 3).contiguous()
        eye = torch.eye(P, device=z.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
        alpha = P / (K * self.eps)
        grads = []
        for i in range(H):
            z_i = F.normalize(z_h[:, i], dim=-1).transpose(-1, -2).contiguous()
            cov = eye + alpha * torch.bmm(z_i.float(), z_i.float().transpose(-1, -2))
            E = alpha * torch.linalg.inv(cov).to(dtype=z.dtype)
            grads.append(torch.bmm(E, z_i).transpose(-1, -2))
        return torch.stack(grads, dim=1).permute(0, 2, 1, 3).contiguous().view(B, K, D)

    def compute_grad_rr(self, z):
        device_type = "cuda" if z.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            z32 = z.float()
            grad_expd = self.compute_grad_expd(z32).mean(dim=(0, 1), keepdim=True)
            grad_comp = self.compute_grad_comp(z32).mean(dim=(0, 1), keepdim=True)
            return (grad_expd - grad_comp).to(dtype=z.dtype)

    def forward(self, x):
        """x: (B, N, D) patch tokens -> z: (B, K, D) latents."""
        B, N, D = x.shape
        x = x + self.pos_emb
        z = self.latents.expand(B, -1, -1)
        for attn, ff in self.layers:
            z = attn(z, x) + z
            z = ff(z) + z
            z = z + self.eta * self.compute_grad_rr(z)
        return self.norm(z)
