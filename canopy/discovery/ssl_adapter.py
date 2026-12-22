"""CPU-fast InfoNCE self-supervised domain adapter (128-d discovery projection)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import silhouette_score

from canopy.config import CONFIG, MODELS_CACHE_DIR


class SSLDomainAdapter:
    """
    Lightweight residual projector mapping frozen embeddings (1024-d or 512-d)
    into a L2-normalized 128-d domain space via CPU InfoNCE / NT-Xent.
    Strictly decoupled from BioCLIP's frozen 512-d TreeOfLife space.
    """

    def __init__(self, in_dim: int = 512, out_dim: int = 128) -> None:
        self.in_dim = in_dim
        self.out_dim = out_dim
        self._model = None
        self._torch = None
        self.gamma: float = 0.0
        self.reverted_to_frozen: bool = False
        self.silhouette_pre: float | None = None
        self.silhouette_post: float | None = None

    def _init_torch_net(self) -> None:
        import torch
        import torch.nn as nn

        torch.set_num_threads(4)
        self._torch = torch

        class ResidualProjector(nn.Module):
            def __init__(self, d_in: int, d_out: int) -> None:
                super().__init__()
                self.skip = nn.Linear(d_in, d_out, bias=False)
                self.mlp = nn.Sequential(
                    nn.Linear(d_in, 256),
                    nn.LayerNorm(256),
                    nn.GELU(),
                    nn.Linear(256, d_out),
                )

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h = self.skip(x) + 0.5 * self.mlp(x)
                return torch.nn.functional.normalize(h, p=2, dim=-1)

        self._model = ResidualProjector(self.in_dim, self.out_dim)

    def fit_unlabelled(
        self,
        embeddings: np.ndarray,
        pair_indices: list[tuple[int, int]] | None = None,
        epochs: int = 20,
        lr: float = 1e-3,
        temp: float = 0.10,
        pseudo_labels: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Train InfoNCE over temporal/burst neighbor positives + stochastic jittered views.
        Enforces de-collapse Silhouette validation guard: auto-reverts gamma -> 0 if quality drops.
        """
        if embeddings.ndim != 2 or embeddings.shape[0] < 8:
            self.gamma = 0.0
            self.reverted_to_frozen = True
            return {"trained": False, "gamma": 0.0, "reverted": True, "reason": "Insufficient samples (<8)"}

        n, d = embeddings.shape
        self.in_dim = d
        try:
            self._init_torch_net()
        except Exception as exc:
            self.gamma = 0.0
            self.reverted_to_frozen = True
            return {"trained": False, "gamma": 0.0, "reverted": True, "reason": str(exc)}

        torch = self._torch
        assert torch is not None and self._model is not None

        x_np = embeddings.astype(np.float32)
        norms = np.linalg.norm(x_np, axis=1, keepdims=True) + 1e-12
        x_np = x_np / norms

        # Build positive index pairs (temporal/burst neighbors or self-augmented views)
        anchor_idx: list[int] = []
        pos_idx: list[int] = []
        if pair_indices:
            for a, b in pair_indices:
                if 0 <= a < n and 0 <= b < n:
                    anchor_idx.append(a)
                    pos_idx.append(b)
        if not anchor_idx:
            anchor_idx = list(range(n))
            pos_idx = list(range(n))

        x_t = torch.from_numpy(x_np)
        opt = torch.optim.AdamW(self._model.parameters(), lr=lr, weight_decay=1e-4)
        self._model.train()

        rng = np.random.default_rng(42)
        batch_size = min(64, len(anchor_idx))
        for _ in range(epochs):
            perm = rng.permutation(len(anchor_idx))
            for start in range(0, len(perm), batch_size):
                sel = perm[start : start + batch_size]
                if len(sel) < 2:
                    continue
                idx_a = torch.tensor([anchor_idx[k] for k in sel], dtype=torch.long)
                idx_b = torch.tensor([pos_idx[k] for k in sel], dtype=torch.long)

                view_a = x_t[idx_a].clone()
                view_b = x_t[idx_b].clone()
                # Feature dropout + slight Gaussian perturbation
                drop_a = (torch.rand_like(view_a) > 0.15).float()
                drop_b = (torch.rand_like(view_b) > 0.15).float()
                view_a = torch.nn.functional.normalize(view_a * drop_a + 0.03 * torch.randn_like(view_a), p=2, dim=-1)
                view_b = torch.nn.functional.normalize(view_b * drop_b + 0.03 * torch.randn_like(view_b), p=2, dim=-1)

                z_a = self._model(view_a)
                z_b = self._model(view_b)
                logits = (z_a @ z_b.T) / temp
                targets = torch.arange(z_a.shape[0], dtype=torch.long)
                loss = 0.5 * (
                    torch.nn.functional.cross_entropy(logits, targets)
                    + torch.nn.functional.cross_entropy(logits.T, targets)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()

        self._model.eval()
        with torch.no_grad():
            z_post = self._model(x_t).cpu().numpy().astype(np.float32)

        # Alignment & uniformity collapse guard
        sq_pdist = np.sum((z_post[:, None, :] - z_post[None, :, :]) ** 2, axis=-1)
        uniformity = float(np.log(np.mean(np.exp(-2.0 * sq_pdist)) + 1e-12))

        sil_pre, sil_post = None, None
        if pseudo_labels is not None and len(set(pseudo_labels.tolist())) >= 2:
            valid = pseudo_labels >= 0
            if int(np.sum(valid)) >= 6 and len(set(pseudo_labels[valid].tolist())) >= 2:
                sil_pre = float(silhouette_score(x_np[valid], pseudo_labels[valid], metric="cosine"))
                sil_post = float(silhouette_score(z_post[valid], pseudo_labels[valid], metric="cosine"))

        self.silhouette_pre = round(sil_pre, 4) if sil_pre is not None else None
        self.silhouette_post = round(sil_post, 4) if sil_post is not None else None

        collapsed = uniformity > -0.90
        degraded = (sil_pre is not None and sil_post is not None and sil_post < sil_pre - 0.03)
        if collapsed or degraded:
            self.gamma = 0.0
            self.reverted_to_frozen = True
        else:
            self.gamma = CONFIG.ssl_gamma
            self.reverted_to_frozen = False

        return {
            "trained": True,
            "gamma": self.gamma,
            "reverted": self.reverted_to_frozen,
            "uniformity": round(uniformity, 4),
            "silhouette_pre": self.silhouette_pre,
            "silhouette_post": self.silhouette_post,
        }

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Transform vectors into 128-d discovery space (or return normalized frozen subspace if reverted)."""
        x_np = embeddings.astype(np.float32)
        norms = np.linalg.norm(x_np, axis=-1, keepdims=True) + 1e-12
        x_norm = (x_np / norms).astype(np.float32)

        if self._model is None or self.gamma <= 0.0 or self.reverted_to_frozen:
            # Deterministic truncated/L2-normalized slice when frozen fallback active
            if x_norm.shape[-1] >= self.out_dim:
                out = x_norm[..., : self.out_dim]
            else:
                pad = np.zeros((*x_norm.shape[:-1], self.out_dim - x_norm.shape[-1]), dtype=np.float32)
                out = np.concatenate([x_norm, pad], axis=-1)
            out_n = np.linalg.norm(out, axis=-1, keepdims=True) + 1e-12
            return (out / out_n).astype(np.float32)

        assert self._torch is not None
        self._model.eval()
        with self._torch.no_grad():
            z = self._model(self._torch.from_numpy(x_norm)).cpu().numpy().astype(np.float32)
        return z

    def save(self, path: Path | None = None) -> Path | None:
        if self._model is None or self._torch is None:
            return None
        target = path or (MODELS_CACHE_DIR / "ssl_projector.pt")
        self._torch.save(
            {
                "in_dim": self.in_dim,
                "out_dim": self.out_dim,
                "gamma": self.gamma,
                "state_dict": self._model.state_dict(),
            },
            target,
        )
        return target

