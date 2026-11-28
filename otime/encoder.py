"""UIGS (Unified Interaction Geometric Space) encoder and auxiliary rating head; inputs exclude rating and time."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class UIGSEncoder(nn.Module):
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 32,
                 space_dim: int = 32, radius: float = 1.0, rating_min: float = -1.0,
                 rating_max: float = 1.0):
        super().__init__()
        self.user = nn.Embedding(num_users, embedding_dim, sparse=True)
        self.item = nn.Embedding(num_items, embedding_dim, sparse=True)
        self.backbone = nn.Sequential(nn.Linear(embedding_dim * 2, 128),
                                      nn.ReLU(), nn.Linear(128, space_dim))
        self.head = nn.Linear(space_dim, 1)
        self.radius = float(radius)
        self.rating_min = float(rating_min)
        self.rating_max = float(rating_max)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        stacked = torch.cat((self.user(users), self.item(items)), dim=-1)
        raw = self.backbone(stacked)
        # Projection of raw/0.1 onto the unit ball.
        return F.normalize(raw, p=2, dim=-1, eps=0.1)

    def cold_rating(self, vector: torch.Tensor) -> torch.Tensor:
        unit = torch.tanh(self.head(vector)).squeeze(-1)
        return self.rating_min + (unit + 1) * (self.rating_max - self.rating_min) / 2
