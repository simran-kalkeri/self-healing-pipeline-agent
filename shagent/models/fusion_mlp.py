"""Late-fusion MLP: one projection per modality, concatenated, then a classifier head.

Each modality gets its own projection so later weeks can add modality dropout
and per-modality fallbacks (missing-image / missing-text faults).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from shagent.models.base import Blocks


class _Net(nn.Module):
    def __init__(self, dims: dict[str, int], n_classes: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.order = sorted(dims)
        self.proj = nn.ModuleDict(
            {
                m: nn.Sequential(nn.Linear(dims[m], hidden), nn.LayerNorm(hidden), nn.GELU())
                for m in self.order
            }
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * len(self.order), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        parts = [self.proj[m](x) for m, x in zip(self.order, xs, strict=True)]
        return self.head(torch.cat(parts, dim=1))


class FusionMLP:
    name = "mlp"

    def __init__(
        self,
        n_classes: int,
        seed: int = 42,
        hidden: int = 256,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 40,
        patience: int = 5,
        class_weight: np.ndarray | None = None,
    ) -> None:
        self.n_classes = n_classes
        self.seed = seed
        self.hidden, self.dropout = hidden, dropout
        self.lr, self.weight_decay = lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.class_weight = class_weight
        self.net: _Net | None = None
        self.history: list[dict] = []

    def _tensors(self, blocks: Blocks) -> list[torch.Tensor]:
        return [torch.as_tensor(blocks[m], dtype=torch.float32) for m in self.net.order]

    def fit(self, train: Blocks, y_train: np.ndarray, val: Blocks, y_val: np.ndarray) -> FusionMLP:
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        dims = {m: b.shape[1] for m, b in train.items()}
        self.net = _Net(dims, self.n_classes, self.hidden, self.dropout)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        weight = None if self.class_weight is None else torch.as_tensor(self.class_weight).float()
        loss_fn = nn.CrossEntropyLoss(weight=weight)

        xs, y = self._tensors(train), torch.as_tensor(y_train, dtype=torch.long)
        best_f1, best_state, bad_epochs = -1.0, None, 0
        for epoch in range(self.max_epochs):
            self.net.train()
            perm = torch.randperm(len(y), generator=gen)
            total = 0.0
            for start in range(0, len(y), self.batch_size):
                idx = perm[start : start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net([x[idx] for x in xs]), y[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            val_f1 = f1_score(y_val, self.predict_proba(val).argmax(1), average="macro")
            self.history.append({"epoch": epoch, "train_loss": total / len(y), "val_f1": val_f1})
            if val_f1 > best_f1 + 1e-4:
                best_f1, best_state, bad_epochs = val_f1, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, blocks: Blocks) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("model is not fitted")
        self.net.eval()
        with torch.inference_mode():
            logits = self.net(self._tensors(blocks))
        return torch.softmax(logits, dim=1).numpy()
