from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class SlotAttention(nn.Module):
    """DINOSAUR-style iterative competitive assignment with learned slots."""

    def __init__(self, input_dim: int = 1024, slot_dim: int = 256,
                 num_slots: int = 8, iterations: int = 3, eps: float = 1e-8):
        super().__init__()
        self.input_dim, self.slot_dim = input_dim, slot_dim
        self.num_slots, self.iterations, self.eps = num_slots, iterations, eps
        self.norm_inputs = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, slot_dim)
        self.norm_projected = nn.LayerNorm(slot_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(slot_dim, slot_dim, bias=False)
        self.slots = nn.Parameter(torch.randn(1, num_slots, slot_dim) / math.sqrt(slot_dim))
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(nn.Linear(slot_dim, slot_dim * 2), nn.ReLU(),
                                 nn.Linear(slot_dim * 2, slot_dim))

    def forward(self, features: torch.Tensor):
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError(f"Expected [B,N,{self.input_dim}], got {tuple(features.shape)}")
        b, n, _ = features.shape
        features = features.float()
        inputs = self.norm_projected(self.input_proj(self.norm_inputs(features)))
        k, v = self.to_k(inputs), self.to_v(inputs)
        slots = self.slots.expand(b, -1, -1)
        assignment = None
        for _ in range(self.iterations):
            q = self.to_q(self.norm_slots(slots))
            logits = torch.einsum("bkd,bnd->bkn", q, k) / math.sqrt(self.slot_dim)
            # Competition is across slots at each patch, as in Slot Attention.
            assignment = logits.float().softmax(dim=1)
            updates = torch.einsum("bkn,bnd->bkd", assignment, v.float())
            updates = updates / (assignment.sum(dim=-1, keepdim=True) + self.eps)
            slots = self.gru(updates.reshape(-1, self.slot_dim),
                             slots.reshape(-1, self.slot_dim)).reshape(b, self.num_slots, self.slot_dim)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots, assignment.transpose(1, 2)  # [B,K,D], [B,N,K]


class SpatialBroadcastDecoder(nn.Module):
    """Predict per-slot DINO features and soft masks on the native 16x16 grid."""

    def __init__(self, slot_dim: int = 256, feature_dim: int = 1024,
                 slots: int = 8, grid_size: int = 16, hidden_dim: int = 512):
        super().__init__()
        self.feature_dim, self.slots, self.grid_size = feature_dim, slots, grid_size
        self.trunk = nn.Sequential(
            nn.Linear(slot_dim + 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.feature_head = nn.Linear(hidden_dim, feature_dim)
        self.mask_head = nn.Linear(hidden_dim, 1)
        coords = torch.stack(torch.meshgrid(
            torch.linspace(-1, 1, grid_size), torch.linspace(-1, 1, grid_size),
            indexing="ij"), dim=-1).reshape(1, 1, grid_size * grid_size, 2)
        self.register_buffer("coords", coords, persistent=True)

    def forward(self, slots: torch.Tensor, decode_features: bool = True):
        b, k, d = slots.shape
        if k != self.slots:
            raise ValueError(f"Expected {self.slots} slots, got {k}")
        coords = self.coords.to(dtype=slots.dtype).expand(b, k, -1, -1)
        broadcast = torch.cat((slots[:, :, None, :].expand(-1, -1, self.grid_size**2, -1), coords), -1)
        hidden = self.trunk(broadcast)
        mask_logits = self.mask_head(hidden).squeeze(-1)
        masks = mask_logits.float().softmax(dim=1)
        slot_features = self.feature_head(hidden) if decode_features else None
        reconstruction = torch.einsum("bkn,bknd->bnd", masks, slot_features.float()) if decode_features else None
        return reconstruction, masks, slot_features, mask_logits


class ObjectCentricStudent(nn.Module):
    def __init__(self, block24: nn.Module, final_norm: nn.Module):
        super().__init__()
        self.block24 = block24
        self.final_norm = copy.deepcopy(final_norm)
        for p in self.final_norm.parameters():
            p.requires_grad_(False)
        self.slots = SlotAttention()
        self.decoder = SpatialBroadcastDecoder()

    def forward(self, block23_tokens: torch.Tensor, mask_only: bool = False):
        if block23_tokens.ndim != 3 or tuple(block23_tokens.shape[1:]) != (261, 1024):
            raise ValueError(f"Expected [B,261,1024], got {tuple(block23_tokens.shape)}")
        student_tokens = self.block24(block23_tokens)
        patches = self.final_norm(student_tokens)[:, 5:, :]
        slot_vectors, assignment = self.slots(patches)
        reconstruction, masks, slot_features, mask_logits = self.decoder(slot_vectors, decode_features=not mask_only)
        if tuple(masks.shape[1:]) != (8, 256):
            raise RuntimeError(f"Malformed decoder masks {tuple(masks.shape)}")
        output = {"teacher_space_patches": patches, "slot_vectors": slot_vectors,
                  "assignment": assignment, "masks": masks, "mask_logits": mask_logits,
                  "reconstruction": reconstruction}
        if not mask_only: output["slot_features"] = slot_features
        return output


def reconstruction_loss(output: dict[str, torch.Tensor], target: torch.Tensor):
    return F.mse_loss(output["reconstruction"].float(), target.detach().float())


def make_student(block24: nn.Module, final_norm: nn.Module) -> ObjectCentricStudent:
    """Explicitly train block 24 + slots + decoder, with final norm frozen."""
    return ObjectCentricStudent(block24, final_norm)
