"""Multimodal fusion model: DNA foundation model + virulence panel + host/geo covariates.

Designed specifically for partially observed clinical cohorts (such as HpGP Phase 1 where
host age/sex are mostly missing while bacterial genomes are complete):
  - Explicit modality-availability masks avoid zero-filling distortion.
  - Supports 'concat' baseline and 'gated_film' (FiLM conditioning + learned modality gating).
  - Includes gradient-based modality attribution for auditing bacterial vs demographic reliance.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultimodalFusionNet(nn.Module):
    """Fuses genome FM embeddings, curated virulence features, and host/geo metadata."""

    def __init__(
        self,
        dna_dim: int,
        virulence_dim: int,
        host_geo_dim: int,
        *,
        hidden_dim: int = 128,
        num_classes: int = 2,
        fusion_type: str = "gated_film",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if fusion_type not in {"concat", "gated_film"}:
            raise ValueError(f"Unsupported fusion_type: {fusion_type!r}")
        self.fusion_type = fusion_type
        self.hidden_dim = hidden_dim

        self.dna_enc = ModalityEncoder(dna_dim, hidden_dim, dropout=dropout)
        self.vir_enc = ModalityEncoder(virulence_dim, hidden_dim, dropout=dropout)
        self.host_enc = ModalityEncoder(host_geo_dim, hidden_dim, dropout=dropout)

        if fusion_type == "gated_film":
            # Host/geo & virulence modestly modulate DNA FM representation via FiLM when present.
            self.film_gamma = nn.Linear(hidden_dim * 2, hidden_dim)
            self.film_beta = nn.Linear(hidden_dim * 2, hidden_dim)
            self.gate_logits = nn.Linear(hidden_dim * 3, 3)
            head_in = hidden_dim
        else:
            head_in = hidden_dim * 3

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(
        self,
        dna_emb: torch.Tensor,
        virulence: torch.Tensor,
        host_geo: torch.Tensor,
        modality_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass.

        Args:
            dna_emb: (B, dna_dim)
            virulence: (B, virulence_dim)
            host_geo: (B, host_geo_dim)
            modality_mask: optional binary float tensor (B, 3) for [dna, virulence, host_geo].
                1.0 = modality observed; 0.0 = modality missing/dropped.
        """
        batch_size = dna_emb.shape[0]
        if modality_mask is None:
            modality_mask = torch.ones((batch_size, 3), device=dna_emb.device, dtype=dna_emb.dtype)
        m_dna = modality_mask[:, 0:1]
        m_vir = modality_mask[:, 1:2]
        m_host = modality_mask[:, 2:3]

        h_dna = self.dna_enc(dna_emb) * m_dna
        h_vir = self.vir_enc(virulence) * m_vir
        h_host = self.host_enc(host_geo) * m_host

        if self.fusion_type == "gated_film":
            ctx = torch.cat([h_vir, h_host], dim=-1)
            gamma = 1.0 + 0.5 * torch.tanh(self.film_gamma(ctx))
            beta = 0.5 * torch.tanh(self.film_beta(ctx))
            # Only apply FiLM modulation if DNA modality is present
            h_dna_mod = (gamma * h_dna + beta) * m_dna

            raw_gates = self.gate_logits(torch.cat([h_dna_mod, h_vir, h_host], dim=-1))
            masked_gates = raw_gates.masked_fill(modality_mask <= 0.0, -1e4)
            weights = torch.softmax(masked_gates, dim=-1)
            fused = (
                weights[:, 0:1] * h_dna_mod
                + weights[:, 1:2] * h_vir
                + weights[:, 2:3] * h_host
            )
            aux = {"modality_weights": weights}
        else:
            fused = torch.cat([h_dna, h_vir, h_host], dim=-1)
            norm = modality_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            aux = {"modality_weights": modality_mask / norm}

        logits = self.head(fused)
        return logits, aux


def attribute_modalities(
    model: MultimodalFusionNet,
    dna_emb: torch.Tensor,
    virulence: torch.Tensor,
    host_geo: torch.Tensor,
    *,
    target_class: int = 1,
    modality_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute mean L1 gradient-times-input attribution per modality for confounding audits."""
    was_training = model.training
    model.eval()

    x_dna = dna_emb.detach().clone().requires_grad_(True)
    x_vir = virulence.detach().clone().requires_grad_(True)
    x_host = host_geo.detach().clone().requires_grad_(True)

    logits, aux = model(x_dna, x_vir, x_host, modality_mask=modality_mask)
    score = logits[:, target_class].sum()
    model.zero_grad(set_to_none=True)
    score.backward()

    scores = {
        "dna_grad_x_input": float((x_dna.grad * x_dna).abs().sum(dim=-1).mean().item()),
        "virulence_grad_x_input": float((x_vir.grad * x_vir).abs().sum(dim=-1).mean().item()),
        "host_geo_grad_x_input": float((x_host.grad * x_host).abs().sum(dim=-1).mean().item()),
    }
    total = sum(scores.values()) + 1e-12
    scores.update(
        {
            "dna_share": scores["dna_grad_x_input"] / total,
            "virulence_share": scores["virulence_grad_x_input"] / total,
            "host_geo_share": scores["host_geo_grad_x_input"] / total,
            "mean_gate_dna": float(aux["modality_weights"][:, 0].mean().item()),
            "mean_gate_virulence": float(aux["modality_weights"][:, 1].mean().item()),
            "mean_gate_host_geo": float(aux["modality_weights"][:, 2].mean().item()),
        }
    )

    if was_training:
        model.train()
    return scores
