"""
models/losses.py

Loss functions for CaVINet as defined in the paper.

Overall loss:
    L = α·L_verification + β·L_caricature_id + γ·L_visual_id
      + Λ·||Sc^T·S||² + Λ·||Sv^T·S||²

where:
    L_verification  = Binary Cross Entropy (label: same/different identity)
    L_caricature_id = Softmax Cross Entropy (label: identity class)
    L_visual_id     = Softmax Cross Entropy (label: identity class)

Paper optimal weights: α:β:γ = 55:30:15, Λ = 0.2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class CaVINetLoss(nn.Module):
    """
    Combined loss function for CaVINet.

    Args:
        alpha: Weight for verification loss (paper: 0.55)
        beta:  Weight for caricature identification loss (paper: 0.30)
        gamma: Weight for visual identification loss (paper: 0.15)
        lambda_ortho: Weight for orthogonality constraint (paper: 0.2)
    """

    def __init__(
        self,
        alpha: float = 0.55,
        beta:  float = 0.30,
        gamma: float = 0.15,
        lambda_ortho: float = 0.2,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma
        self.lambda_ortho = lambda_ortho

        # Loss functions
        # BCEWithLogitsLoss = sigmoid + BCE (more numerically stable)
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.ce_loss  = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels:       torch.Tensor,    # (B,) binary: 1=same, 0=different
        caricature_ids: torch.Tensor,  # (B,) identity class index
        visual_ids:     torch.Tensor,  # (B,) identity class index
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total CaVINet loss.

        Args:
            outputs: Dict from CaVINet.forward()
            labels: Binary verification labels (B,)
            caricature_ids: Caricature identity labels (B,)
            visual_ids: Visual identity labels (B,)

        Returns:
            Dict with 'total', 'verification', 'car_id', 'vis_id', 'ortho'
        """
        # ── L_verification (binary cross-entropy) ────────────────────────────
        L_ver = self.bce_loss(
            outputs['verification_logits'],
            labels.float()
        )

        # ── L_caricature_id (softmax cross-entropy) ───────────────────────────
        L_car_id = self.ce_loss(
            outputs['caricature_id_logits'],
            caricature_ids
        )

        # ── L_visual_id (softmax cross-entropy) ───────────────────────────────
        L_vis_id = self.ce_loss(
            outputs['visual_id_logits'],
            visual_ids
        )

        # ── Orthogonality constraint ───────────────────────────────────────────
        L_ortho = outputs['ortho_loss']

        # ── Total weighted loss ───────────────────────────────────────────────
        L_total = (
            self.alpha * L_ver +
            self.beta  * L_car_id +
            self.gamma * L_vis_id +
            self.lambda_ortho * L_ortho
        )

        return {
            'total':         L_total,
            'verification':  L_ver,
            'car_id':        L_car_id,
            'vis_id':        L_vis_id,
            'ortho':         L_ortho,
        }


class TripletVerificationLoss(nn.Module):
    """
    Alternative: Triplet loss for verification (not used in paper,
    but useful as a comparison baseline).
    """

    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.triplet_loss = nn.TripletMarginLoss(margin=margin, p=2)

    def forward(self, anchor, positive, negative):
        return self.triplet_loss(anchor, positive, negative)
