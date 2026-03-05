"""
utils/metrics.py

Evaluation metrics for CaVINet:
    - Verification accuracy (seen & unseen identities)
    - Rank-1 accuracy for identification
    - CMC curve
    - Confusion matrix utilities
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)


# ─────────────────────────────────────────────────────────────────────────────
# Verification Metrics
# ─────────────────────────────────────────────────────────────────────────────

class VerificationMeter:
    """Tracks verification metrics over an epoch."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.preds  = []   # predicted probabilities
        self.labels = []   # ground truth (0 or 1)

    def update(self, logits: torch.Tensor, labels: torch.Tensor):
        """
        Args:
            logits: (B,) raw logits
            labels: (B,) binary ground truth
        """
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        gt    = labels.detach().cpu().numpy()
        self.preds.extend(probs.tolist())
        self.labels.extend(gt.tolist())

    def compute(self) -> Dict[str, float]:
        """Compute verification metrics."""
        preds  = np.array(self.preds)
        labels = np.array(self.labels)

        # Binary accuracy at threshold 0.5
        binary_preds = (preds >= 0.5).astype(int)
        accuracy = accuracy_score(labels, binary_preds) * 100

        # Find best threshold by accuracy
        best_acc = 0.0
        best_thresh = 0.5
        for thresh in np.arange(0.1, 0.9, 0.05):
            bp = (preds >= thresh).astype(int)
            acc = accuracy_score(labels, bp) * 100
            if acc > best_acc:
                best_acc = acc
                best_thresh = thresh

        # AUC
        try:
            auc = roc_auc_score(labels, preds)
        except Exception:
            auc = 0.0

        # Average precision
        try:
            ap = average_precision_score(labels, preds)
        except Exception:
            ap = 0.0

        return {
            'accuracy':       accuracy,
            'best_accuracy':  best_acc,
            'best_threshold': best_thresh,
            'auc':            auc * 100,
            'avg_precision':  ap * 100,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Identification Metrics
# ─────────────────────────────────────────────────────────────────────────────

class IdentificationMeter:
    """Tracks identification metrics (Rank-1, Rank-5, Rank-10)."""

    def __init__(self, name: str = ''):
        self.name = name
        self.reset()

    def reset(self):
        self.all_logits = []
        self.all_labels = []

    def update(self, logits: torch.Tensor, labels: torch.Tensor):
        """
        Args:
            logits: (B, num_classes)
            labels: (B,) integer class labels
        """
        self.all_logits.append(logits.detach().cpu())
        self.all_labels.append(labels.detach().cpu())

    def compute(self) -> Dict[str, float]:
        """Compute rank-based identification accuracy."""
        if not self.all_logits:
            return {'rank1': 0.0, 'rank5': 0.0, 'rank10': 0.0}

        logits = torch.cat(self.all_logits, dim=0).numpy()  # (N, C)
        labels = torch.cat(self.all_labels, dim=0).numpy()  # (N,)

        # Rank-k accuracy
        sorted_preds = np.argsort(-logits, axis=1)  # descending

        rank1  = np.mean(sorted_preds[:, 0]   == labels) * 100
        rank5  = np.mean(np.any(sorted_preds[:, :5]  == labels[:, None], axis=1)) * 100
        rank10 = np.mean(np.any(sorted_preds[:, :10] == labels[:, None], axis=1)) * 100

        # Top-1 accuracy (same as Rank-1 for identification)
        top1_preds = sorted_preds[:, 0]
        acc = accuracy_score(labels, top1_preds) * 100

        return {
            'rank1':  rank1,
            'rank5':  rank5,
            'rank10': rank10,
            'accuracy': acc,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Loss Meter (running average)
# ─────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    """Running average of a scalar metric."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.avg   = 0.0
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / (self.count + 1e-8)


class LossMeter:
    """Tracks all CaVINet loss components."""

    def __init__(self):
        self.keys = ['total', 'verification', 'car_id', 'vis_id', 'ortho']
        self.meters = {k: AverageMeter() for k in self.keys}

    def reset(self):
        for m in self.meters.values():
            m.reset()

    def update(self, loss_dict: Dict[str, torch.Tensor], n: int = 1):
        for key in self.keys:
            if key in loss_dict:
                val = loss_dict[key].item() if torch.is_tensor(loss_dict[key]) else loss_dict[key]
                self.meters[key].update(val, n)

    def get_avgs(self) -> Dict[str, float]:
        return {k: self.meters[k].avg for k in self.keys}

    def __str__(self) -> str:
        avgs = self.get_avgs()
        return (f"Loss: {avgs['total']:.4f} "
                f"[Ver: {avgs['verification']:.4f} | "
                f"CarID: {avgs['car_id']:.4f} | "
                f"VisID: {avgs['vis_id']:.4f} | "
                f"Ortho: {avgs['ortho']:.4f}]")


# ─────────────────────────────────────────────────────────────────────────────
# CMC Curve for Retrieval
# ─────────────────────────────────────────────────────────────────────────────

def compute_cmc_curve(
    query_features: np.ndarray,    # (Q, D)
    gallery_features: np.ndarray,  # (G, D)
    query_labels: np.ndarray,      # (Q,)
    gallery_labels: np.ndarray,    # (G,)
    max_rank: int = 20,
) -> np.ndarray:
    """
    Compute Cumulative Matching Characteristic (CMC) curve.
    Returns array of rank-k accuracies for k=1..max_rank.
    """
    Q = len(query_features)
    cmc = np.zeros(max_rank)

    for i in range(Q):
        # Cosine similarity
        dists = np.dot(query_features[i], gallery_features.T)
        sorted_idx = np.argsort(-dists)

        for k in range(max_rank):
            if gallery_labels[sorted_idx[k]] == query_labels[i]:
                cmc[k:] += 1
                break

    cmc = cmc / Q * 100  # Convert to percentage
    return cmc
