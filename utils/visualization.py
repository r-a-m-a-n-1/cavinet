"""
utils/visualization.py

Visualization utilities for CaVINet:
    - Saliency maps (gradient-based, as in paper Section 5.3)
    - Rectified gradient visualization
    - Top-K retrieval results display
    - Training curves plotting
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Optional, Dict, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF


# ─────────────────────────────────────────────────────────────────────────────
# Saliency Map (as described in paper Section 5.3)
# ─────────────────────────────────────────────────────────────────────────────

def compute_saliency_map(
    model: torch.nn.Module,
    image: torch.Tensor,        # (1, 3, H, W) — single image
    target_class: int,
    modality: str = 'caricature',  # 'caricature' or 'visual'
    device: str = 'cpu',
) -> np.ndarray:
    """
    Compute gradient-based saliency map for an image.
    Uses rectified gradient (only positive gradients) as in paper.

    Returns:
        saliency: (H, W) normalized saliency map
    """
    model.eval()
    image = image.to(device).requires_grad_(True)

    # Create dummy paired image
    dummy = torch.zeros_like(image)

    if modality == 'caricature':
        output = model(image, dummy)
        logits = output['caricature_id_logits']
    else:
        output = model(dummy, image)
        logits = output['visual_id_logits']

    # Backprop w.r.t. target class score
    model.zero_grad()
    score = logits[0, target_class]
    score.backward()

    # Rectified gradient saliency (only positive gradients)
    saliency = image.grad.data[0]  # (3, H, W)
    saliency = torch.clamp(saliency, min=0)  # Rectify
    saliency = saliency.max(dim=0)[0]        # Max over channels → (H, W)
    saliency = saliency.cpu().numpy()

    # Normalize to [0, 1]
    if saliency.max() > 0:
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

    return saliency


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval Results Visualization
# ─────────────────────────────────────────────────────────────────────────────

def plot_retrieval_results(
    query_path: str,
    results: List[Dict],         # List of {'path', 'identity', 'score', 'rank'}
    save_path: str,
    title: str = 'CaVINet Retrieval Results',
    top_k: int = 5,
):
    """
    Plot caricature query image and top-K retrieved real photos.

    Args:
        query_path: Path to query caricature image
        results: Sorted list of retrieval results (best first)
        save_path: Where to save the plot
        title: Plot title
        top_k: Number of top results to show
    """
    n_cols = top_k + 1  # query + top_k results
    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 4))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # Show query caricature
    query_img = Image.open(query_path).convert('RGB')
    axes[0].imshow(query_img)
    axes[0].set_title('Query\n(Caricature)', fontsize=10, color='blue')
    axes[0].axis('off')

    # Show top-K retrieved real images
    for i, result in enumerate(results[:top_k]):
        ax = axes[i + 1]
        try:
            img = Image.open(result['path']).convert('RGB')
            ax.imshow(img)
        except Exception:
            ax.text(0.5, 0.5, 'Not found', ha='center', va='center')

        color = 'green' if result.get('correct', False) else 'red'
        ax.set_title(
            f"Rank {result['rank']}\n{result['identity']}\n"
            f"Score: {result['score']:.3f}",
            fontsize=8, color=color
        )
        ax.axis('off')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[Viz] Saved retrieval results: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Training Curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: str,
):
    """
    Plot training/validation curves for all tracked metrics.

    Args:
        history: Dict with keys like 'train_loss', 'val_ver_acc', etc.
        save_path: Output PNG path
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('CaVINet Training Progress', fontsize=14)

    plot_configs = [
        ('train_loss',          axes[0, 0], 'Total Loss',       'blue'),
        ('val_ver_acc_seen',    axes[0, 1], 'Verification Acc (Seen)', 'green'),
        ('val_ver_acc_unseen',  axes[0, 2], 'Verification Acc (Unseen)', 'orange'),
        ('val_car_id_rank1',    axes[1, 0], 'Caricature ID Rank-1', 'red'),
        ('val_vis_id_rank1',    axes[1, 1], 'Visual ID Rank-1',    'purple'),
        ('val_loss',            axes[1, 2], 'Validation Loss',   'brown'),
    ]

    for key, ax, ylabel, color in plot_configs:
        if key in history and len(history[key]) > 0:
            epochs = range(1, len(history[key]) + 1)
            ax.plot(epochs, history[key], color=color, linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel)
            ax.grid(True, alpha=0.3)
            if 'acc' in key or 'rank' in key:
                ax.set_ylim(0, 100)
                ax.axhline(y=91 if 'ver' in key else 85,
                          color='black', linestyle='--', alpha=0.3,
                          label='Paper target')
                ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, f'No data\n({key})',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(ylabel)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[Viz] Saved training curves: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Confusion Matrix Visualization (True/False Positive/Negative)
# ─────────────────────────────────────────────────────────────────────────────

def plot_verification_examples(
    true_positives:  List[Tuple[str, str]],
    true_negatives:  List[Tuple[str, str]],
    false_positives: List[Tuple[str, str]],
    false_negatives: List[Tuple[str, str]],
    save_path: str,
    n_per_category: int = 3,
):
    """
    Plot examples of TP, TN, FP, FN like Figure 9 in the paper.
    """
    categories = [
        (true_positives[:n_per_category],  'True Positives',  'green'),
        (true_negatives[:n_per_category],  'True Negatives',  'blue'),
        (false_positives[:n_per_category], 'False Positives', 'orange'),
        (false_negatives[:n_per_category], 'False Negatives', 'red'),
    ]

    n_rows = 4 * 2   # 4 categories, 2 images per pair (car + visual)
    n_cols = n_per_category

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 2.5 * n_rows))
    fig.suptitle('CaVINet Verification Examples', fontsize=14)

    for cat_idx, (pairs, label, color) in enumerate(categories):
        row_base = cat_idx * 2
        for col_idx in range(n_per_category):
            ax_car = axes[row_base,     col_idx]
            ax_vis = axes[row_base + 1, col_idx]

            if col_idx < len(pairs):
                car_path, vis_path = pairs[col_idx]
                try:
                    ax_car.imshow(Image.open(car_path).convert('RGB'))
                except Exception:
                    ax_car.text(0.5, 0.5, 'N/A', ha='center', va='center')
                try:
                    ax_vis.imshow(Image.open(vis_path).convert('RGB'))
                except Exception:
                    ax_vis.text(0.5, 0.5, 'N/A', ha='center', va='center')

                if col_idx == n_per_category // 2:
                    ax_car.set_title(f'{label} (Caricature)', color=color, fontsize=9)
                    ax_vis.set_title(f'{label} (Visual)',     color=color, fontsize=9)
            else:
                ax_car.axis('off')
                ax_vis.axis('off')

            ax_car.axis('off')
            ax_vis.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Tensor → displayable image
# ─────────────────────────────────────────────────────────────────────────────

def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized image tensor (C, H, W) to a uint8 numpy array."""
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = std * img + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img
