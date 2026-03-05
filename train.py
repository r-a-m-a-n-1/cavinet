"""
train.py

Training script for CaVINet.

Paper settings:
    - Optimizer: SGD (mini-batch), lr=1e-3, decay=1e-6, batch_size=25
    - Loss weights: α:β:γ = 55:30:15 (0.55:0.30:0.15)
    - Orthogonality: Λ = 0.2
    - Dropout: 0.6
    - Data augmentation to expand pairs to ~401,769
    - VGGFace init, first 4 conv layers frozen

Usage:
    python train.py --data_dir ./CaVINet_Dataset --epochs 100
    python train.py --data_dir ./CaVINet_Dataset --resume ./checkpoints/best_model.pth
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Project imports
from data.dataset import get_dataloaders
from models.cavinet import build_cavinet
from models.losses import CaVINetLoss
from utils.metrics import (
    VerificationMeter, IdentificationMeter, LossMeter, AverageMeter
)
from utils.visualization import plot_training_curves


# ─────────────────────────────────────────────────────────────────────────────
# Argument Parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description='Train CaVINet for Caricature Verification & Identification'
    )

    # Data
    parser.add_argument('--data_dir',     type=str, required=True,
                        help='Path to CaVINet_Dataset folder')
    parser.add_argument('--img_size',     type=int, default=224)
    parser.add_argument('--num_workers',  type=int, default=4)

    # Model
    parser.add_argument('--feature_dim',  type=int, default=512,
                        help='ConvNet output feature dimension')
    parser.add_argument('--shared_dim',   type=int, default=256,
                        help='Shared subspace dimension')
    parser.add_argument('--specific_dim', type=int, default=128,
                        help='Modality-specific subspace dimension')
    parser.add_argument('--dropout',      type=float, default=0.6)
    parser.add_argument('--freeze_layers', type=int, default=4,
                        help='Conv layers to freeze (paper: 4)')
    parser.add_argument('--no_pretrained', action='store_true',
                        help='Do not use pretrained VGG16 weights')

    # Loss weights (paper optimal: 55:30:15)
    parser.add_argument('--alpha',        type=float, default=0.55,
                        help='Weight for verification loss')
    parser.add_argument('--beta',         type=float, default=0.30,
                        help='Weight for caricature ID loss')
    parser.add_argument('--gamma',        type=float, default=0.15,
                        help='Weight for visual ID loss')
    parser.add_argument('--lambda_ortho', type=float, default=0.2,
                        help='Lagrange multiplier for orthogonality')

    # Training
    parser.add_argument('--epochs',       type=int,   default=100)
    parser.add_argument('--batch_size',   type=int,   default=25,
                        help='Paper uses 25')
    parser.add_argument('--lr',           type=float, default=1e-3,
                        help='Learning rate (paper: 1e-3)')
    parser.add_argument('--weight_decay', type=float, default=1e-6,
                        help='L2 decay (paper: 1e-6)')
    parser.add_argument('--lr_step',      type=int,   default=30,
                        help='LR scheduler step size')
    parser.add_argument('--lr_gamma',     type=float, default=0.1,
                        help='LR scheduler decay factor')

    # Checkpointing
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints')
    parser.add_argument('--resume',         type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save_every',     type=int, default=5,
                        help='Save checkpoint every N epochs')

    # Logging
    parser.add_argument('--log_dir',      type=str, default='./logs')
    parser.add_argument('--results_dir',  type=str, default='./results')
    parser.add_argument('--seed',         type=int, default=42)

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Training & Validation Loops
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(
    model, loader, optimizer, criterion, device, epoch
) -> Dict:
    model.train()
    loss_meter = LossMeter()
    ver_meter  = VerificationMeter()
    car_meter  = IdentificationMeter('caricature')
    vis_meter  = IdentificationMeter('visual')

    pbar = tqdm(loader, desc=f'Train Epoch {epoch}', leave=False)

    for batch in pbar:
        caricature = batch['caricature'].to(device, non_blocking=True)
        visual     = batch['visual'].to(device, non_blocking=True)
        labels     = batch['label'].to(device, non_blocking=True)
        car_ids    = batch['caricature_id'].to(device, non_blocking=True)
        vis_ids    = batch['visual_id'].to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(caricature, visual)

        losses = criterion(outputs, labels, car_ids, vis_ids)

        losses['total'].backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        B = caricature.size(0)
        loss_meter.update(losses, n=B)
        ver_meter.update(outputs['verification_logits'], labels)
        car_meter.update(outputs['caricature_id_logits'], car_ids)
        vis_meter.update(outputs['visual_id_logits'], vis_ids)

        pbar.set_postfix({'loss': f"{losses['total'].item():.4f}"})

    avgs = loss_meter.get_avgs()
    ver_metrics  = ver_meter.compute()
    car_metrics  = car_meter.compute()
    vis_metrics  = vis_meter.compute()

    return {
        'loss':      avgs['total'],
        'ver_acc':   ver_metrics['accuracy'],
        'car_rank1': car_metrics['rank1'],
        'vis_rank1': vis_metrics['rank1'],
        'all_losses': avgs,
    }


@torch.no_grad()
def validate_epoch(
    model, loader, criterion, device, split_name='val'
) -> Dict:
    model.eval()
    loss_meter = LossMeter()
    ver_meter  = VerificationMeter()
    car_meter  = IdentificationMeter('caricature')
    vis_meter  = IdentificationMeter('visual')

    for batch in tqdm(loader, desc=f'  → {split_name}', leave=False):
        caricature = batch['caricature'].to(device, non_blocking=True)
        visual     = batch['visual'].to(device, non_blocking=True)
        labels     = batch['label'].to(device, non_blocking=True)
        car_ids    = batch['caricature_id'].to(device, non_blocking=True)
        vis_ids    = batch['visual_id'].to(device, non_blocking=True)

        outputs = model(caricature, visual)
        losses  = criterion(outputs, labels, car_ids, vis_ids)

        B = caricature.size(0)
        loss_meter.update(losses, n=B)
        ver_meter.update(outputs['verification_logits'], labels)
        car_meter.update(outputs['caricature_id_logits'], car_ids)
        vis_meter.update(outputs['visual_id_logits'], vis_ids)

    avgs        = loss_meter.get_avgs()
    ver_metrics = ver_meter.compute()
    car_metrics = car_meter.compute()
    vis_metrics = vis_meter.compute()

    return {
        'loss':      avgs['total'],
        'ver_acc':   ver_metrics['accuracy'],
        'ver_auc':   ver_metrics['auc'],
        'car_rank1': car_metrics['rank1'],
        'vis_rank1': vis_metrics['rank1'],
        'all_losses': avgs,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)

    # Directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(args.log_dir, 'train.log')),
            logging.StreamHandler(sys.stdout),
        ]
    )
    logger = logging.getLogger(__name__)

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    if device == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Data ──────────────────────────────────────────────────────────────────
    logger.info("Loading dataset...")
    loaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=args.img_size,
    )
    num_classes = loaders['num_classes']
    logger.info(f"Number of training classes: {num_classes}")

    # ── Model ─────────────────────────────────────────────────────────────────
    logger.info("Building CaVINet model...")
    model = build_cavinet(
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
        checkpoint_path=args.resume,
        device=device,
    )

    # ── Loss ──────────────────────────────────────────────────────────────────
    criterion = CaVINetLoss(
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        lambda_ortho=args.lambda_ortho,
    )
    logger.info(f"Loss weights — α:{args.alpha} β:{args.beta} γ:{args.gamma} Λ:{args.lambda_ortho}")

    # ── Optimizer (paper: SGD, lr=1e-3, decay=1e-6) ───────────────────────────
    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )

    # LR scheduler: step decay
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.lr_step,
        gamma=args.lr_gamma,
    )

    # ── TensorBoard ───────────────────────────────────────────────────────────
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, 'tensorboard'))

    # ── Training state ────────────────────────────────────────────────────────
    start_epoch = 1
    best_val_ver_acc = 0.0
    history = {
        'train_loss':        [],
        'val_loss':          [],
        'val_ver_acc_seen':  [],
        'val_ver_acc_unseen':[],
        'val_car_id_rank1':  [],
        'val_vis_id_rank1':  [],
    }

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        if 'epoch' in ckpt:
            start_epoch = ckpt['epoch'] + 1
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'history' in ckpt:
            history = ckpt['history']
        if 'best_val_ver_acc' in ckpt:
            best_val_ver_acc = ckpt['best_val_ver_acc']
        logger.info(f"Resumed from epoch {start_epoch}")

    # ── Main Loop ─────────────────────────────────────────────────────────────
    logger.info(f"\n{'='*60}")
    logger.info(f"Starting training: {args.epochs} epochs, batch_size={args.batch_size}")
    logger.info(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs + 1):
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"\n[Epoch {epoch}/{args.epochs}] LR={current_lr:.6f}")

        # ── Train ─────────────────────────────────────────────────────────────
        train_metrics = train_epoch(
            model, loaders['train'], optimizer, criterion, device, epoch
        )

        # ── Validate (Seen test set) ──────────────────────────────────────────
        val_metrics = validate_epoch(
            model, loaders['val'], criterion, device, split_name='val'
        )

        # ── Test (Seen + Unseen) every 5 epochs ───────────────────────────────
        test_seen_metrics   = None
        test_unseen_metrics = None
        if epoch % 5 == 0 or epoch == args.epochs:
            test_seen_metrics   = validate_epoch(model, loaders['test'],   criterion, device, 'test-seen')
            test_unseen_metrics = validate_epoch(model, loaders['unseen'], criterion, device, 'test-unseen')

        # ── LR schedule ───────────────────────────────────────────────────────
        scheduler.step()

        # ── Log metrics ───────────────────────────────────────────────────────
        logger.info(
            f"  Train | Loss: {train_metrics['loss']:.4f} | "
            f"Ver: {train_metrics['ver_acc']:.1f}% | "
            f"CarID: {train_metrics['car_rank1']:.1f}% | "
            f"VisID: {train_metrics['vis_rank1']:.1f}%"
        )
        logger.info(
            f"  Val   | Loss: {val_metrics['loss']:.4f} | "
            f"Ver: {val_metrics['ver_acc']:.1f}% (AUC: {val_metrics['ver_auc']:.1f}%) | "
            f"CarID: {val_metrics['car_rank1']:.1f}% | "
            f"VisID: {val_metrics['vis_rank1']:.1f}%"
        )

        if test_seen_metrics:
            logger.info(
                f"  Test-Seen   | Ver: {test_seen_metrics['ver_acc']:.1f}% | "
                f"CarID: {test_seen_metrics['car_rank1']:.1f}% | "
                f"VisID: {test_seen_metrics['vis_rank1']:.1f}%"
            )
        if test_unseen_metrics:
            logger.info(
                f"  Test-Unseen | Ver: {test_unseen_metrics['ver_acc']:.1f}% | "
                f"CarID: {test_unseen_metrics['car_rank1']:.1f}% | "
                f"VisID: {test_unseen_metrics['vis_rank1']:.1f}%"
            )

        # ── TensorBoard ───────────────────────────────────────────────────────
        writer.add_scalar('Loss/train',       train_metrics['loss'],      epoch)
        writer.add_scalar('Loss/val',         val_metrics['loss'],        epoch)
        writer.add_scalar('Accuracy/Ver_val', val_metrics['ver_acc'],     epoch)
        writer.add_scalar('Accuracy/CarID',   val_metrics['car_rank1'],   epoch)
        writer.add_scalar('Accuracy/VisID',   val_metrics['vis_rank1'],   epoch)
        writer.add_scalar('LR',               current_lr,                 epoch)

        # ── History ───────────────────────────────────────────────────────────
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_ver_acc_seen'].append(val_metrics['ver_acc'])
        history['val_ver_acc_unseen'].append(
            test_unseen_metrics['ver_acc'] if test_unseen_metrics else val_metrics['ver_acc']
        )
        history['val_car_id_rank1'].append(val_metrics['car_rank1'])
        history['val_vis_id_rank1'].append(val_metrics['vis_rank1'])

        # ── Save best model (no optimizer state = small file ~200MB) ─────────
        is_best = val_metrics['ver_acc'] > best_val_ver_acc
        if is_best:
            best_val_ver_acc = val_metrics['ver_acc']
            best_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics':      val_metrics,
                'best_val_ver_acc': best_val_ver_acc,
                'history':          history,
                'args':             vars(args),
                'num_classes':      num_classes,
            }, best_path)
            size_mb = os.path.getsize(best_path) / 1e6
            logger.info(f"  ★ New best model! Ver acc: {best_val_ver_acc:.1f}% → {best_path} ({size_mb:.0f}MB)")

        # ── Periodic checkpoint (no optimizer state = small file) ─────────────
        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.checkpoint_dir, f'epoch_{epoch:04d}.pth')
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics':      val_metrics,
                'best_val_ver_acc': best_val_ver_acc,
                'history':          history,
                'args':             vars(args),
                'num_classes':      num_classes,
            }, ckpt_path)
            size_mb = os.path.getsize(ckpt_path) / 1e6
            logger.info(f"  Saved checkpoint: {ckpt_path} ({size_mb:.0f}MB)")

        # ── Save training curves plot ─────────────────────────────────────────
        if epoch % 10 == 0:
            plot_training_curves(
                history,
                save_path=os.path.join(args.results_dir, 'training_curves.png')
            )

    # ── Final summary ─────────────────────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("Training complete!")
    logger.info(f"Best verification accuracy (val): {best_val_ver_acc:.1f}%")
    logger.info(f"Best model saved at: {args.checkpoint_dir}/best_model.pth")
    logger.info("="*60)

    writer.close()

    # Save history
    with open(os.path.join(args.results_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Final curve plot
    plot_training_curves(
        history,
        save_path=os.path.join(args.results_dir, 'training_curves_final.png')
    )


if __name__ == '__main__':
    main()