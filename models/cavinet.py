"""
models/cavinet.py

CaVINet Architecture — exactly as described in:
"Deep Cross Modal Learning for Caricature Verification and Identification"
ACM MM 2018

Architecture (4 Modules):
  Module 1: Two separate VGG-style ConvNets (untied weights) for caricature & visual
  Module 2: Orthogonal transformations S, Sc, Sv — shared & modality-specific features
  Module 3: Cross-modal Verification Network (FC layers + binary cross-entropy)
  Module 4: Two Identification Networks (FC layers + softmax) — caricature & visual

Key design choices from paper:
  - Untied weights between caricature and visual ConvNets (unlike prior work)
  - Orthogonality constraints: Sc^T·S = 0 and Sv^T·S = 0
  - Loss = α·L_ver + β·L_car_id + γ·L_vis_id + Λ·||Sc^T·S||² + Λ·||Sv^T·S||²
  - Optimal: α:β:γ = 55:30:15, Λ = 0.2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Module 1: VGG-based Feature Extractor (per modality)
# ─────────────────────────────────────────────────────────────────────────────

class ModalityEncoder(nn.Module):
    """
    VGG16-based encoder for one modality.
    Uses 13 conv layers of VGG (features only, no classifier).
    First 4 conv layers are frozen (low-level features shared across tasks).
    """

    def __init__(self, pretrained: bool = True, freeze_layers: int = 4):
        """
        Args:
            pretrained: Load ImageNet weights (we fine-tune on face data)
            freeze_layers: How many conv layers to freeze (paper: first 4)
        """
        super().__init__()

        # Load VGG16 backbone (using torchvision VGG16 as VGGFace proxy)
        vgg = models.vgg16(pretrained=pretrained)

        # Take only the feature layers (13 conv layers = features[0:30])
        # VGG16 features: 13 conv layers + ReLU + MaxPool = 31 layers
        self.features = vgg.features  # [0..30]

        # Global Average Pooling to get fixed-size feature vector
        self.gap = nn.AdaptiveAvgPool2d((7, 7))

        # Flatten + projection layer
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 512),
            nn.ReLU(inplace=True),
        )

        self.output_dim = 512

        # Freeze first N conv layers (paper freezes first 4)
        self._freeze_layers(freeze_layers)

    def _freeze_layers(self, n: int):
        """Freeze first n convolutional blocks."""
        # VGG16 conv structure: block1[0,2], block2[5,7], block3[10,12,14], ...
        # Count conv layers
        conv_count = 0
        for layer in self.features:
            if isinstance(layer, nn.Conv2d):
                conv_count += 1
                if conv_count <= n:
                    for p in layer.parameters():
                        p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224)
        Returns:
            features: (B, 512)
        """
        x = self.features(x)      # (B, 512, 7, 7)
        x = self.gap(x)           # (B, 512, 7, 7) — already 7x7 for 224 input
        x = self.projection(x)    # (B, 512)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Module 2: Orthogonal Transformation Layer
# ─────────────────────────────────────────────────────────────────────────────

class OrthogonalTransform(nn.Module):
    """
    Learnable linear transformation with orthogonality penalty support.

    Learns transformation matrices S, Sc, Sv where:
        F_c = X_c^T · S   (shared caricature features)
        F_v = X_v^T · S   (shared visual features)
        G_c = X_c^T · Sc  (caricature-specific features)
        G_v = X_v^T · Sv  (visual-specific features)

    Orthogonality: Sc^T · S = 0,  Sv^T · S = 0
    """

    def __init__(self, input_dim: int, shared_dim: int, specific_dim: int):
        """
        Args:
            input_dim: Dimension of ConvNet output features (e.g., 512)
            shared_dim: Dimension of shared subspace
            specific_dim: Dimension of modality-specific subspace
        """
        super().__init__()
        self.input_dim = input_dim
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim

        # Shared transformation matrix S: [input_dim × shared_dim]
        self.S = nn.Parameter(torch.randn(input_dim, shared_dim) * 0.01)

        # Caricature-specific transformation: [input_dim × specific_dim]
        self.Sc = nn.Parameter(torch.randn(input_dim, specific_dim) * 0.01)

        # Visual-specific transformation: [input_dim × specific_dim]
        self.Sv = nn.Parameter(torch.randn(input_dim, specific_dim) * 0.01)

        # Initialize with orthogonal matrices for better training start
        nn.init.orthogonal_(self.S)
        nn.init.orthogonal_(self.Sc)
        nn.init.orthogonal_(self.Sv)

    def compute_orthogonality_loss(self) -> torch.Tensor:
        """
        Compute ||Sc^T · S||² + ||Sv^T · S||²
        This is added to total loss with weight Λ.
        """
        # Normalize to avoid scale issues
        S_norm  = F.normalize(self.S,  dim=0)
        Sc_norm = F.normalize(self.Sc, dim=0)
        Sv_norm = F.normalize(self.Sv, dim=0)

        ortho_c = torch.mm(Sc_norm.t(), S_norm)   # [specific_dim × shared_dim]
        ortho_v = torch.mm(Sv_norm.t(), S_norm)   # [specific_dim × shared_dim]

        loss = torch.norm(ortho_c, p='fro') ** 2 + \
               torch.norm(ortho_v, p='fro') ** 2
        return loss

    def forward(
        self,
        Xc: torch.Tensor,
        Xv: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            Xc: Caricature features (B, input_dim)
            Xv: Visual features (B, input_dim)
        Returns:
            Fc: Shared caricature features (B, shared_dim)
            Fv: Shared visual features (B, shared_dim)
            Gc: Caricature-specific features (B, specific_dim)
            Gv: Visual-specific features (B, specific_dim)
        """
        # Shared representations
        Fc = torch.mm(Xc, self.S)   # (B, shared_dim)
        Fv = torch.mm(Xv, self.S)   # (B, shared_dim)

        # Modality-specific representations
        Gc = torch.mm(Xc, self.Sc)  # (B, specific_dim)
        Gv = torch.mm(Xv, self.Sv)  # (B, specific_dim)

        return Fc, Fv, Gc, Gv


# ─────────────────────────────────────────────────────────────────────────────
# Module 3: Verification Network
# ─────────────────────────────────────────────────────────────────────────────

class VerificationNetwork(nn.Module):
    """
    Cross-modal verification: determines if caricature and visual image
    are the same person.

    Input: concatenated shared representations [Fc || Fv]
    Output: binary probability (same / different identity)
    """

    def __init__(self, input_dim: int, hidden_dim: int = 512, dropout: float = 0.6):
        super().__init__()
        # Paper: 3 FC layers
        self.fc = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            # No sigmoid here — use BCEWithLogitsLoss for numerical stability
        )

    def forward(self, Fc: torch.Tensor, Fv: torch.Tensor) -> torch.Tensor:
        """
        Args:
            Fc: Shared caricature features (B, shared_dim)
            Fv: Shared visual features (B, shared_dim)
        Returns:
            logits: (B, 1) — positive logit means same identity
        """
        x = torch.cat([Fc, Fv], dim=1)  # (B, shared_dim * 2)
        return self.fc(x)


# ─────────────────────────────────────────────────────────────────────────────
# Module 4: Identification Network (per modality)
# ─────────────────────────────────────────────────────────────────────────────

class IdentificationNetwork(nn.Module):
    """
    Modality-specific identification: predicts identity class.

    Input: concatenated [shared + modality-specific] features [F || G]
    Output: class logits over num_classes identities
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 512,
        dropout: float = 0.6,
    ):
        super().__init__()
        # Paper: 3 FC layers with softmax
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
            # No softmax here — use CrossEntropyLoss
        )

    def forward(self, F: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        """
        Args:
            F: Shared features (B, shared_dim)
            G: Modality-specific features (B, specific_dim)
        Returns:
            logits: (B, num_classes)
        """
        x = torch.cat([F, G], dim=1)
        return self.fc(x)


# ─────────────────────────────────────────────────────────────────────────────
# CaVINet: Complete Architecture
# ─────────────────────────────────────────────────────────────────────────────

class CaVINet(nn.Module):
    """
    Complete CaVINet model.

    Handles both verification and identification simultaneously.

    Args:
        num_classes: Number of identity classes in training set
        feature_dim: Dimension of ConvNet output (default 512)
        shared_dim: Dimension of shared subspace (default 256)
        specific_dim: Dimension of modality-specific subspace (default 128)
        dropout: Dropout rate for FC layers (paper: 0.6)
        pretrained: Use ImageNet pretrained VGG16 weights
        freeze_layers: Number of conv layers to freeze (paper: 4)
    """

    def __init__(
        self,
        num_classes: int,
        feature_dim: int = 512,
        shared_dim:  int = 256,
        specific_dim: int = 128,
        dropout: float = 0.6,
        pretrained: bool = True,
        freeze_layers: int = 4,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.shared_dim  = shared_dim
        self.specific_dim = specific_dim

        # ── Module 1: Separate ConvNets (untied weights as per paper) ────────
        self.caricature_encoder = ModalityEncoder(pretrained, freeze_layers)
        self.visual_encoder     = ModalityEncoder(pretrained, freeze_layers)

        # ── Module 2: Orthogonal Transformations ─────────────────────────────
        self.ortho_transform = OrthogonalTransform(
            input_dim=feature_dim,
            shared_dim=shared_dim,
            specific_dim=specific_dim,
        )

        # ── Module 3: Verification Network ───────────────────────────────────
        self.verification_net = VerificationNetwork(
            input_dim=shared_dim,
            hidden_dim=512,
            dropout=dropout,
        )

        # ── Module 4: Identification Networks (per modality) ─────────────────
        combined_dim = shared_dim + specific_dim
        self.caricature_id_net = IdentificationNetwork(
            input_dim=combined_dim,
            num_classes=num_classes,
            hidden_dim=512,
            dropout=dropout,
        )
        self.visual_id_net = IdentificationNetwork(
            input_dim=combined_dim,
            num_classes=num_classes,
            hidden_dim=512,
            dropout=dropout,
        )

    def forward(
        self,
        caricature: torch.Tensor,
        visual: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            caricature: (B, 3, 224, 224)
            visual:     (B, 3, 224, 224)

        Returns dict with:
            'verification_logits': (B, 1)
            'caricature_id_logits': (B, num_classes)
            'visual_id_logits': (B, num_classes)
            'Fc': shared caricature features (B, shared_dim)
            'Fv': shared visual features (B, shared_dim)
            'Gc': caricature-specific features (B, specific_dim)
            'Gv': visual-specific features (B, specific_dim)
            'ortho_loss': scalar orthogonality penalty
        """
        # ── Module 1: Extract ConvNet features ───────────────────────────────
        Xc = self.caricature_encoder(caricature)  # (B, feature_dim)
        Xv = self.visual_encoder(visual)          # (B, feature_dim)

        # ── Module 2: Orthogonal transformations ─────────────────────────────
        Fc, Fv, Gc, Gv = self.ortho_transform(Xc, Xv)

        # ── Module 3: Verification ────────────────────────────────────────────
        ver_logits = self.verification_net(Fc, Fv)  # (B, 1)

        # ── Module 4: Identification ──────────────────────────────────────────
        car_id_logits = self.caricature_id_net(Fc, Gc)  # (B, num_classes)
        vis_id_logits = self.visual_id_net(Fv, Gv)      # (B, num_classes)

        # Orthogonality loss (returned for use in training loop)
        ortho_loss = self.ortho_transform.compute_orthogonality_loss()

        return {
            'verification_logits':  ver_logits.squeeze(1),  # (B,)
            'caricature_id_logits': car_id_logits,
            'visual_id_logits':     vis_id_logits,
            'Fc':         Fc,
            'Fv':         Fv,
            'Gc':         Gc,
            'Gv':         Gv,
            'ortho_loss': ortho_loss,
        }

    def encode_caricature(self, caricature: torch.Tensor) -> torch.Tensor:
        """
        Encode caricature to shared representation (for retrieval/demo).
        Returns shared feature Fc.
        """
        Xc = self.caricature_encoder(caricature)
        Fc = torch.mm(Xc, self.ortho_transform.S)
        return Fc

    def encode_visual(self, visual: torch.Tensor) -> torch.Tensor:
        """
        Encode visual image to shared representation (for retrieval/demo).
        Returns shared feature Fv.
        """
        Xv = self.visual_encoder(visual)
        Fv = torch.mm(Xv, self.ortho_transform.S)
        return Fv

    def verify(
        self,
        caricature: torch.Tensor,
        visual: torch.Tensor,
    ) -> torch.Tensor:
        """
        Verify if caricature and visual image are the same person.
        Returns probability in [0, 1].
        """
        out = self.forward(caricature, visual)
        return torch.sigmoid(out['verification_logits'])

    def get_similarity(
        self,
        caricature: torch.Tensor,
        visual: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute cosine similarity between shared representations.
        Useful for ranking gallery images.
        """
        Fc = self.encode_caricature(caricature)
        Fv = self.encode_visual(visual)
        return F.cosine_similarity(Fc, Fv, dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

def build_cavinet(
    num_classes: int,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: str = 'cpu',
) -> CaVINet:
    """Build and optionally load a CaVINet model."""
    model = CaVINet(
        num_classes=num_classes,
        feature_dim=512,
        shared_dim=256,
        specific_dim=128,
        dropout=0.6,
        pretrained=pretrained,
        freeze_layers=4,
    ).to(device)

    if checkpoint_path is not None:
        print(f"[Model] Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(state_dict, strict=False)
        print(f"[Model] Loaded checkpoint (epoch {ckpt.get('epoch', '?')})")

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total params: {total_params:,} | Trainable: {trainable:,}")

    return model
