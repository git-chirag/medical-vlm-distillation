"""Student networks (ResNet-18 by default; others for the capacity sweep) and the distillation losses."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from medical_vlm_distillation.teacher import prompt_logits

# Student backbones, smallest to largest. ResNet-18 is the main student; the others exist for the capacity sweep.
ARCHS = ("mobilenet_v3_small", "mobilenet_v3_large", "resnet18", "resnet34")
DEFAULT_ARCH = "resnet18"


def make_student(out_dim: int, arch: str = DEFAULT_ARCH) -> nn.Module:
    """ImageNet-initialized backbone with its classifier replaced by one fresh linear layer: 14 logits
    (supervised) or a 512-d embedding. For MobileNetV3 the whole classifier block (hidden layer + dropout) is
    replaced, so every student is backbone + a single linear head."""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")
    m = getattr(models, arch)(weights="IMAGENET1K_V1")
    if arch.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, out_dim)
    else:
        m.classifier = nn.Linear(m.classifier[0].in_features, out_dim)
    return m


def embedding_loss(s_emb: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
    """Arm A: cosine distance to the teacher image embedding."""
    return 1 - F.cosine_similarity(s_emb.float(), t_emb.float(), dim=-1).mean()


def score_loss(
    s_emb: torch.Tensor, t_emb: torch.Tensor, bank: torch.Tensor, seen: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Arm B: per-finding KL(teacher || student) over the (pos, neg) prompt pair.

    Both sides go through the frozen text bank (training template only, seen findings only). Logits use
    CheXzero's learned logit scale; AUROC is unchanged by this monotone rescaling, but it keeps the
    targets from collapsing to 0.5.
    """
    b = bank[:1, seen]
    t = (scale * prompt_logits(t_emb, b)).log_softmax(-1)
    s = (scale * prompt_logits(s_emb, b)).log_softmax(-1)
    return F.kl_div(s, t, log_target=True, reduction="none").sum(-1).mean()
