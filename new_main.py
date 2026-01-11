import os
import argparse
import time
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from torchvision.models import swin_s, Swin_S_Weights
from timm.loss import SoftTargetCrossEntropy

from config import get_config
from data_loader import build_loader


# =========================================================
# Token-SE block (SAFE for Swin)
# =========================================================
class TokenSE(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.GELU(),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, H, W, C)
        w = x.mean(dim=(1, 2))              # GAP over tokens
        w = self.fc(w).unsqueeze(1).unsqueeze(1)
        return x * w


# =========================================================
# Swin-S + Token-SE
# =========================================================
class SwinS_TokenSE(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = swin_s(weights=Swin_S_Weights.IMAGENET1K_V1)
        self.backbone.head = nn.Identity()

        self.token_se = TokenSE(dim=768)

        self.head = nn.Linear(768, num_classes)

    def forward(self, x):
        x = self.backbone.features(x)       # (B, H, W, C)
        x = self.token_se(x)
        x = x.mean(dim=(1, 2))              # GAP
        return self.head(x)


# =========================================================
# Layer-wise LR decay
# =========================================================
def get_layer_decay_params(model, base_lr, weight_decay, layer_decay=0.75):
    param_groups = []
    layers = []

    # Swin stages
    layers.extend(model.backbone.features)
    layers.append(model.head)

    num_layers = len(layers)

    for i, layer in enumerate(layers):
        lr = base_lr * (layer_decay ** (num_layers - i - 1))
        param_groups.append({
            "params": layer.parameters(),
            "lr": lr,
            "weight_decay": weight_decay
        })

    return param_groups


# =========================================================
# Training / Validation
# =========================================================
def train_epoch(model, loader, criterion, optimizer, device, mixup_fn=None):
    model.train()
    total_loss = 0.0

    for imgs, labels in tqdm(loader, leave=False):
        imgs, labels = imgs.to(device), labels.to(device)

        # Apply Mixup/Cutmix
        if mixup_fn is not None:
            imgs, labels = mixup_fn(imgs, labels)

        optimizer.zero_grad()
        out = model(imgs)

        loss = criterion(out, labels)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in tqdm(loader, leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = criterion(out, labels)
        total_loss += loss.item()

        pred = out.argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), 100.0 * correct / total


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--save-dir", type=str, default="./checkpoints")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint") # Added flag
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    config = get_config(args)
    _, _, train_loader, val_loader, mixup_fn = build_loader(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SwinS_TokenSE(config.MODEL.NUM_CLASSES).to(device)

    # ---- Optimizer with layer decay ----
    BASE_LR = 5e-5
    WEIGHT_DECAY = 0.01
    LAYER_DECAY = 0.75

    optimizer = torch.optim.AdamW(
        get_layer_decay_params(model, BASE_LR, WEIGHT_DECAY, LAYER_DECAY),
        betas=(0.9, 0.999)
    )

    criterion_train = SoftTargetCrossEntropy()
    criterion_val = nn.CrossEntropyLoss()

    # ---- Scheduler ----
    WARMUP_EPOCHS = 15
    FINAL_LR = 1e-7

    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LambdaLR(optimizer, lambda e: 0.1 + 0.9 * e / WARMUP_EPOCHS),
            CosineAnnealingLR(
                optimizer,
                T_max=args.epochs - WARMUP_EPOCHS,
                eta_min=FINAL_LR
            )
        ],
        milestones=[WARMUP_EPOCHS]
    )

    # ---- Resume Logic ----
    start_epoch = 0
    best_acc = 0.0
    checkpoint_path = os.path.join(args.save_dir, "latest_checkpoint.pth")

    if args.resume and os.path.exists(checkpoint_path):
        print(f"--- Resuming from checkpoint: {checkpoint_path} ---")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        print(f"--- Resumed at epoch {start_epoch} with best_acc {best_acc:.2f}% ---")

    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch [{epoch+1}/{args.epochs}]")

        train_loss = train_epoch(model, train_loader, criterion_train, optimizer, device, mixup_fn=mixup_fn)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion_val, device)

        scheduler.step()

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # Save latest state for resuming
        checkpoint_state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_acc': max(val_acc, best_acc),
        }
        torch.save(checkpoint_state, checkpoint_path)

        # Save best model separately
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best_swin_tokense.pth"))
            print(f"New best accuracy: {best_acc:.2f}%")

    print(f"\nTraining finished. Best Acc: {best_acc:.2f}%")