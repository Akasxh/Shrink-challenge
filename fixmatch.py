"""FixMatch semi-supervised training for WideResNet teacher on STL-10."""
import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from torchvision.datasets import STL10

from augmentations import get_strong_transform, get_test_transform, get_weak_transform
from teacher_model import WideResNet
from utils import get_device, set_seed


class DualTransformDataset:
    """Wraps a dataset to return both weak and strong augmentations."""

    def __init__(self, dataset, weak_transform, strong_transform):
        self.dataset = dataset
        self.weak_t = weak_transform
        self.strong_t = strong_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        return self.weak_t(img), self.strong_t(img)


def train_fixmatch(args):
    set_seed(42)
    device = get_device()
    print(f"Training on {device}")

    labeled_dataset = STL10(
        root=args.data_dir, split="train", download=True,
        transform=get_weak_transform(),
    )
    unlabeled_raw = STL10(root=args.data_dir, split="unlabeled", download=True)
    unlabeled_dataset = DualTransformDataset(
        unlabeled_raw, get_weak_transform(), get_strong_transform(),
    )
    test_dataset = STL10(
        root=args.data_dir, split="test", download=True,
        transform=get_test_transform(),
    )

    labeled_loader = DataLoader(
        labeled_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=args.batch_size * args.mu,
        sampler=RandomSampler(
            unlabeled_dataset, replacement=True,
            num_samples=args.batch_size * args.mu * len(labeled_loader),
        ),
        num_workers=4, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True,
    )

    model = WideResNet(depth=28, widen_factor=2, drop_rate=0.0).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Teacher params: {n_params:,}")

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr,
        momentum=0.9, weight_decay=5e-4, nesterov=True,
    )
    total_steps = args.epochs * len(labeled_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        unlabeled_iter = iter(unlabeled_loader)
        total_loss = 0.0
        n_batches = 0
        total_pseudo = 0.0

        for images_l, labels_l in labeled_loader:
            try:
                images_uw, images_us = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                images_uw, images_us = next(unlabeled_iter)

            images_l = images_l.to(device)
            labels_l = labels_l.to(device)
            images_uw = images_uw.to(device)
            images_us = images_us.to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits_l = model(images_l)
                loss_l = F.cross_entropy(logits_l, labels_l)

                with torch.no_grad():
                    logits_uw = model(images_uw)
                    probs_uw = torch.softmax(logits_uw, dim=1)
                    max_probs, pseudo_labels = probs_uw.max(dim=1)
                    mask = max_probs.ge(args.threshold).float()

                logits_us = model(images_us)
                loss_u = (F.cross_entropy(logits_us, pseudo_labels, reduction="none") * mask).mean()
                loss = loss_l + args.lambda_u * loss_u

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            n_batches += 1
            total_pseudo += mask.sum().item()

        avg_loss = total_loss / max(n_batches, 1)
        avg_pseudo = total_pseudo / max(n_batches, 1)

        if (epoch + 1) % args.eval_interval == 0 or epoch == args.epochs - 1:
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for imgs, lbls in test_loader:
                    imgs, lbls = imgs.to(device), lbls.to(device)
                    preds = model(imgs).argmax(dim=1)
                    correct += preds.eq(lbls).sum().item()
                    total += lbls.size(0)
            acc = 100.0 * correct / total
            print(
                f"Epoch [{epoch+1}/{args.epochs}] "
                f"Loss: {avg_loss:.4f} Pseudo/batch: {avg_pseudo:.0f} "
                f"Acc: {acc:.2f}%"
            )
            if acc > best_acc:
                best_acc = acc
                os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
                torch.save(model.state_dict(), args.save_path)
                print(f"  -> Saved best model ({acc:.2f}%)")
        else:
            print(
                f"Epoch [{epoch+1}/{args.epochs}] "
                f"Loss: {avg_loss:.4f} Pseudo/batch: {avg_pseudo:.0f}"
            )

    print(f"\nBest test accuracy: {best_acc:.2f}%")
    return best_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FixMatch Teacher Training")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--save-path", type=str, default="experiments/teacher.pth")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mu", type=int, default=7)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--lambda-u", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=5)
    args = parser.parse_args()
    train_fixmatch(args)
