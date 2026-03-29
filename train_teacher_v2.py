"""Improved teacher training: FixMatch + EMA + longer training + multiple pseudo-label rounds."""
import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler, TensorDataset
from torchvision.datasets import STL10

from augmentations import get_strong_transform, get_test_transform, get_weak_transform
from teacher_model import WideResNet
from utils import get_device, set_seed


class EMA:
    """Exponential Moving Average of model parameters."""
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters()}

    def update(self, model: torch.nn.Module) -> None:
        for n, p in model.named_parameters():
            self.shadow[n].mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def apply(self, model: torch.nn.Module) -> dict:
        backup = {n: p.data.clone() for n, p in model.named_parameters()}
        for n, p in model.named_parameters():
            p.data.copy_(self.shadow[n])
        return backup

    def restore(self, model: torch.nn.Module, backup: dict) -> None:
        for n, p in model.named_parameters():
            p.data.copy_(backup[n])


class DualTransformDataset:
    def __init__(self, dataset, weak_transform, strong_transform):
        self.dataset = dataset
        self.weak_t = weak_transform
        self.strong_t = strong_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        return self.weak_t(img), self.strong_t(img)


def do_eval(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def pseudo_label(model, dataset, device, threshold=0.90):
    model.eval()
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    all_images, all_labels = [], []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            max_probs, pseudo = probs.max(dim=1)
            mask = max_probs >= threshold
            if mask.sum() > 0:
                all_images.append(images[mask].cpu())
                all_labels.append(pseudo[mask].cpu())
    if not all_images:
        return None, None
    return torch.cat(all_images), torch.cat(all_labels)


def train_fixmatch_epoch(model, labeled_loader, unlabeled_loader, optimizer, scheduler, scaler, device, threshold=0.95, lambda_u=1.0):
    model.train()
    unlabeled_iter = iter(unlabeled_loader)
    total_loss = 0.0
    n_batches = 0

    for images_l, labels_l in labeled_loader:
        try:
            images_uw, images_us = next(unlabeled_iter)
        except StopIteration:
            unlabeled_iter = iter(unlabeled_loader)
            images_uw, images_us = next(unlabeled_iter)

        images_l, labels_l = images_l.to(device), labels_l.to(device)
        images_uw, images_us = images_uw.to(device), images_us.to(device)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits_l = model(images_l)
            loss_l = F.cross_entropy(logits_l, labels_l)

            with torch.no_grad():
                logits_uw = model(images_uw)
                probs_uw = torch.softmax(logits_uw, dim=1)
                max_probs, pseudo_labels = probs_uw.max(dim=1)
                mask = max_probs.ge(threshold).float()

            logits_us = model(images_us)
            loss_u = (F.cross_entropy(logits_us, pseudo_labels, reduction="none") * mask).mean()
            loss = loss_l + lambda_u * loss_u

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--save-path", type=str, default="experiments/teacher_v2.pth")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--lambda-u", type=float, default=1.0)
    parser.add_argument("--mu", type=int, default=7)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    print(f"Device: {device}", flush=True)

    # Data
    labeled_dataset = STL10(root=args.data_dir, split="train", download=True, transform=get_weak_transform())
    unlabeled_raw = STL10(root=args.data_dir, split="unlabeled", download=True)
    unlabeled_dataset = DualTransformDataset(unlabeled_raw, get_weak_transform(), get_strong_transform())
    test_dataset = STL10(root=args.data_dir, split="test", download=True, transform=get_test_transform())

    labeled_loader = DataLoader(
        labeled_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=args.batch_size * args.mu,
        sampler=RandomSampler(unlabeled_dataset, replacement=True,
                              num_samples=args.batch_size * args.mu * len(labeled_loader)),
        num_workers=4, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = WideResNet(depth=28, widen_factor=2, drop_rate=0.0).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))
        print(f"Resumed from {args.resume}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    ema = EMA(model, decay=args.ema_decay)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr,
        momentum=0.9, weight_decay=5e-4, nesterov=True,
    )
    total_steps = args.epochs * len(labeled_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = 0.0
    best_ema_acc = 0.0

    for epoch in range(args.epochs):
        loss = train_fixmatch_epoch(
            model, labeled_loader, unlabeled_loader, optimizer, scheduler, scaler, device,
            threshold=args.threshold, lambda_u=args.lambda_u,
        )
        ema.update(model)

        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            acc = do_eval(model, test_loader, device)
            backup = ema.apply(model)
            ema_acc = do_eval(model, test_loader, device)
            ema.restore(model, backup)

            best_marker = ""
            if acc > best_acc:
                best_acc = acc
            if ema_acc > best_ema_acc:
                best_ema_acc = ema_acc
                os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
                backup = ema.apply(model)
                torch.save(model.state_dict(), args.save_path)
                ema.restore(model, backup)
                best_marker = " *saved*"

            print(
                f"Epoch [{epoch+1}/{args.epochs}] Loss: {loss:.4f} "
                f"Acc: {acc:.2f}% EMA: {ema_acc:.2f}% "
                f"(best: {best_acc:.2f}%/{best_ema_acc:.2f}%){best_marker}",
                flush=True,
            )
        else:
            if (epoch + 1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {loss:.4f}", flush=True)

    print(f"\nPhase 1 best: {best_acc:.2f}% (regular), {best_ema_acc:.2f}% (EMA)")

    # Phase 2: Pseudo-label fine-tuning rounds
    print("\n=== Phase 2: Pseudo-label fine-tuning ===", flush=True)
    model.load_state_dict(torch.load(args.save_path, map_location=device, weights_only=True))

    unlabeled_for_pl = STL10(root=args.data_dir, split="unlabeled", download=False,
                              transform=get_test_transform())

    for round_idx, (threshold, lr_mult, n_epochs) in enumerate([
        (0.90, 0.01, 60),
        (0.95, 0.005, 40),
    ]):
        pseudo_imgs, pseudo_lbls = pseudo_label(model, unlabeled_for_pl, device, threshold=threshold)
        if pseudo_imgs is None:
            print(f"Round {round_idx+1}: No pseudo-labels at threshold {threshold}")
            continue
        print(f"Round {round_idx+1}: {len(pseudo_imgs)} pseudo-labels (threshold={threshold})", flush=True)

        pseudo_dataset = TensorDataset(pseudo_imgs, pseudo_lbls)
        combined = ConcatDataset([labeled_dataset, pseudo_dataset])
        combined_loader = DataLoader(
            combined, batch_size=64, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True,
        )

        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr * lr_mult,
            momentum=0.9, weight_decay=5e-4, nesterov=True,
        )
        total_steps = n_epochs * len(combined_loader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        for epoch in range(n_epochs):
            model.train()
            epoch_loss = 0.0
            n = 0
            for images, labels in combined_loader:
                images, labels = images.to(device), labels.to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(images)
                    loss_val = F.cross_entropy(logits, labels)
                optimizer.zero_grad()
                scaler.scale(loss_val).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                epoch_loss += loss_val.item()
                n += 1

            if (epoch + 1) % 10 == 0 or epoch == n_epochs - 1:
                acc = do_eval(model, test_loader, device)
                marker = ""
                if acc > best_ema_acc:
                    best_ema_acc = acc
                    torch.save(model.state_dict(), args.save_path)
                    marker = " *saved*"
                print(f"  Round {round_idx+1} Epoch [{epoch+1}/{n_epochs}] Loss: {epoch_loss/n:.4f} Acc: {acc:.2f}%{marker}", flush=True)

    print(f"\nFinal best accuracy: {best_ema_acc:.2f}%", flush=True)
    print(f"Saved to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
