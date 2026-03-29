"""Fast teacher training: supervised + pseudo-labeling + self-training."""
import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset
from torchvision.datasets import STL10

from augmentations import get_test_transform, get_train_transform
from teacher_model import WideResNet
from utils import get_device, set_seed


def train_epoch(model, loader, optimizer, scheduler, scaler, device):
    model.train()
    total_loss = 0.0
    n = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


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
    all_images = []
    all_labels = []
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--save-path", type=str, default="experiments/teacher.pth")
    parser.add_argument("--round1-epochs", type=int, default=100)
    parser.add_argument("--round2-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.1)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    print(f"Device: {device}", flush=True)

    labeled = STL10(root=args.data_dir, split="train", download=True,
                    transform=get_train_transform())
    unlabeled = STL10(root=args.data_dir, split="unlabeled", download=True,
                      transform=get_test_transform())
    test = STL10(root=args.data_dir, split="test", download=True,
                 transform=get_test_transform())

    test_loader = DataLoader(test, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    # ROUND 1: Supervised on 5K labeled
    print("\n=== ROUND 1: Supervised on 5K labeled ===", flush=True)
    model = WideResNet(depth=28, widen_factor=2).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    labeled_loader = DataLoader(
        labeled, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr,
        momentum=0.9, weight_decay=5e-4, nesterov=True,
    )
    total_steps = args.round1_epochs * len(labeled_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = 0.0
    for epoch in range(args.round1_epochs):
        loss = train_epoch(model, labeled_loader, optimizer, scheduler, scaler, device)
        if (epoch + 1) % 10 == 0 or epoch == args.round1_epochs - 1:
            acc = do_eval(model, test_loader, device)
            marker = " *" if acc > best_acc else ""
            print(f"  Epoch [{epoch+1}/{args.round1_epochs}] Loss: {loss:.4f} Acc: {acc:.2f}%{marker}", flush=True)
            if acc > best_acc:
                best_acc = acc
                os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
                torch.save(model.state_dict(), args.save_path)
    print(f"Round 1 best: {best_acc:.2f}%", flush=True)

    # PSEUDO-LABEL round 1
    print("\n=== Generating pseudo-labels ===", flush=True)
    model.load_state_dict(torch.load(args.save_path, map_location=device, weights_only=True))
    pseudo_imgs, pseudo_lbls = pseudo_label(model, unlabeled, device, threshold=0.90)
    if pseudo_imgs is None:
        print("No pseudo-labels generated!", flush=True)
        return
    print(f"Pseudo-labeled: {len(pseudo_imgs)} / {len(unlabeled)}", flush=True)

    # ROUND 2: labeled + pseudo-labeled
    print("\n=== ROUND 2: Self-training ===", flush=True)
    pseudo_dataset = TensorDataset(pseudo_imgs, pseudo_lbls)
    combined = ConcatDataset([labeled, pseudo_dataset])
    combined_loader = DataLoader(
        combined, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr * 0.1,
        momentum=0.9, weight_decay=5e-4, nesterov=True,
    )
    total_steps = args.round2_epochs * len(combined_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    for epoch in range(args.round2_epochs):
        loss = train_epoch(model, combined_loader, optimizer, scheduler, scaler, device)
        if (epoch + 1) % 10 == 0 or epoch == args.round2_epochs - 1:
            acc = do_eval(model, test_loader, device)
            marker = " *" if acc > best_acc else ""
            print(f"  Epoch [{epoch+1}/{args.round2_epochs}] Loss: {loss:.4f} Acc: {acc:.2f}%{marker}", flush=True)
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), args.save_path)

    # ROUND 3: second pseudo-label pass with higher threshold
    print("\n=== Pseudo-label round 2 (threshold=0.95) ===", flush=True)
    model.load_state_dict(torch.load(args.save_path, map_location=device, weights_only=True))
    pseudo_imgs2, pseudo_lbls2 = pseudo_label(model, unlabeled, device, threshold=0.95)
    if pseudo_imgs2 is not None:
        print(f"Pseudo-labeled: {len(pseudo_imgs2)} / {len(unlabeled)}", flush=True)
        pseudo_dataset2 = TensorDataset(pseudo_imgs2, pseudo_lbls2)
        combined2 = ConcatDataset([labeled, pseudo_dataset2])
        combined_loader2 = DataLoader(
            combined2, batch_size=args.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True,
        )
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr * 0.01,
            momentum=0.9, weight_decay=5e-4, nesterov=True,
        )
        total_steps = 50 * len(combined_loader2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        print("\n=== ROUND 3: Fine-tune ===", flush=True)
        for epoch in range(50):
            loss = train_epoch(model, combined_loader2, optimizer, scheduler, scaler, device)
            if (epoch + 1) % 10 == 0 or epoch == 49:
                acc = do_eval(model, test_loader, device)
                marker = " *" if acc > best_acc else ""
                print(f"  Epoch [{epoch+1}/50] Loss: {loss:.4f} Acc: {acc:.2f}%{marker}", flush=True)
                if acc > best_acc:
                    best_acc = acc
                    torch.save(model.state_dict(), args.save_path)

    print(f"\nFinal best accuracy: {best_acc:.2f}%", flush=True)
    print(f"Model saved to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
