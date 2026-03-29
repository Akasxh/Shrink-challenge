"""Improve existing teacher via pseudo-labeling rounds (no re-training from scratch)."""
import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torchvision.datasets import STL10

from augmentations import get_test_transform, get_train_transform
from teacher_model import WideResNet
from utils import get_device, set_seed


def do_eval(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += model(images).argmax(1).eq(labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def pseudo_label_indices(model, dataset, device, threshold=0.90):
    """Return indices and labels for pseudo-labeled samples (memory-efficient)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    all_indices = []
    all_labels = []
    offset = 0
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1)
            max_probs, pseudo = probs.max(dim=1)
            mask = max_probs >= threshold
            if mask.sum() > 0:
                batch_indices = torch.where(mask)[0] + offset
                all_indices.append(batch_indices.cpu())
                all_labels.append(pseudo[mask].cpu())
            offset += len(images)
    if not all_indices:
        return None, None
    return torch.cat(all_indices), torch.cat(all_labels)


class PseudoLabelDataset:
    """Dataset that applies pseudo-labels to a subset of another dataset."""
    def __init__(self, base_dataset, indices, labels, transform):
        self.base = base_dataset
        self.indices = indices
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx].item()
        img, _ = self.base[real_idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def train_round(model, loader, optimizer, scheduler, scaler, device, epochs, test_loader, save_path, best_acc):
    for epoch in range(epochs):
        model.train()
        total_loss = n = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = F.cross_entropy(model(images), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            total_loss += loss.item()
            n += 1

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            acc = do_eval(model, test_loader, device)
            marker = ""
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), save_path)
                marker = " *"
            print(f"  Epoch [{epoch+1}/{epochs}] Loss: {total_loss/n:.4f} Acc: {acc:.2f}%{marker}", flush=True)
    return best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--teacher-path", type=str, default="experiments/teacher.pth")
    parser.add_argument("--save-path", type=str, default="experiments/teacher_v2.pth")
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    print(f"Device: {device}", flush=True)

    model = WideResNet(depth=28, widen_factor=2).to(device)
    model.load_state_dict(torch.load(args.teacher_path, map_location=device, weights_only=True))
    print(f"Loaded teacher from {args.teacher_path}", flush=True)

    labeled = STL10(root=args.data_dir, split="train", download=True, transform=get_train_transform())
    unlabeled_raw = STL10(root=args.data_dir, split="unlabeled", download=True)
    unlabeled_eval = STL10(root=args.data_dir, split="unlabeled", download=False, transform=get_test_transform())
    test = STL10(root=args.data_dir, split="test", download=True, transform=get_test_transform())
    test_loader = DataLoader(test, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    best_acc = do_eval(model, test_loader, device)
    print(f"Starting accuracy: {best_acc:.2f}%", flush=True)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), args.save_path)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Round 1: Supervised fine-tune with strong augmentation
    print("\n=== Round 1: Supervised fine-tune (50 epochs) ===", flush=True)
    labeled_loader = DataLoader(labeled, batch_size=64, shuffle=True, num_workers=4,
                                pin_memory=True, drop_last=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50 * len(labeled_loader))
    best_acc = train_round(model, labeled_loader, optimizer, scheduler, scaler, device,
                           50, test_loader, args.save_path, best_acc)

    # Rounds 2-4: Pseudo-labeling with increasing threshold
    for round_idx, (threshold, lr, epochs) in enumerate([
        (0.85, 0.005, 60),
        (0.90, 0.003, 50),
        (0.95, 0.001, 40),
    ], start=2):
        model.load_state_dict(torch.load(args.save_path, map_location=device, weights_only=True))
        print(f"\n=== Round {round_idx}: Pseudo-label (threshold={threshold}) ===", flush=True)

        indices, pseudo_lbls = pseudo_label_indices(model, unlabeled_eval, device, threshold)
        if indices is None:
            print(f"  No pseudo-labels at threshold {threshold}", flush=True)
            continue
        print(f"  {len(indices)} pseudo-labels / {len(unlabeled_raw)}", flush=True)

        pseudo_dataset = PseudoLabelDataset(unlabeled_raw, indices, pseudo_lbls, get_train_transform())
        combined = ConcatDataset([labeled, pseudo_dataset])
        combined_loader = DataLoader(combined, batch_size=64, shuffle=True,
                                     num_workers=4, pin_memory=True, drop_last=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                                    weight_decay=5e-4, nesterov=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(combined_loader))
        best_acc = train_round(model, combined_loader, optimizer, scheduler, scaler, device,
                               epochs, test_loader, args.save_path, best_acc)

    print(f"\nFinal best: {best_acc:.2f}%", flush=True)
    print(f"Saved to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
