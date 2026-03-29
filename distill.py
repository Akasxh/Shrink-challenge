"""Knowledge distillation from teacher to tiny student model."""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset
from torchvision.datasets import STL10

from augmentations import get_test_transform, get_train_transform
from model import TinyStudent, load_model, save_model
from teacher_model import WideResNet
from utils import get_device, set_seed


def generate_pseudo_labels(
    model: torch.nn.Module,
    dataset: STL10,
    device: torch.device,
    threshold: float = 0.90,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate pseudo-labels for unlabeled data using teacher model."""
    model.eval()
    all_images = []
    all_labels = []
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)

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

    images = torch.cat(all_images, dim=0)
    labels = torch.cat(all_labels, dim=0)
    print(f"Generated {len(images)} pseudo-labels (of {len(dataset)} unlabeled)")
    return images, labels


def cutmix_data(x, y):
    """CutMix augmentation."""
    lam = np.random.beta(1.0, 1.0)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    _, _, h, w = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)
    cx = np.random.randint(w)
    cy = np.random.randint(h)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(w, cx + cut_w // 2)
    y2 = min(h, cy + cut_h // 2)
    x_mixed = x.clone()
    x_mixed[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (w * h)
    return x_mixed, y[index], lam


def distill(args):
    set_seed(42)
    device = get_device()
    print(f"Distilling on {device}")

    # Load teacher
    teacher = WideResNet(depth=28, widen_factor=2).to(device)
    teacher.load_state_dict(
        torch.load(args.teacher_path, map_location=device, weights_only=True)
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"Teacher loaded from {args.teacher_path}")

    # Load labeled data
    labeled_train = STL10(
        root=args.data_dir, split="train", download=True,
        transform=get_train_transform(),
    )

    # Generate pseudo-labels for unlabeled data
    unlabeled_raw = STL10(
        root=args.data_dir, split="unlabeled", download=True,
        transform=get_test_transform(),
    )
    pseudo_images, pseudo_labels = generate_pseudo_labels(
        teacher, unlabeled_raw, device, threshold=0.85,
    )
    pseudo_dataset = TensorDataset(pseudo_images, pseudo_labels)

    # Combine labeled + pseudo-labeled
    combined = ConcatDataset([labeled_train, pseudo_dataset])
    train_loader = DataLoader(
        combined, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )

    test_dataset = STL10(
        root=args.data_dir, split="test", download=True,
        transform=get_test_transform(),
    )
    test_loader = DataLoader(
        test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True,
    )

    # Student model
    student = TinyStudent().to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"Student params: {n_params:,}")

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    T = args.temperature
    alpha = args.alpha

    best_acc = 0.0
    for epoch in range(args.epochs):
        student.train()
        total_loss = 0.0
        n_batches = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            use_cutmix = np.random.random() < 0.5
            labels_b = labels
            lam = 1.0
            if use_cutmix:
                images, labels_b, lam = cutmix_data(images, labels)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                student_logits = student(images)
                with torch.no_grad():
                    teacher_logits = teacher(images)

                loss_kd = F.kl_div(
                    F.log_softmax(student_logits / T, dim=1),
                    F.softmax(teacher_logits / T, dim=1),
                    reduction="batchmean",
                ) * (T * T)

                if use_cutmix:
                    loss_ce = (
                        lam * F.cross_entropy(student_logits, labels)
                        + (1 - lam) * F.cross_entropy(student_logits, labels_b)
                    )
                else:
                    loss_ce = F.cross_entropy(student_logits, labels)

                loss = alpha * loss_kd + (1 - alpha) * loss_ce

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)

        if (epoch + 1) % args.eval_interval == 0 or epoch == args.epochs - 1:
            student.eval()
            correct = total = 0
            with torch.no_grad():
                for imgs, lbls in test_loader:
                    imgs, lbls = imgs.to(device), lbls.to(device)
                    preds = student(imgs).argmax(dim=1)
                    correct += preds.eq(lbls).sum().item()
                    total += lbls.size(0)
            acc = 100.0 * correct / total
            print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f} Acc: {acc:.2f}%")

            if acc > best_acc:
                best_acc = acc
                os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
                torch.save(student.state_dict(), args.save_path)
                print(f"  -> Saved best student ({acc:.2f}%)")
        else:
            print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f}")

    # Compress and save final model
    student.load_state_dict(
        torch.load(args.save_path, map_location="cpu", weights_only=True)
    )
    for n_clusters in [16, 8, 4]:
        bits = int(np.ceil(np.log2(n_clusters)))
        compressed_path = args.save_path.replace(".pth", f"_{bits}bit.pth")
        size = save_model(student, compressed_path, n_clusters=n_clusters)
        compressed_student = load_model(compressed_path).to(device)
        compressed_student.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, lbls in test_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                preds = compressed_student(imgs).argmax(dim=1)
                correct += preds.eq(lbls).sum().item()
                total += lbls.size(0)
        comp_acc = 100.0 * correct / total
        print(f"  {bits}-bit: {size} bytes ({size/1024:.1f} KB), acc: {comp_acc:.2f}%")

    print(f"\nBest student accuracy (FP32): {best_acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Knowledge Distillation")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--teacher-path", type=str, default="experiments/teacher.pth")
    parser.add_argument("--save-path", type=str, default="experiments/student_fp32.pth")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=5.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--eval-interval", type=int, default=10)
    args = parser.parse_args()
    distill(args)
