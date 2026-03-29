"""Knowledge distillation for v2 student models with BN folding + compression."""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torchvision.datasets import STL10

from augmentations import get_test_transform, get_train_transform
from model_v2 import MODELS, count_params, load_compressed, save_compressed
from teacher_model import WideResNet
from utils import get_device, set_seed


def pseudo_label_indices(
    model: torch.nn.Module,
    dataset: STL10,
    device: torch.device,
    threshold: float = 0.90,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    """Return indices and labels (memory-efficient, doesn't store images)."""
    model.eval()
    all_indices, all_labels = [], []
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    offset = 0
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1)
            max_probs, pseudo = probs.max(dim=1)
            mask = max_probs >= threshold
            if mask.sum() > 0:
                all_indices.append(torch.where(mask)[0].cpu() + offset)
                all_labels.append(pseudo[mask].cpu())
            offset += len(images)
    if not all_indices:
        return None, None
    return torch.cat(all_indices), torch.cat(all_labels)


class PseudoLabelDataset:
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


def cutmix_data(x, y):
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
    print(f"Distilling on {device} | model_type={args.model_type}")

    # Load teacher
    teacher = WideResNet(depth=28, widen_factor=2).to(device)
    teacher.load_state_dict(
        torch.load(args.teacher_path, map_location=device, weights_only=True)
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Evaluate teacher
    test_dataset = STL10(root=args.data_dir, split="test", download=True, transform=get_test_transform())
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    teacher_correct = teacher_total = 0
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            teacher_correct += teacher(imgs).argmax(dim=1).eq(lbls).sum().item()
            teacher_total += lbls.size(0)
    print(f"Teacher accuracy: {100*teacher_correct/teacher_total:.2f}%")

    # Load data
    labeled_train = STL10(root=args.data_dir, split="train", download=True, transform=get_train_transform())
    unlabeled_raw = STL10(root=args.data_dir, split="unlabeled", download=True)
    unlabeled_eval = STL10(root=args.data_dir, split="unlabeled", download=False, transform=get_test_transform())
    indices, pseudo_labels = pseudo_label_indices(teacher, unlabeled_eval, device, threshold=args.pl_threshold)

    if indices is not None:
        print(f"Pseudo-labels: {len(indices)} / {len(unlabeled_raw)}")
        pseudo_dataset = PseudoLabelDataset(unlabeled_raw, indices, pseudo_labels, get_train_transform())
        combined = ConcatDataset([labeled_train, pseudo_dataset])
    else:
        print("No pseudo-labels generated, using only labeled data")
        combined = labeled_train

    train_loader = DataLoader(
        combined, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )

    # Student model
    student = MODELS[args.model_type]().to(device)
    n_params = count_params(student)
    print(f"Student: {args.model_type} ({n_params:,} params)")

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(500, total_steps // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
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

            use_cutmix = np.random.random() < 0.3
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
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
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
            marker = ""
            if acc > best_acc:
                best_acc = acc
                os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
                torch.save(student.state_dict(), args.save_path)
                marker = " *saved*"
            print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f} Acc: {acc:.2f}% (best: {best_acc:.2f}%){marker}")
        elif (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f}")

    # Load best and compress
    student.load_state_dict(torch.load(args.save_path, map_location="cpu", weights_only=True))
    student.to(device)
    student.eval()

    print(f"\nBest FP32 accuracy: {best_acc:.2f}%")
    print("\nCompression results:")
    for n_clusters in [16, 8, 4, 2]:
        bits = max(1, int(np.ceil(np.log2(n_clusters))))
        compressed_path = args.save_path.replace(".pth", f"_{bits}bit.bin")
        size = save_compressed(student, compressed_path, n_clusters=n_clusters, model_type=args.model_type)

        compressed = load_compressed(compressed_path).to(device)
        compressed.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, lbls in test_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                preds = compressed(imgs).argmax(dim=1)
                correct += preds.eq(lbls).sum().item()
                total += lbls.size(0)
        comp_acc = 100.0 * correct / total
        status = "OK" if comp_acc >= 85.0 else "BELOW 85%"
        print(f"  {bits}-bit ({n_clusters} clusters): {size:,} bytes ({size/1024:.1f} KB) acc: {comp_acc:.2f}% [{status}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--teacher-path", type=str, default="experiments/teacher.pth")
    parser.add_argument("--save-path", type=str, default="experiments/student_micro_fp32.pth")
    parser.add_argument("--model-type", type=str, default="micro", choices=list(MODELS.keys()))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=5.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--pl-threshold", type=float, default=0.85)
    parser.add_argument("--eval-interval", type=int, default=10)
    args = parser.parse_args()
    distill(args)
