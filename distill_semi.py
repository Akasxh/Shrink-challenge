"""Combined KD + FixMatch semi-supervised distillation.

Uses teacher's soft labels AND FixMatch consistency on unlabeled data
to train the student with maximum data utilization.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from torchvision.datasets import STL10

from augmentations import get_strong_transform, get_test_transform, get_train_transform, get_weak_transform
from model_v2 import MODELS, count_params, load_compressed, save_compressed
from teacher_model import WideResNet
from utils import get_device, set_seed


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


def distill_semi(args):
    set_seed(42)
    device = get_device()
    print(f"KD+FixMatch on {device} | model={args.model_type}", flush=True)

    # Teacher
    teacher = WideResNet(depth=28, widen_factor=2).to(device)
    teacher.load_state_dict(torch.load(args.teacher_path, map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Data
    labeled = STL10(root=args.data_dir, split="train", download=True, transform=get_train_transform())
    unlabeled_raw = STL10(root=args.data_dir, split="unlabeled", download=True)
    unlabeled = DualTransformDataset(unlabeled_raw, get_weak_transform(), get_strong_transform())
    test_data = STL10(root=args.data_dir, split="test", download=True, transform=get_test_transform())

    labeled_loader = DataLoader(labeled, batch_size=args.batch_size, shuffle=True,
                                num_workers=2, pin_memory=True, drop_last=True)
    unlabeled_loader = DataLoader(
        unlabeled, batch_size=args.batch_size * args.mu,
        sampler=RandomSampler(unlabeled, replacement=True,
                              num_samples=args.batch_size * args.mu * len(labeled_loader)),
        num_workers=2, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_data, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    # Student
    student = MODELS[args.model_type]().to(device)
    print(f"Student params: {count_params(student):,}", flush=True)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(labeled_loader)
    warmup_steps = min(500, total_steps // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    T = args.temperature
    best_acc = 0.0

    for epoch in range(args.epochs):
        student.train()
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
                # Labeled: KD loss (soft targets from teacher) + CE loss
                s_logits_l = student(images_l)
                with torch.no_grad():
                    t_logits_l = teacher(images_l)

                loss_kd = F.kl_div(
                    F.log_softmax(s_logits_l / T, dim=1),
                    F.softmax(t_logits_l / T, dim=1),
                    reduction="batchmean",
                ) * (T * T)
                loss_ce = F.cross_entropy(s_logits_l, labels_l)

                # Unlabeled: FixMatch consistency using teacher pseudo-labels
                with torch.no_grad():
                    t_logits_uw = teacher(images_uw)
                    probs_uw = torch.softmax(t_logits_uw, dim=1)
                    max_probs, pseudo_labels = probs_uw.max(dim=1)
                    mask = max_probs.ge(args.threshold).float()

                s_logits_us = student(images_us)
                loss_u = (F.cross_entropy(s_logits_us, pseudo_labels, reduction="none") * mask).mean()

                # Combined loss
                loss = 0.5 * loss_kd + 0.2 * loss_ce + args.lambda_u * loss_u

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
            print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f} Acc: {acc:.2f}% (best: {best_acc:.2f}%){marker}", flush=True)
        elif (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f}", flush=True)

    # Compress
    student.load_state_dict(torch.load(args.save_path, map_location="cpu", weights_only=True))
    student.to(device).eval()

    print(f"\nBest FP32: {best_acc:.2f}%", flush=True)
    print("Compression:", flush=True)
    for n_clusters in [16, 8, 4, 2]:
        bits = max(1, int(np.ceil(np.log2(n_clusters))))
        comp_path = args.save_path.replace(".pth", f"_{bits}bit.bin")
        size = save_compressed(student, comp_path, n_clusters=n_clusters, model_type=args.model_type)
        compressed = load_compressed(comp_path).to(device)
        compressed.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, lbls in test_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                preds = compressed(imgs).argmax(dim=1)
                correct += preds.eq(lbls).sum().item()
                total += lbls.size(0)
        comp_acc = 100.0 * correct / total
        status = "OK" if comp_acc >= 85.0 else "BELOW"
        print(f"  {bits}-bit: {size:,}B ({size/1024:.1f}KB) acc:{comp_acc:.2f}% [{status}]", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--teacher-path", type=str, default="experiments/teacher.pth")
    parser.add_argument("--save-path", type=str, default="experiments/student_semi_micro.pth")
    parser.add_argument("--model-type", type=str, default="micro", choices=list(MODELS.keys()))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mu", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=5.0)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--lambda-u", type=float, default=0.5)
    parser.add_argument("--eval-interval", type=int, default=10)
    args = parser.parse_args()
    distill_semi(args)
