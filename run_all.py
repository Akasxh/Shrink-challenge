"""Master experiment runner. Runs everything sequentially on one GPU."""
import os
import subprocess
import sys
import time


def run(cmd: list[str], desc: str) -> int:
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}\n", flush=True)
    start = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(cmd, env=env)
    elapsed = time.time() - start
    print(f"\n[{desc}] Finished in {elapsed/60:.1f} min (exit={result.returncode})", flush=True)
    return result.returncode


def compare_teachers():
    """Compare teacher checkpoints and return best path."""
    import torch
    from teacher_model import WideResNet
    from torchvision.datasets import STL10
    from torchvision import transforms
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2471, 0.2435, 0.2616)),
    ])
    test = STL10(root="./data", split="test", download=False, transform=transform)
    loader = DataLoader(test, batch_size=256, shuffle=False, num_workers=4)

    best_acc = 0.0
    best_path = "experiments/teacher.pth"
    for path in ["experiments/teacher.pth", "experiments/teacher_v2.pth"]:
        if not os.path.exists(path):
            continue
        model = WideResNet(depth=28, widen_factor=2).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, lbls in loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                correct += model(imgs).argmax(1).eq(lbls).sum().item()
                total += lbls.size(0)
        acc = 100 * correct / total
        print(f"  {path}: {acc:.2f}%")
        if acc > best_acc:
            best_acc = acc
            best_path = path
        del model
        torch.cuda.empty_cache()

    print(f"  Using: {best_path} ({best_acc:.2f}%)")
    return best_path


def main():
    # Phase 1: Improve teacher via pseudo-labeling (faster than FixMatch)
    run([sys.executable, "train_teacher_fast.py",
         "--data-dir", "./data",
         "--save-path", "experiments/teacher_v2.pth",
         "--round1-epochs", "150",
         "--round2-epochs", "100",
         "--batch-size", "64",
         "--lr", "0.1",
         ], "Phase 1: Teacher (supervised + pseudo-label)")

    # Compare and pick best teacher
    print("\nComparing teachers...")
    teacher_path = compare_teachers()

    # Phase 2: Distillation experiments
    for model_type in ["micro", "nano", "tiny_v2"]:
        run([sys.executable, "distill_v2.py",
             "--data-dir", "./data",
             "--teacher-path", teacher_path,
             "--save-path", f"experiments/student_{model_type}_fp32.pth",
             "--model-type", model_type,
             "--epochs", "300",
             "--batch-size", "128",
             "--lr", "0.001",
             "--temperature", "5.0",
             "--alpha", "0.7",
             "--pl-threshold", "0.80",
             "--eval-interval", "10",
             ], f"Phase 2: Distill {model_type}")

    # Phase 3: KD+FixMatch for best performing sizes
    for model_type in ["micro", "nano"]:
        run([sys.executable, "distill_semi.py",
             "--data-dir", "./data",
             "--teacher-path", teacher_path,
             "--save-path", f"experiments/student_semi_{model_type}.pth",
             "--model-type", model_type,
             "--epochs", "300",
             "--batch-size", "32",
             "--mu", "4",
             "--lr", "0.001",
             "--threshold", "0.80",
             "--lambda-u", "0.5",
             "--eval-interval", "10",
             ], f"Phase 3: KD+FixMatch {model_type}")

    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE")
    print("="*60)
    print("\nCheck experiments/ for results and .bin files")
    print("Best submission = smallest .bin file with >= 85% accuracy")


if __name__ == "__main__":
    main()
