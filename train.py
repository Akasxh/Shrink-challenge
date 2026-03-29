"""Full training pipeline for Shrink or Sink challenge.

Phase 1: Train WideResNet-28-2 teacher with FixMatch semi-supervised learning
Phase 2: Distill into ultra-tiny student with knowledge distillation
Phase 3: Compress with codebook quantization and save in custom binary format

Usage:
    python train.py --train-data ./data
    python train.py --train-data ./data --quick  # Quick test run
"""
import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Shrink or Sink Training Pipeline")
    parser.add_argument("--train-data", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--quick", action="store_true", help="Quick test with minimal epochs")
    args = parser.parse_args()

    teacher_epochs = 3 if args.quick else 200
    distill_epochs = 5 if args.quick else 300
    teacher_eval = 1 if args.quick else 5
    distill_eval = 1 if args.quick else 10

    print("=" * 60)
    print("PHASE 1: FixMatch Semi-Supervised Teacher Training")
    print("=" * 60)
    ret = subprocess.run([
        sys.executable, "fixmatch.py",
        "--data-dir", args.train_data,
        "--save-path", "experiments/teacher.pth",
        "--epochs", str(teacher_epochs),
        "--eval-interval", str(teacher_eval),
    ], check=False)
    if ret.returncode != 0:
        print("WARNING: Teacher training had issues, continuing anyway...")

    print("\n" + "=" * 60)
    print("PHASE 2: Knowledge Distillation to Tiny Student")
    print("=" * 60)
    ret = subprocess.run([
        sys.executable, "distill.py",
        "--data-dir", args.train_data,
        "--teacher-path", "experiments/teacher.pth",
        "--save-path", "experiments/student_fp32.pth",
        "--epochs", str(distill_epochs),
        "--eval-interval", str(distill_eval),
    ], check=False)
    if ret.returncode != 0:
        print("WARNING: Distillation had issues")

    print("\n" + "=" * 60)
    print("PHASE 3: Select Best Compressed Model")
    print("=" * 60)
    import os
    import shutil
    best_path = None
    best_size = float("inf")
    for bits in [4, 3, 2]:
        path = f"experiments/student_fp32_{bits}bit.pth"
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"  {bits}-bit: {size} bytes ({size/1024:.1f} KB)")
            if size < best_size:
                best_size = size
                best_path = path

    if best_path:
        shutil.copy2(best_path, "model_compressed.pth")
        print(f"\nFinal model: model_compressed.pth ({best_size} bytes = {best_size/1024:.1f} KB)")
    else:
        print("ERROR: No compressed models found!")

    print("\nDone! Run evaluation with:")
    print(f"  python test.py --test-data {args.train_data} --model-path model_compressed.pth")


if __name__ == "__main__":
    main()
