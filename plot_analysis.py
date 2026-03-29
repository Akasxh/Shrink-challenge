"""Generate analysis plots for experiment tracking."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def score(model_size_kb: float, accuracy: float, smallest_kb: float, highest_acc: float) -> dict:
    """Compute competition score."""
    if accuracy < 85.0:
        return {"size_pts": 0, "acc_pts": 0, "total": 0, "eligible": False}
    size_pts = (smallest_kb / model_size_kb) * 750
    acc_pts = (accuracy / highest_acc) * 250
    return {"size_pts": size_pts, "acc_pts": acc_pts, "total": size_pts + acc_pts, "eligible": True}


def main():
    # ===== Model Architecture Comparison =====
    models = {
        "nano": {"params": 3706, "w_params": 3376, "b_params": 170},
        "micro": {"params": 6706, "w_params": 6232, "b_params": 242},
        "tiny_v2": {"params": 14186, "w_params": 13472, "b_params": 362},
    }

    # Compressed sizes (bytes) for each model at each bit-width
    sizes = {}
    for name, m in models.items():
        sizes[name] = {}
        for clusters in [16, 8, 4, 2]:
            bits = max(1, int(np.ceil(np.log2(clusters))))
            n_wl = 8  # 8 weight layers (conv1 + 3 blocks * (dw+pw) + fc)
            size = (m["w_params"] * bits + 7) // 8 + clusters * 2 * n_wl + m["b_params"] * 2 + 20
            sizes[name][bits] = size

    # ===== Plot 1: Size vs Bit-width =====
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: Compressed file sizes
    ax = axes[0]
    colors = {"nano": "#2ecc71", "micro": "#3498db", "tiny_v2": "#e74c3c"}
    bit_widths = [1, 2, 3, 4]
    for name in models:
        sizes_list = [sizes[name].get(b, 0) / 1024 for b in bit_widths]
        ax.plot(bit_widths, sizes_list, 'o-', label=name, color=colors[name], linewidth=2, markersize=8)
    ax.set_xlabel("Bit-width", fontsize=12)
    ax.set_ylabel("File Size (KB)", fontsize=12)
    ax.set_title("Compressed Model Size", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(bit_widths)

    # Panel 2: Score Analysis (assuming different accuracy scenarios)
    ax = axes[1]
    # Hypothetical: if each model hits exactly 85%, 87%, 90%
    # Assume smallest is nano@1bit = 0.8KB, highest_acc = 90%
    smallest_kb = sizes["nano"][1] / 1024
    highest_acc = 90.0

    acc_scenarios = [85, 87, 90]
    x = np.arange(len(models))
    width = 0.25
    for i, acc in enumerate(acc_scenarios):
        scores_list = []
        for name in models:
            s = sizes[name][2] / 1024  # 2-bit
            sc = score(s, acc, smallest_kb, highest_acc)
            scores_list.append(sc["total"])
        bars = ax.bar(x + i * width, scores_list, width, label=f'{acc}% acc', alpha=0.8)
        for bar, val in zip(bars, scores_list):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                        f'{val:.0f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Total Score", fontsize=12)
    ax.set_title("Score @ 2-bit (scenarios)", fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels(list(models.keys()))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=750, color='gray', linestyle='--', alpha=0.5, label='Size-only max')

    # Panel 3: Score sensitivity to size
    ax = axes[2]
    # For a fixed accuracy of 87%, show how score changes with model size
    acc_fixed = 87.0
    file_sizes_kb = np.linspace(0.5, 10, 100)
    for assumed_smallest in [0.8, 1.2, 2.0]:
        total_scores = []
        for s in file_sizes_kb:
            sc = score(s, acc_fixed, assumed_smallest, 90.0)
            total_scores.append(sc["total"])
        ax.plot(file_sizes_kb, total_scores, linewidth=2,
                label=f'smallest={assumed_smallest:.1f}KB')

    # Mark our model positions
    for name in models:
        s = sizes[name][2] / 1024
        ax.axvline(x=s, color=colors[name], linestyle=':', alpha=0.7)
        ax.text(s, 50, name, rotation=90, color=colors[name], fontsize=10, ha='right')

    ax.set_xlabel("Our Model Size (KB)", fontsize=12)
    ax.set_ylabel("Total Score", fontsize=12)
    ax.set_title(f"Score vs Size (acc={acc_fixed}%)", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1050)

    plt.tight_layout()
    plt.savefig("experiments/analysis.png", dpi=150, bbox_inches='tight')
    print("Saved experiments/analysis.png")

    # ===== Plot 2: Training progress =====
    fig2, ax2 = plt.subplots(figsize=(10, 5))

    # Parse teacher training logs
    teacher_epochs = [10, 20, 30, 40, 50]
    teacher_accs = [82.29, 82.62, 83.28, 83.50, 83.61]
    ax2.plot(teacher_epochs, teacher_accs, 'o-', color='#e74c3c', linewidth=2,
             label='Teacher v2 (supervised fine-tune)', markersize=6)
    ax2.axhline(y=83.31, color='gray', linestyle='--', alpha=0.7, label='Teacher v1 baseline (83.31%)')
    ax2.axhline(y=85.0, color='green', linestyle='--', alpha=0.7, label='Target: 85%')

    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax2.set_title("Teacher Training Progress", fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(80, 92)

    plt.tight_layout()
    plt.savefig("experiments/training_progress.png", dpi=150, bbox_inches='tight')
    print("Saved experiments/training_progress.png")

    # ===== Print score table =====
    print("\n" + "="*80)
    print("SCORE ANALYSIS TABLE")
    print("="*80)
    print(f"{'Model':<10} {'Bits':>4} {'Size(B)':>8} {'Size(KB)':>8} | {'Acc needed':>10} {'Score @85%':>10} {'Score @87%':>10} {'Score @90%':>10}")
    print("-"*80)
    for name in models:
        for bits in [1, 2, 3, 4]:
            s_bytes = sizes[name].get(bits, 0)
            s_kb = s_bytes / 1024
            scores_85 = score(s_kb, 85, smallest_kb, 90)
            scores_87 = score(s_kb, 87, smallest_kb, 90)
            scores_90 = score(s_kb, 90, smallest_kb, 90)
            print(f"{name:<10} {bits:>4} {s_bytes:>8} {s_kb:>8.2f} | {'>=85%':>10} {scores_85['total']:>10.1f} {scores_87['total']:>10.1f} {scores_90['total']:>10.1f}")
        print()


if __name__ == "__main__":
    main()
