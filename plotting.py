import os

import matplotlib
matplotlib.use("Agg")    # write files only, no windows; also needed on a server without a display
import matplotlib.pyplot as plt
import torch
import torchvision

from config import EPS, TAG, DATASET
from data import DATASETS, load_images, build_transform
from results import OUTPUT_ROOT, load_result, result_path

_loaded = {}   # data set name -> loaded data set, so load_clean only loads each one once


def figure_dir(tag, surrogate, dataset, idx):
    """outputs/figures/<tag>/<surrogate>/<dataset>/<idx>/"""
    return os.path.join(OUTPUT_ROOT, "figures", tag, surrogate, dataset, str(idx))


def plot_history(rec, path, title=""):
    """Attack-population front at the first, middle and last generation; saved to path."""
    last = len(rec["history_a"]) - 1
    gens = sorted({0, last // 2, last})
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for g in gens:
        F = rec["history_a"][g].numpy()
        ax.scatter(F[:, 0], F[:, 1], s=40, label=f"gen {g}")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)   # decision boundary
    ax.set_xlabel("f_imp = ||δ||₂")
    ax.set_ylabel("f_adv (margin)")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def load_clean(idx, surrogate="resnet50", dataset=DATASET):
    """Reload the clean image (3, H, W) with the same preprocessing the attack used."""
    if dataset not in _loaded:
        _loaded[dataset] = DATASETS[dataset][0]()
    preset = torchvision.models.get_model_weights(surrogate).DEFAULT.transforms()
    xs, _ = load_images(_loaded[dataset], [idx], build_transform(preset))
    return xs[0]


def change_stats(x, delta):
    """How much the image changed, in human-readable units (pixel values 0-255)."""
    adv = (x + delta).clamp(0, 1)
    mse = ((adv - x) ** 2).mean().item()
    return {
        "L2": delta.norm().item(),
        "max change (/255)": delta.abs().max().item() * 255,
        "mean change (/255)": delta.abs().mean().item() * 255,
        "% values changed": (delta.abs() > 1 / 255).float().mean().item() * 100,
        "PSNR (dB)": 10 * torch.log10(torch.tensor(1 / mse)).item(),
    }


def show_attack(x, delta, path, eps=EPS, title=""):
    """Clean | adversarial | perturbation amplified so it is visible (gray = no change); saved to path."""
    panels = [
        ("clean", x),
        ("adversarial", (x + delta).clamp(0, 1)),
        ("δ amplified", delta / (2 * eps) + 0.5),   # maps [-eps, eps] onto [0, 1]
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (name, img) in zip(axes, panels):
        ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())   # (C,H,W) -> (H,W,C) for matplotlib
        ax.set_title(name)
        ax.axis("off")
    stats = change_stats(x, delta)
    fig.suptitle(title + "\n" + "   ".join(f"{k}: {v:.2f}" for k, v in stats.items()), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_figures(rec, x, folder):
    """
    Write front.png, smallest_fooling.png and largest.png for one image.

    :param rec: dict with Pa, Fa, history_a, idx, clean_margin (CPU tensors)
    :param x: (3, H, W) clean image on CPU
    """
    os.makedirs(folder, exist_ok=True)
    Pa, Fa = rec["Pa"].float(), rec["Fa"]

    plot_history(rec, os.path.join(folder, "front.png"),
                 title=f"image {rec['idx']}  (clean margin {rec['clean_margin']:.1f})")

    # smallest perturbation that still fools the surrogate
    fooled = (Fa[:, 1] < 0).nonzero().flatten()
    if len(fooled) > 0:
        i = fooled[Fa[fooled, 0].argmin()]
        show_attack(x, Pa[i], os.path.join(folder, "smallest_fooling.png"),
                    title=f"smallest fooling δ  (f_adv {Fa[i, 1]:.2f})")

    # largest perturbation (the paper's worst-case protocol)
    i = Fa[:, 0].argmax()
    show_attack(x, Pa[i], os.path.join(folder, "largest.png"),
                title=f"largest δ  (f_adv {Fa[i, 1]:.2f})")


if __name__ == "__main__":
    # Regenerate figures for results saved before figures were automatic:
    #   python plotting.py 2104 23182      (or no arguments = every saved result)
    import sys
    surrogate, dataset = "resnet50", DATASET
    folder = os.path.dirname(result_path("comgs", TAG, surrogate, dataset, 0))
    ids = sys.argv[1:] or [f[:-3] for f in os.listdir(folder) if f.endswith(".pt")]
    for idx in ids:
        rec = load_result(result_path("comgs", TAG, surrogate, dataset, idx))
        save_figures(rec, load_clean(rec["idx"], surrogate, dataset), figure_dir(TAG, surrogate, dataset, rec["idx"]))
        print("saved figures for", idx)
