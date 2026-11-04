import logging
import os
import pandas as pd
import torch

from config import TAG
from baseline import run_attack, BASELINE
from metric import solution_eval
from models import load_surrogate, load_target
from plotting import load_clean
from results import load_result, result_path, save_eval, target_eval_path, baseline_path



logger = logging.getLogger(__name__)

# What is being tested
SURROGATE, DATASET = "resnet50", "imagenet"
ATTACKS = ["I-FGSM"]
TARGETS = ["densenet121", "mobilenet_v2", "vit_b_16",
           "Salman2020Do_R50", "Engstrom2019Robustness","Wong2020Fast"]#, "Salman2020Do_50_2"]   # robust (RobustBench)

# Models are only loaded the first time something is missing from the cache,
# so a fully cached run never touches the GPU.
_models = {}

def get_target(name):
    if name not in _models:
        _models[name] = load_target(name)
    return _models[name]


def get_attack(name):
    key = ("attack", name)
    if key not in _models:
        if "surrogate" not in _models:
            _models["surrogate"] = load_surrogate(SURROGATE)
        _models[key] = BASELINE[name](_models["surrogate"])
    return _models[key]


def get_baseline_delta(atk_name, x, y, idx):
    """Baseline δ (3, H, W) for one image; computed once, then loaded from outputs/baselines/."""
    path = baseline_path(atk_name, SURROGATE, DATASET, idx)
    if os.path.exists(path):
        return torch.load(path)
    delta = run_attack(get_attack(atk_name), x.unsqueeze(0), torch.tensor([y])).squeeze(0)  # (1,3,H,W) -> (3,H,W)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(delta, path)
    return delta


def as_entry(result):
    """(fooled, margin) from solution_eval -> dict stored in the cache."""
    fooled, margin = result
    return {"fooled": fooled, "margin": margin}


def evaluate_cached(rec, tgt_name):
    """
    Per-solution results of one target on one image, filling in only what's missing.

    Cache file: outputs/target_eval/<tag>/<surrogate>/<dataset>/<target>/<idx>.pt
        {"clean": {fooled, margin}, "comgs": {fooled, margin}, "baselines": {attack: {fooled, margin}}}
    A new target -> new file; a new attack -> only that attack is added to existing files.
    """
    idx, y = rec["idx"], rec["label"]
    path = target_eval_path(TAG, SURROGATE, DATASET, tgt_name, idx)
    cache = torch.load(path) if os.path.exists(path) else {}
    baselines = cache.setdefault("baselines", {})
    missing = [a for a in ATTACKS if a not in baselines]

    if "clean" in cache and "comgs" in cache and not missing:
        return cache

    target = get_target(tgt_name)
    x = load_clean(idx, SURROGATE)

    if "clean" not in cache:
        cache["clean"] = as_entry(solution_eval(target, x, torch.zeros(1, *x.shape), y))
    if "comgs" not in cache:
        cache["comgs"] = as_entry(solution_eval(target, x, rec["Pa"], y))
    for atk_name in missing:
        delta = get_baseline_delta(atk_name, x, y, idx)
        baselines[atk_name] = as_entry(solution_eval(target, x, delta.unsqueeze(0), y))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(cache, path)
    logger.info("cached %s idx=%s", tgt_name, idx)
    return cache


def make_row(rec, tgt_name, attack, entry, clean_correct):
    fooled = entry["fooled"]
    return {"tag": TAG, "idx": rec["idx"], "attack": attack, "target": tgt_name,
            "clean_correct": clean_correct, "fooled": bool(fooled.any()), "n_fooled": int(fooled.sum())}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = []

    folder = os.path.dirname(result_path("comgs", TAG, SURROGATE, DATASET, 0))
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".pt"):
            continue
        rec = load_result(os.path.join(folder, f))

        for tgt_name in TARGETS:
            cache = evaluate_cached(rec, tgt_name)
            clean_correct = not bool(cache["clean"]["fooled"][0])
            rows.append(make_row(rec, tgt_name, "CoMGS", cache["comgs"], clean_correct))
            for atk_name in ATTACKS:
                rows.append(make_row(rec, tgt_name, atk_name, cache["baselines"][atk_name], clean_correct))

    df = pd.DataFrame(rows)
    save_eval(df, TAG)

    # ASR over the whole test suite (surrogate-correct images), as in the paper
    print(df.groupby(["attack", "target"])["fooled"].mean())

    # ASR only over images the target classifies correctly when clean
    print("\nASR over target clean-correct images only:")
    print(df[df.clean_correct].groupby(["attack", "target"])["fooled"].mean())
    print("\nclean-correct images per target:")
    print(df[df.attack == "CoMGS"].groupby("target")["clean_correct"].sum())
