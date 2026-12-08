import logging
import os
import random
import pandas as pd
import torch

from config import TAG, DATASET, POOL, SEED
from baseline import run_attack, BASELINE
from metric import solution_eval, visibility
from models import load_surrogate, load_target, Ensemble
from plotting import load_clean
from results import load_result, result_path, save_eval, target_eval_path, baseline_path



logger = logging.getLogger(__name__)

# What is being tested
SURROGATE = "resnet50"
ATTACKS = ["I-FGSM", "MI-FGSM", "DI-TI-MI-FGSM", "BSR-MI-FGSM",
           "MI-FGSM-Ens", "DI-TI-MI-FGSM-Ens", "BSR-MI-FGSM-Ens"]
TARGETS = ["mobilenet_v2", "resnet50", "densenet121", "resnext50_32x4d", "regnet_x_400mf",
           "mixer_b16", "resmlp_12", "vit_b_16", "swin_tiny", "deit_s"]
if DATASET == "cub":                                  # EVA-02 targets only exist as CUB-trained models
    TARGETS = TARGETS + ["eva02_t", "eva02_s", "eva02_b", "eva02_l"]

ROBUST = ["Salman2020Do_R50", "Engstrom2019Robustness", "Wong2020Fast"]
EVA = ["eva02_t", "eva02_s", "eva02_b", "eva02_l"] if DATASET == "cub" else ["eva02_b", "eva02_l", "eva_g"]
if DATASET == "imagenet" and os.environ.get("COMGS_EXTRA") == "1":   # robust + EVA targets (slow)
    TARGETS = TARGETS + ROBUST + EVA

BLACK_BOX = [t for t in TARGETS if t != SURROGATE and t not in ROBUST + EVA]   # All: the 9 paper targets
IN_PANEL = ["resnext50_32x4d", "regnet_x_400mf"] 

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
        if name.endswith("-Ens"):
            if "pool" not in _models:
                _models["pool"] = Ensemble([load_surrogate(n) for n in POOL])
            model, base = _models["pool"], name[:-len("-Ens")]
        else:
            if "surrogate" not in _models:
                _models["surrogate"] = load_surrogate(SURROGATE)
            model, base = _models["surrogate"], name
        _models[key] = BASELINE[base](model)
    return _models[key]


def get_baseline_delta(atk_name, x, y, idx):
    """Baseline δ (3, H, W) for one image; computed once, then loaded from outputs/baselines/."""
    path = baseline_path(atk_name, SURROGATE, DATASET, idx)
    if os.path.exists(path):
        return torch.load(path)
    random.seed(SEED + idx)             
    torch.manual_seed(SEED + idx)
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
    Per-member results of one target on one image, filling in only what's missing.

    Cache file: outputs/target_eval/<tag>/<surrogate>/<dataset>/<target>/<idx>.pt
        {"clean": {...}, "Pa": {...}, "Ps": {...}, "baselines": {attack: {...}}}
        each {...} = {"fooled": (n,) bool, "margin": (n,)}, one entry per member
    A new target -> new file; a new attack or population -> only that part is added.
    """
    idx, y = rec["idx"], rec["label"]
    path = target_eval_path(TAG, SURROGATE, DATASET, tgt_name, idx)
    cache = torch.load(path) if os.path.exists(path) else {}
    if "comgs" in cache:                                    # older cache files called the Pa entry "comgs"
        cache["Pa"] = cache.pop("comgs")
    baselines = cache.setdefault("baselines", {})
    missing = [a for a in ATTACKS if a not in baselines]
    pops = [p for p in ("Pa", "Ps") if p in rec and p not in cache]   # Ps only exists in newer runs

    if "clean" in cache and not pops and not missing:
        return cache

    target = get_target(tgt_name)
    x = load_clean(idx, SURROGATE, DATASET)

    if "clean" not in cache:
        cache["clean"] = as_entry(solution_eval(target, x, torch.zeros(1, *x.shape), y))
    for p in pops:
        cache[p] = as_entry(solution_eval(target, x, rec[p], y))
    for atk_name in missing:
        delta = get_baseline_delta(atk_name, x, y, idx)
        baselines[atk_name] = as_entry(solution_eval(target, x, delta.unsqueeze(0), y))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(cache, path)
    logger.info("cached %s idx=%s", tgt_name, idx)
    return cache

def member_rows(rec, tgt_name, attack, pop, entry, deltas, clean_correct, vis):
    """One row per member; vis = metric.visibility() of the same deltas (does not depend on the target)."""
    l2 = deltas.float().flatten(1).norm(dim=1)
    return [{"tag": TAG, "idx": rec["idx"], "attack": attack, "pop": pop, "m": j, "L2": float(l2[j]),
             "LPIPS": vis["LPIPS"][j], "SSIM": vis["SSIM"][j], "PSNR": vis["PSNR"][j],
             "target": tgt_name, "clean_correct": clean_correct, "fooled": bool(entry["fooled"][j])}
            for j in range(len(l2))]

def summarize(df):
    keys = ["attack", "idx", "target"]
    d = df[df.clean_correct & (df.target != SURROGATE)]
    pa = d[d["pop"].isin(["Pa", "single"])]

    one = pa.loc[pa.groupby(keys).L2.idxmax()].set_index(keys).fooled
    any_pa = pa.groupby(keys).fooled.any()
    any_all = d.groupby(keys).fooled.any()

    per_target = lambda s: s.groupby(level=["attack", "target"]).mean() * 100
    def mean_over(s, names):
        s = s[s.index.get_level_values("target").isin(names)]
        return per_target(s).groupby(level="attack").mean()

    unseen = [t for t in BLACK_BOX if t not in IN_PANEL]
    summary = pd.DataFrame({"one_try": mean_over(one, BLACK_BOX), "one_try_unseen": mean_over(one, unseen),
                            "any_Pa": mean_over(any_pa, BLACK_BOX), "any_Pa_Ps": mean_over(any_all, BLACK_BOX)})
    for name, group in (("robust", ROBUST), ("eva", EVA)):
        if d.target.isin(group).any():
            summary[f"{name}_one_try"] = mean_over(one, group)
            summary[f"{name}_any_Pa"] = mean_over(any_pa, group)
    return summary.round(1), per_target(one).unstack().round(1)



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = []

    folder = os.path.dirname(result_path("comgs", TAG, SURROGATE, DATASET, 0))
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".pt"):
            continue
        rec = load_result(os.path.join(folder, f))
        evaluate_cached(rec, TARGETS[0])          # makes sure every baseline delta for this image exists on disk

        # visibility once per image (it does not depend on the target)
        x = load_clean(rec["idx"], SURROGATE, DATASET)
        deltas = {p: rec[p] for p in ("Pa", "Ps") if p in rec}
        for atk_name in ATTACKS:
            deltas[atk_name] = torch.load(baseline_path(atk_name, SURROGATE, DATASET, rec["idx"])).unsqueeze(0)
        vis = {k: visibility(x, d) for k, d in deltas.items()}

        for tgt_name in TARGETS:
            cache = evaluate_cached(rec, tgt_name)
            clean_correct = not bool(cache["clean"]["fooled"][0])
            for p in ("Pa", "Ps"):
                if p in cache:
                    rows += member_rows(rec, tgt_name, TAG, p, cache[p], rec[p], clean_correct, vis[p])
            for atk_name in ATTACKS:
                rows += member_rows(rec, tgt_name, atk_name, "single", cache["baselines"][atk_name],
                                    deltas[atk_name], clean_correct, vis[atk_name])

    df = pd.DataFrame(rows)
    save_eval(df, TAG, DATASET)            # outputs/eval/<tag>.csv: one row per (image, attack, member, target)

    summary, per_target = summarize(df)
    print(f"% fooled, mean over the {len(BLACK_BOX)} black-box targets (clean-correct images only):")
    print(summary)
    print("\none try, per target:")
    print(per_target)
