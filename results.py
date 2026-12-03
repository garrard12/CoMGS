import json
import os
import pandas as pd 

import torch
from config import OUTPUT_ROOT


def result_path(kind, tag, surrogate, dataset, idx):
    """kind: 'comgs' or 'traces'  ->  outputs/<kind>/<tag>/<surrogate>/<dataset>/<idx>.pt"""
    return os.path.join(OUTPUT_ROOT, kind, tag, surrogate, dataset, f"{idx}.pt")


def target_eval_path(tag, surrogate, dataset, target, idx):
    """Cached per-solution results of one target on one image.
    outputs/target_eval/<tag>/<surrogate>/<dataset>/<target>/<idx>.pt"""
    return os.path.join(OUTPUT_ROOT, "target_eval", tag, surrogate, dataset, target, f"{idx}.pt")


def baseline_path(attack, surrogate, dataset, idx):
    """Cached baseline perturbation. No tag: baselines don't depend on CoMGS settings.
    outputs/baselines/<attack>/<surrogate>/<dataset>/<idx>.pt"""
    return os.path.join(OUTPUT_ROOT, "baselines", attack, surrogate, dataset, f"{idx}.pt")


def save_result(path, out, meta):
    """
    Final populations + objective history for one image.

    :param out: dict returned by comgs()
    :param meta: dict with idx, label, clean_margin, seed, runtime_s
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "Pa": out["Pa"].half().cpu(),
        "Ps": out["Ps"].half().cpu(),
        "Fa": out["Fa"].cpu(),
        "Fs": out["Fs"].cpu(),
        "history_a": out["history_a"],
        "history_s": out["history_s"],
        **meta,
    }, path)


def save_trace(path, out, meta):
    """Pa/Ps at every generation for one image (settings are already inside meta)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"snapshots": out["snapshots"], **meta}, path)


def load_result(path):
    rec = torch.load(path)
    if "Pa" in rec:
        rec["Pa"] = rec["Pa"].float()
    return rec


def dataset_suffix(dataset):
    """'' for imagenet (keeps the older file names), '_<dataset>' otherwise so data sets don't overwrite each other."""
    return "" if dataset == "imagenet" else f"_{dataset}"


def save_config(cfg, tag, dataset):
    """outputs/comgs/<tag>/config[_<dataset>].json, next to that run's results."""
    folder = os.path.join(OUTPUT_ROOT, "comgs", tag)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"config{dataset_suffix(dataset)}.json"), "w") as f:
        json.dump(cfg, f, indent=2)


def save_eval(df, tag, dataset):
    """outputs/eval/<tag>[_<dataset>].csv, one summary per run so runs can be compared."""
    folder = os.path.join(OUTPUT_ROOT, "eval")
    os.makedirs(folder, exist_ok=True)
    df.to_csv(os.path.join(folder, f"{tag}{dataset_suffix(dataset)}.csv"), index=False)
       