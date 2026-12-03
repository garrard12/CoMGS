import os
import sys
import warnings

import numpy as np
import pandas as pd

from config import TAG, DATASET, OUTPUT_ROOT
from results import dataset_suffix
from eval_transfer import BLACK_BOX, IN_PANEL



B = 2000          # bootstrap draws
RNG_SEED = 0


def load_eval(tag=TAG, dataset=DATASET):
    path = os.path.join(OUTPUT_ROOT, "eval", f"{tag}{dataset_suffix(dataset)}.csv")
    df = pd.read_csv(path)
    return df[df.target.isin(BLACK_BOX)]   
    
    
def fooled_matrix(df, attack, how="one", pops=("Pa", "single")):
    d = df[(df.attack == attack) & df["pop"].isin(pops)]
    if how == "one":
        member_l2 = d.groupby(["idx", "pop", "m"]).L2.first()
        pick = member_l2.groupby(level="idx").idxmax()                    
        d = d.set_index(["idx", "pop", "m"]).loc[list(pick.values)].reset_index()
    fooled = d.groupby(["idx", "target"]).fooled.max().unstack().astype(float)
    clean = d.groupby(["idx", "target"]).clean_correct.first().unstack()
    return fooled.where(clean)

def score(X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              
        return np.nanmean(np.nanmean(X, axis=0)) * 100


def ci_table(entries, groups, pairs=()):
    """
    entries: {label: images x targets matrix}; groups: {name: target list}; pairs: [(label_a, label_b)].
    Returns one row per (entry, group) and per (pair, group): value, 95% CI, and 'significant' for pairs.
    """
    ids = sorted(set.intersection(*(set(F.index) for F in entries.values())))   # images every entry has
    rng = np.random.default_rng(RNG_SEED)
    draws = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]

    def dist(label, cols):
        F = entries[label]
        X = F.loc[ids, [c for c in cols if c in F.columns]].to_numpy()
        return score(X), np.array([score(X[r]) for r in draws])

    rows = []
    for label in entries:
        for g, cols in groups.items():
            est, bs = dist(label, cols)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(entry=label, group=g, value=est, lo=lo, hi=hi))
    for a, b in pairs:
        for g, cols in groups.items():
            (ea, ba), (eb, bb) = dist(a, cols), dist(b, cols)
            lo, hi = np.percentile(ba - bb, [2.5, 97.5])
            rows.append(dict(entry=f"{a} - {b}", group=g, value=ea - eb, lo=lo, hi=hi, significant=not lo <= 0 <= hi))
    return pd.DataFrame(rows), len(ids)


def show(table):
    """Wide view: one row per entry, 'value [lo, hi]' per group."""
    t = table.copy()
    t["cell"] = [f"{v:.1f} [{l:.1f}, {h:.1f}]" + (" *" if s is True else "")
                 for v, l, h, s in zip(t.value, t.lo, t.hi, t.get("significant", [None] * len(t)))]
    return t.pivot(index="entry", columns="group", values="cell").reindex(t.entry.unique())[list(t.group.unique())]


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else TAG
    df = load_eval(tag)

    groups = {"All": BLACK_BOX, "Unseen": [t for t in BLACK_BOX if t not in IN_PANEL], "ViT-B": ["vit_b_16"]}
    baselines = [a for a in df.attack.unique() if a != tag]

    me = f"{tag} (one try)"
    entries = {f"{a} (one try)": fooled_matrix(df, a) for a in baselines}
    entries[me] = fooled_matrix(df, tag)
    entries[f"{tag} (any Pa)"] = fooled_matrix(df, tag, "any", ("Pa",))
    if (df["pop"] == "Ps").any():                                     # only runs saved with Ps
        entries[f"{tag} (any Pa+Ps)"] = fooled_matrix(df, tag, "any", ("Pa", "Ps"))

    # CoMGS one try vs the plain baseline and every panel baseline
    pairs = [(me, f"{b} (one try)") for b in baselines if b.endswith("-Ens") or b == "MI-FGSM"]

    table, n = ci_table(entries, groups, pairs)
    out = os.path.join(OUTPUT_ROOT, "eval", f"{tag}{dataset_suffix(DATASET)}_ci.csv")
    table.round(2).to_csv(out, index=False)

    print(f"{n} images, {B} bootstrap draws, 95% CI   (* = difference significant)\n")
    print(show(table).to_string())
    print(f"\nsaved {out}")