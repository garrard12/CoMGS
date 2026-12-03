import logging
import os
import random
import time

import numpy as np
import torch

from comgs import comgs, evaluate
from config import DEVICE, EPS, SEED, DATA_SIZE, TRACE_IDX, SETTINGS, VARIANT, TAG, SPEC, POOL, DATASET
from data import DATASETS, get_test_suit, load_images, build_transform
from logging_config import setup_logging
from models import load_surrogate
from plotting import figure_dir, save_figures
from results import result_path, save_result, save_trace, save_config

logger = logging.getLogger(__name__)

# SETTINGS / VARIANT / TAG live in config.py; each settings combo gets its own output folder
N_IMAGES = int(os.environ.get("COMGS_N_IMAGES", 80))
SURROGATE = "resnet50"


def set_seed(seed):
    random.seed(seed)          # h_msge's random.choice
    np.random.seed(seed)       # tournament
    torch.manual_seed(seed)    # init_population, neighbor sampling


if __name__ == "__main__":
    setup_logging()
    logger.info("Starting CoMGS run %s: surrogate=%s dataset=%s images=%d",
                TAG, SURROGATE, DATASET, N_IMAGES)
    save_config({"tag": TAG, "variant": VARIANT, "surrogate": SURROGATE, "dataset": DATASET,
                 "eps": EPS, **SETTINGS}, TAG, DATASET)

    model = load_surrogate(SURROGATE)
    pool = [model] + [load_surrogate(n) for n in POOL if n != SURROGATE] if SPEC["pool"] else None
    loader, cache = DATASETS[DATASET]
    dataset = loader()
    indices = get_test_suit(loader, model, cache.format(model=SURROGATE), SEED, DATA_SIZE)[:N_IMAGES]
    transform = build_transform(model.transform)
    N_IMAGES = len(indices)

    for i, idx in enumerate(indices):
        path = result_path("comgs", TAG, SURROGATE, DATASET, idx)
        if os.path.exists(path):
            logger.info("[%d/%d] idx=%d already done, skipping", i + 1, N_IMAGES, idx)
            continue
        logger.info("[%d/%d] idx=%d starting", i + 1, N_IMAGES, idx)

        # one image: x (3, H, W), y (0-dim), both on DEVICE
        xs, ys = load_images(dataset, [idx], transform)
        x, y = xs[0].to(DEVICE), ys[0].to(DEVICE)

        # margin of the unperturbed image (a population of one zero perturbation)
        clean_margin = evaluate(model, x, y, torch.zeros(1, *x.shape, device=DEVICE))[0, 1].item()

        set_seed(SEED + i)
        start = time.perf_counter()
        out = comgs(model, x, y, trace=(idx in TRACE_IDX[DATASET]), pool=pool, **SETTINGS)
        runtime = time.perf_counter() - start

        meta = {"idx": idx, "label": y.item(), "clean_margin": clean_margin,
                "seed": SEED + i, "runtime_s": runtime, **SETTINGS}
        if DATASET == "nips17":
            meta["image_id"] = dataset.rows[idx]["ImageId"]
        save_result(path, out, meta)
        if out["snapshots"]:
            save_trace(result_path("traces", TAG, SURROGATE, DATASET, idx), out, meta)

        # front + before/after images, written to outputs/figures/<tag>/<surrogate>/<dataset>/<idx>/
        rec = {"Pa": out["Pa"].cpu(), "Fa": out["Fa"].cpu(), "history_a": out["history_a"], **meta}
        save_figures(rec, x.cpu(), figure_dir(TAG, SURROGATE, DATASET, idx))

        f_adv = out["Fa"][:, 1]
        logger.info("[%d/%d] idx=%d done in %.0fs  clean margin %.2f  best f_adv %.2f  fooled %d/%d",
                    i + 1, N_IMAGES, idx, runtime, clean_margin,
                    f_adv.min().item(), (f_adv < 0).sum().item(), len(f_adv))
