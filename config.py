import datetime
import os

import torch


# Every run gets its own timestamped folder under results
RESULTS_ROOT = "results"
RUN_ID = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
RUN_DIR = os.path.join(RESULTS_ROOT, RUN_ID)


def results_dir(*parts):
    """Directory inside this run's results folder (results/<run_id>/parts...), created if missing."""
    path = os.path.join(RUN_DIR, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def setting_tag(variant, setting):
    """('base', {'N': 20, 'gen': 10, ...}) -> 'base_N20_gen10_...'; one output folder per run."""
    return "_".join([variant] + [f"{k}{v}" for k, v in setting.items()])



OUTPUT_ROOT = "outputs"
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Loading in the data sets
IMAGENET = "benjamin-paine/imagenet-1k-256x256"
CUB = "bentrevett/caltech-ucsd-birds-200-2011"
IMAGENET_CACHE = "cache/{model}/imagenet_test_suite.json"
CUB_CACHE = "cache/{model}/caltech_test_suite.json"
ROBUST_CACHE = "cache/robustbench"
DATA_SIZE = 1000
TRACE_IDX = [2104, 23182, 9363]  # image to keep track of in the data set

SURROGATE_MODELS = ["resnet50", "resnext50_32x4d"]

# Which datasets to build test suites for / run experiments on: "imagenet", "cub"
ACTIVE_DATASETS = ["imagenet"]


# Baseline 
EPS = 16/255
STEPS = 10 
ALPHA = EPS / STEPS

# Mutations
POP_SIZE = 20
MAX_GEN = 10
NEIGHBORS = 20
KAPPA = 5 # the margin need to fool the model 
ELITE = 10 # # of Pa slots go to the most mutally different solutions
VARIANT = "FD0"  #TODO Make a keep for all the differnt variants  #cange when running different files (s2q = Pa by lowest f_adv; s2qB = 10 elite + crowding)
QUANTIZES = True    # Turn 32 bit to 8 bit this is needed to match L2 on the paper 
# keys match comgs()'s parameter names so comgs(..., **SETTINGS) works
SETTINGS = dict(N=POP_SIZE, gen=MAX_GEN, K=NEIGHBORS, T=STEPS)
TAG = setting_tag(VARIANT, SETTINGS)   #"base_N20_gen10_K20_T10"

SCALES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]   
ETA_SHRINK = 0.5             # AGD shrink rate
MU = 1.0                
HV_REF = (25.0, 0.0)

